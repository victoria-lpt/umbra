"""Train and use an amortized neural posterior estimator.

Uses sbi's density estimators and posterior class, but our own training
loop: batches are padded on the fly from the ragged dataset, so RAM holds
only real transits. This is what lets the training set grow to ~1e6 systems.
"""

from __future__ import annotations

import copy
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from sbi.inference import DirectPosterior
from sbi.neural_nets import posterior_nn
from sbi.utils import BoxUniform

from ttvcompanion._compat import torch_load
from ttvcompanion.config import ExperimentConfig
from ttvcompanion.domain import FloatArray
from ttvcompanion.inference.embedding import make_embedding
from ttvcompanion.simulation.dataset import (
    EpochSimulator,
    FreshSimulations,
    SimulatedDataset,
    epoch_seed,
)
from ttvcompanion.simulation.features import F32Array, pad_batch
from ttvcompanion.simulation.nbody import make_simulator
from ttvcompanion.simulation.prior import THETA_NAMES, CompanionPrior

log = logging.getLogger(__name__)


def make_prior(cfg: ExperimentConfig) -> BoxUniform:
    bounds = CompanionPrior(cfg.prior).theta_bounds
    return BoxUniform(
        low=torch.as_tensor(bounds.low, dtype=torch.float32),
        high=torch.as_tensor(bounds.high, dtype=torch.float32),
    )


@dataclass
class TrainedPosterior:
    """Thin wrapper so callers never touch sbi/torch types directly."""

    posterior: Any
    width: int
    theta_names: tuple[str, ...] = THETA_NAMES
    history: list[dict[str, float]] = field(default_factory=list)

    def log_prob(self, theta: FloatArray, x: F32Array, batch: int = 20000) -> FloatArray:
        """Posterior log-density of many theta for one padded observation x."""
        x_t = torch.as_tensor(x, dtype=torch.float32)
        out = []
        with torch.no_grad():
            for i in range(0, len(theta), batch):
                t = torch.as_tensor(theta[i : i + batch], dtype=torch.float32)
                out.append(self.posterior.log_prob(t, x=x_t).cpu().numpy())
        return np.concatenate(out).astype(np.float64)

    def sample_dense(self, x: F32Array, n: int, seed: int | None = None) -> FloatArray:
        """Sample given one padded feature vector (as produced by pad_batch)."""
        if seed is not None:
            torch.manual_seed(seed)
        x_t = torch.as_tensor(x, dtype=torch.float32)
        samples = self.posterior.sample((n,), x=x_t, show_progress_bars=False)
        return np.asarray(samples.cpu().numpy(), dtype=np.float64)

    def sample(
        self, rows: F32Array, context: F32Array, n: int, seed: int | None = None
    ) -> FloatArray:
        """Sample given one system's ragged rows and context."""
        x = pad_batch([rows], context[None, :], self.width)[0]
        return self.sample_dense(x, n, seed)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "posterior": self.posterior,
                "width": self.width,
                "theta_names": self.theta_names,
                "history": self.history,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> TrainedPosterior:
        blob = torch_load(path)
        return cls(
            posterior=blob["posterior"],
            width=int(blob["width"]),
            theta_names=tuple(blob["theta_names"]),
            history=list(blob["history"]),
        )


def _batches(indices: NDArray[np.int64], size: int) -> list[NDArray[np.int64]]:
    return [indices[i : i + size] for i in range(0, len(indices), size)]


def _tensors(data: SimulatedDataset, idx: NDArray[np.int64], width: int) -> tuple[Any, Any]:
    theta = torch.from_numpy(np.ascontiguousarray(data.theta[idx]))
    x = torch.from_numpy(data.dense(idx, width))
    return theta, x


def train_npe(
    cfg: ExperimentConfig,
    data: SimulatedDataset,
    init: TrainedPosterior | None = None,
    max_epochs: int | None = None,
    patience: int | None = None,
    checkpoint: Path | None = None,
    checkpoint_every: int = 5,
    fresh: EpochSimulator | None = None,
) -> TrainedPosterior:
    """Train (or, with `init`, continue training) the posterior estimator.

    Warm-starting from `init` keeps its network and normalisation, which is
    what sequential rounds need: each round refines the previous network.

    With `training.fresh_simulations_per_epoch` set, every epoch trains on
    newly simulated systems (simulated in background processes while the
    previous epoch trains); `data` then only supplies the validation split and
    the normalisation probe. Fresh systems are seeded by epoch, so resuming
    from a checkpoint reproduces the same run. `fresh` overrides the simulator
    (tests).
    """
    tc = cfg.training
    epochs_cap = max_epochs or tc.max_epochs
    stale_cap = patience or tc.patience
    width = cfg.observation.max_transits
    if data.max_transits > width:
        raise ValueError(f"dataset has {data.max_transits} transits > max_transits={width}")
    names = CompanionPrior(cfg.prior).names
    if data.theta.shape[1] != len(names):
        raise ValueError(
            f"dataset has {data.theta.shape[1]} parameters but the config's prior has "
            f"{len(names)} ({', '.join(names)}); re-simulate with this config"
        )
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    perm = rng.permutation(len(data))
    n_val = max(1, int(len(data) * tc.validation_fraction))
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    # z_score_x="none": features are already scaled, and z-scoring padded zeros
    # would mix padding into the statistics. theta is z-scored from a probe batch.
    build = posterior_nn(
        model=tc.density_estimator,
        embedding_net=make_embedding(tc.embedding, max_transits=width, out_dim=tc.embedding_dim),
        z_score_x="none",
    )
    if init is not None:
        if init.width != width or tuple(init.theta_names) != tuple(names):
            raise ValueError("init model does not match this config (width or parameters)")
        estimator = copy.deepcopy(init.posterior.posterior_estimator)
    else:
        probe = rng.choice(train_idx, size=min(2048, len(train_idx)), replace=False)
        estimator = build(*_tensors(data, probe, width))
    optimizer = torch.optim.Adam(estimator.parameters(), lr=tc.learning_rate)

    best_loss, best_state, stale = float("inf"), copy.deepcopy(estimator.state_dict()), 0
    history: list[dict[str, float]] = []
    start_epoch = 1
    if checkpoint is not None and checkpoint.exists():
        state = torch_load(checkpoint)
        if state.get("n_systems") != len(data) or state.get("theta_names") != list(names):
            raise ValueError(f"checkpoint {checkpoint} was made with different data or parameters")
        estimator.load_state_dict(state["estimator"])
        optimizer.load_state_dict(state["optimizer"])
        best_loss, best_state, stale = state["best_loss"], state["best_state"], state["stale"]
        history = state["history"]
        rng.bit_generator.state = state["numpy_rng"]
        torch.set_rng_state(state["torch_rng"])
        start_epoch = state["epoch"] + 1
        log.info("resumed from %s at epoch %d (best val %.4f)", checkpoint, start_epoch, best_loss)
    t_start = time.perf_counter()
    log.info(
        "training on %d systems (%d validation), up to %d epochs, early stop after %d stale",
        len(train_idx),
        len(val_idx),
        epochs_cap,
        stale_cap,
    )
    n_fresh = tc.fresh_simulations_per_epoch
    owned: FreshSimulations | None = None
    if n_fresh is not None and fresh is None:
        workers = tc.simulation_workers or max(1, (os.cpu_count() or 2) // 2)
        owned = FreshSimulations(cfg, make_simulator(cfg.simulation.backend), workers)
        fresh = owned
        log.info("online training: %d fresh systems per epoch on %d workers", n_fresh, workers)
    pending = None
    if n_fresh is not None and fresh is not None:
        pending = fresh.prefetch(n_fresh, epoch_seed(cfg.seed, start_epoch))
    try:
        for epoch in range(start_epoch, epochs_cap + 1):
            estimator.train()
            train_sum = 0.0
            if pending is not None and fresh is not None and n_fresh is not None:
                train_data = pending()
                if train_data.max_transits > width:
                    raise ValueError(f"fresh systems exceed max_transits={width}")
                epoch_idx = np.arange(len(train_data), dtype=np.int64)
                pending = (
                    fresh.prefetch(n_fresh, epoch_seed(cfg.seed, epoch + 1))
                    if epoch < epochs_cap
                    else None
                )
            else:
                train_data, epoch_idx = data, train_idx
            for idx in _batches(rng.permutation(epoch_idx), tc.batch_size):
                theta, x = _tensors(train_data, idx, width)
                loss = estimator.loss(theta, condition=x).mean()
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(estimator.parameters(), max_norm=5.0)
                optimizer.step()
                train_sum += loss.item() * len(idx)

            estimator.eval()
            val_sum = 0.0
            with torch.no_grad():
                for idx in _batches(val_idx, tc.batch_size):
                    theta, x = _tensors(data, idx, width)
                    val_sum += estimator.loss(theta, condition=x).sum().item()
            record = {
                "epoch": float(epoch),
                "train_loss": train_sum / len(epoch_idx),
                "val_loss": val_sum / len(val_idx),
            }
            history.append(record)
            if record["val_loss"] < best_loss - 1e-4:
                best_loss, best_state, stale = (
                    record["val_loss"],
                    copy.deepcopy(estimator.state_dict()),
                    0,
                )
            else:
                stale += 1
            per_epoch = (time.perf_counter() - t_start) / (epoch - start_epoch + 1)
            # Remaining epochs: at least until early stopping could trigger,
            # at most until max_epochs (if validation keeps improving).
            left_min = min(epochs_cap - epoch, stale_cap - stale)
            left_max = epochs_cap - epoch
            log.info(
                "epoch %3d  train %.4f  val %.4f  best %.4f  stale %2d/%d  %.1f s/epoch  "
                "ETA %.0f-%.0f min",
                epoch,
                record["train_loss"],
                record["val_loss"],
                best_loss,
                stale,
                stale_cap,
                per_epoch,
                left_min * per_epoch / 60,
                left_max * per_epoch / 60,
            )
            if checkpoint is not None and (epoch % checkpoint_every == 0 or stale >= stale_cap):
                tmp = checkpoint.with_suffix(".tmp")
                torch.save(
                    {
                        "epoch": epoch,
                        "n_systems": len(data),
                        "theta_names": list(names),
                        "estimator": estimator.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "best_loss": best_loss,
                        "best_state": best_state,
                        "stale": stale,
                        "history": history,
                        "numpy_rng": rng.bit_generator.state,
                        "torch_rng": torch.get_rng_state(),
                    },
                    tmp,
                )
                tmp.replace(checkpoint)  # atomic: an interrupted save never corrupts it
            if stale >= stale_cap:
                log.info("early stop at epoch %d (best val %.4f)", epoch, best_loss)
                break
    finally:
        if owned is not None:
            owned.close()

    estimator.load_state_dict(best_state)
    estimator.eval()
    posterior = DirectPosterior(posterior_estimator=estimator, prior=make_prior(cfg))
    return TrainedPosterior(posterior=posterior, width=width, theta_names=names, history=history)
