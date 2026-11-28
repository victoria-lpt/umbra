"""Train and use an amortized neural posterior estimator.

Uses sbi's density estimators and posterior class, but our own training
loop: batches are padded on the fly from the ragged dataset, so RAM holds
only real transits. This is what lets the training set grow to ~1e6 systems.
"""

from __future__ import annotations

import copy
import logging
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

from umbra.config import ExperimentConfig
from umbra.domain import FloatArray
from umbra.inference.embedding import TimingEmbedding
from umbra.simulation.dataset import SimulatedDataset
from umbra.simulation.features import F32Array, pad_batch
from umbra.simulation.prior import THETA_NAMES, CompanionPrior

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
        blob = torch.load(path, weights_only=False)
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


def train_npe(cfg: ExperimentConfig, data: SimulatedDataset) -> TrainedPosterior:
    tc = cfg.training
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
        embedding_net=TimingEmbedding(max_transits=width, out_dim=tc.embedding_dim),
        z_score_x="none",
    )
    probe = rng.choice(train_idx, size=min(2048, len(train_idx)), replace=False)
    estimator = build(*_tensors(data, probe, width))
    optimizer = torch.optim.Adam(estimator.parameters(), lr=tc.learning_rate)

    best_loss, best_state, stale = float("inf"), copy.deepcopy(estimator.state_dict()), 0
    history: list[dict[str, float]] = []
    t_start = time.perf_counter()
    log.info(
        "training on %d systems (%d validation), up to %d epochs, early stop after %d stale",
        len(train_idx),
        len(val_idx),
        tc.max_epochs,
        tc.patience,
    )
    for epoch in range(1, tc.max_epochs + 1):
        estimator.train()
        train_sum = 0.0
        for idx in _batches(rng.permutation(train_idx), tc.batch_size):
            theta, x = _tensors(data, idx, width)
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
            "train_loss": train_sum / len(train_idx),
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
        per_epoch = (time.perf_counter() - t_start) / epoch
        # Remaining epochs: at least until early stopping could trigger,
        # at most until max_epochs (if validation keeps improving).
        left_min = min(tc.max_epochs - epoch, tc.patience - stale)
        left_max = tc.max_epochs - epoch
        log.info(
            "epoch %3d  train %.4f  val %.4f  best %.4f  stale %2d/%d  %.1f s/epoch  "
            "ETA %.0f-%.0f min",
            epoch,
            record["train_loss"],
            record["val_loss"],
            best_loss,
            stale,
            tc.patience,
            per_epoch,
            left_min * per_epoch / 60,
            left_max * per_epoch / 60,
        )
        if stale >= tc.patience:
            log.info("early stop at epoch %d (best val %.4f)", epoch, best_loss)
            break

    estimator.load_state_dict(best_state)
    estimator.eval()
    posterior = DirectPosterior(posterior_estimator=estimator, prior=make_prior(cfg))
    return TrainedPosterior(posterior=posterior, width=width, theta_names=names, history=history)
