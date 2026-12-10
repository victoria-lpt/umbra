"""Truncated sequential NPE (TSNPE; Deistler, Goncalves & Macke 2022).

Amortized NPE spreads its simulations over the whole prior, so for one
observed system it is calibrated but broad. TSNPE focuses later rounds on
the region that matters:

    for each round:
        threshold = log-density at the 1e-3 quantile of q(theta | x_obs) samples
        simulate from the prior; keep theta with log q(theta | x_obs) >= threshold
        continue training the same network on all data gathered so far

Discarding only parameters with negligible posterior probability keeps the
standard NPE loss valid (proposal is proportional to the prior wherever the
posterior lives). Simulating first and truncating afterwards also handles
derived parameters (period_b_offset) exactly. The result is specific to one
observation, so calibration is checked locally: on fresh simulations from
the final truncated region.
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ttvcompanion.config import ExperimentConfig
from ttvcompanion.simulation.dataset import SimulatedDataset, build_dataset
from ttvcompanion.simulation.features import F32Array
from ttvcompanion.simulation.nbody import TransitTimeSimulator

if TYPE_CHECKING:  # torch-free at import time; only training needs torch
    from ttvcompanion.inference.npe import TrainedPosterior

log = logging.getLogger(__name__)


@dataclass
class RoundSummary:
    round: int
    simulated: int
    accepted: int
    acceptance: float
    threshold: float
    training_systems: int
    epochs: int
    seconds: float
    quantiles_16_50_84: dict[str, list[float]]


def hpd_threshold(
    post: TrainedPosterior, x_obs: F32Array, n: int = 20000, quantile: float = 1e-3
) -> float:
    """Log-density level enclosing (1 - quantile) of the posterior mass."""
    samples = post.sample_dense(x_obs, n, seed=0)
    return float(np.quantile(post.log_prob(samples, x_obs), quantile))


def truncated_dataset(
    cfg: ExperimentConfig,
    simulator: TransitTimeSimulator,
    post: TrainedPosterior,
    x_obs: F32Array,
    threshold: float,
    n_target: int,
    seed: int,
    batch: int = 20000,
    max_batches: int = 200,
    n_workers: int | None = None,
) -> tuple[SimulatedDataset, int]:
    """Simulate from the prior and keep systems inside the truncation region."""
    parts: list[SimulatedDataset] = []
    accepted = simulated = 0
    for k in range(max_batches):
        if accepted >= n_target:
            break
        data = build_dataset(cfg, simulator, batch, seed=seed * 10_000 + k, n_workers=n_workers)
        keep = np.flatnonzero(post.log_prob(data.theta.astype(np.float64), x_obs) >= threshold)
        parts.append(data.subset(keep))
        accepted += len(keep)
        simulated += batch
        log.info(
            "truncation batch %d: kept %d/%d (total %d/%d)",
            k + 1,
            len(keep),
            batch,
            accepted,
            n_target,
        )
    if accepted == 0:
        raise RuntimeError("no simulations fell inside the truncation region")
    data = SimulatedDataset.concat(parts)
    return data.subset(np.arange(min(n_target, len(data)))), simulated


def _quantiles(post: TrainedPosterior, x_obs: F32Array) -> dict[str, list[float]]:
    s = post.sample_dense(x_obs, 5000, seed=1)
    q = np.percentile(s, [16, 50, 84], axis=0)
    return {n: [round(float(v), 4) for v in q[:, j]] for j, n in enumerate(post.theta_names)}


def run_sequential(
    cfg: ExperimentConfig,
    init: TrainedPosterior,
    base: SimulatedDataset,
    x_obs: F32Array,
    simulator: TransitTimeSimulator,
    out_dir: Path,
    rounds: int = 3,
    n_per_round: int = 20000,
    max_epochs: int = 40,
    patience: int = 8,
) -> tuple[TrainedPosterior, list[RoundSummary], float]:
    """Run TSNPE rounds; returns (final posterior, summaries, final threshold).

    Each round's model is saved as round<k>.pt, so an interrupted run can be
    restarted from the last finished round.
    """
    from ttvcompanion.inference.npe import train_npe

    out_dir.mkdir(parents=True, exist_ok=True)
    post, data = init, base
    summaries: list[RoundSummary] = []
    threshold = float("nan")
    for r in range(1, rounds + 1):
        t0 = time.perf_counter()
        threshold = hpd_threshold(post, x_obs)
        new, simulated = truncated_dataset(
            cfg, simulator, post, x_obs, threshold, n_per_round, seed=cfg.seed + r
        )
        data = SimulatedDataset.concat([data, new])
        log.info(
            "round %d/%d: %d new systems (acceptance %.3f), training on %d",
            r,
            rounds,
            len(new),
            len(new) / simulated,
            len(data),
        )
        post = train_npe(cfg, data, init=post, max_epochs=max_epochs, patience=patience)
        post.save(out_dir / f"round{r}.pt")
        summaries.append(
            RoundSummary(
                r,
                simulated,
                len(new),
                round(len(new) / simulated, 4),
                threshold,
                len(data),
                len(post.history),
                round(time.perf_counter() - t0, 1),
                _quantiles(post, x_obs),
            )
        )
        log.info(
            "round %d done in %.0f s: %s",
            r,
            summaries[-1].seconds,
            asdict(summaries[-1])["quantiles_16_50_84"].get("period_ratio"),
        )
    return post, summaries, threshold
