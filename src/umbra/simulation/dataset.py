"""Generate and store (theta, x) training data.

Storage is ragged float32 (see umbra.simulation.features): only real transits
are kept, so memory scales with the data, not with the padding width.

Generation runs in parallel over fixed-size chunks. Chunk k always gets the
k-th child of SeedSequence(seed), so the dataset is bit-identical whatever
the number of worker processes.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from umbra.config import ExperimentConfig
from umbra.simulation.features import F32Array, encode_context, encode_rows, pad_batch
from umbra.simulation.nbody import TransitTimeSimulator, UnstableSystemError
from umbra.simulation.observe import ObservationModel
from umbra.simulation.prior import CompanionPrior, to_system
from umbra.timing.ephemeris import timing_residuals

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SimulatedDataset:
    """Ragged dataset. Rows of system i are rows[offsets[i]:offsets[i+1]]."""

    theta: F32Array  # (n, n_params)
    context: F32Array  # (n, N_CONTEXT)
    rows: F32Array  # (total_transits, N_ROW_CHANNELS)
    offsets: NDArray[np.int64]  # (n + 1,)
    n_rejected: int = 0

    def __post_init__(self) -> None:
        n = len(self.theta)
        if len(self.context) != n or len(self.offsets) != n + 1:
            raise ValueError("theta, context and offsets lengths are inconsistent")
        if self.offsets[-1] != len(self.rows):
            raise ValueError("offsets[-1] must equal the number of rows")

    def __len__(self) -> int:
        return len(self.theta)

    def rows_of(self, i: int) -> F32Array:
        return self.rows[self.offsets[i] : self.offsets[i + 1]]

    @property
    def max_transits(self) -> int:
        return int(np.diff(self.offsets).max()) if len(self) else 0

    @property
    def nbytes(self) -> int:
        return sum(a.nbytes for a in (self.theta, self.context, self.rows, self.offsets))

    def dense(self, indices: Sequence[int] | NDArray[np.int64], width: int) -> F32Array:
        """Padded network input for a subset of systems (one training batch)."""
        idx = np.asarray(indices)
        return pad_batch([self.rows_of(int(i)) for i in idx], self.context[idx], width)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            theta=self.theta,
            context=self.context,
            rows=self.rows,
            offsets=self.offsets,
            n_rejected=self.n_rejected,
        )

    @classmethod
    def load(cls, path: Path) -> SimulatedDataset:
        with np.load(path) as f:
            return cls(
                theta=f["theta"],
                context=f["context"],
                rows=f["rows"],
                offsets=f["offsets"],
                n_rejected=int(f["n_rejected"]),
            )

    @classmethod
    def concat(cls, parts: Sequence[SimulatedDataset]) -> SimulatedDataset:
        sizes = [len(p.rows) for p in parts]
        shifts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        offsets = np.concatenate(
            [[0]] + [p.offsets[1:] + s for p, s in zip(parts, shifts, strict=True)]
        ).astype(np.int64)
        return cls(
            theta=np.concatenate([p.theta for p in parts]),
            context=np.concatenate([p.context for p in parts]),
            rows=np.concatenate([p.rows for p in parts]),
            offsets=offsets,
            n_rejected=sum(p.n_rejected for p in parts),
        )


def simulate_one(
    prior: CompanionPrior,
    simulator: TransitTimeSimulator,
    observer: ObservationModel,
    rng: np.random.Generator,
    max_transits: int,
) -> tuple[F32Array, F32Array, F32Array]:
    """One draw from p(theta, x) as (theta, rows, context).

    Raises UnstableSystemError when the draw must be rejected.
    """
    theta, context = prior.sample(rng)
    system = to_system(theta, context)
    true_times = simulator.transit_times(system, observer.span_days)
    observed = observer.observe(true_times, rng)
    if len(observed) < 3:
        raise UnstableSystemError("fewer than 3 observed transits")
    if len(observed) > max_transits:
        raise ValueError(f"{len(observed)} transits exceeds max_transits={max_transits}")
    rows = encode_rows(
        timing_residuals(observed), t_ref=observer.t_start, span_days=observer.span_days
    )
    return theta.astype(np.float32), rows, encode_context(context)


def _simulate_chunk(
    cfg: ExperimentConfig,
    simulator: TransitTimeSimulator,
    n: int,
    seed: np.random.SeedSequence,
) -> SimulatedDataset:
    """Draw n accepted simulations. Top-level so worker processes can pickle it."""
    rng = np.random.default_rng(seed)
    prior = CompanionPrior(cfg.prior)
    observer = ObservationModel(cfg.observation)
    thetas: list[F32Array] = []
    rows: list[F32Array] = []
    contexts: list[F32Array] = []
    rejected = 0
    while len(thetas) < n:
        try:
            t, r, c = simulate_one(prior, simulator, observer, rng, cfg.observation.max_transits)
        except UnstableSystemError:
            rejected += 1
            continue
        thetas.append(t)
        rows.append(r)
        contexts.append(c)
    offsets = np.concatenate([[0], np.cumsum([len(r) for r in rows])]).astype(np.int64)
    return SimulatedDataset(
        theta=np.stack(thetas),
        context=np.stack(contexts),
        rows=np.concatenate(rows),
        offsets=offsets,
        n_rejected=rejected,
    )


def build_dataset(
    cfg: ExperimentConfig,
    simulator: TransitTimeSimulator,
    n: int,
    seed: int,
    n_workers: int | None = None,
) -> SimulatedDataset:
    """Draw n accepted simulations in parallel. Unstable systems are redrawn.

    Rejection truncates the prior to stable systems; that is intended (the
    posterior should not put mass on systems that cannot exist), and
    n_rejected is recorded so the truncation can be reported.

    Args:
        n_workers: Worker processes; None or 0 uses every CPU core.
    """
    chunk = cfg.simulation.chunk_size
    sizes = [min(chunk, n - start) for start in range(0, n, chunk)]
    seeds = np.random.SeedSequence(seed).spawn(len(sizes))
    workers = min(n_workers or os.cpu_count() or 1, len(sizes))

    if workers == 1:
        parts = [_simulate_chunk(cfg, simulator, k, s) for k, s in zip(sizes, seeds, strict=True)]
    else:
        parts = []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(_simulate_chunk, cfg, simulator, k, s)
                for k, s in zip(sizes, seeds, strict=True)
            ]
            for i, fut in enumerate(futures, start=1):  # in order -> deterministic
                parts.append(fut.result())
                log.info("chunk %d/%d done", i, len(futures))
    return SimulatedDataset.concat(parts)
