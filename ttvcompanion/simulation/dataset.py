"""Generate and store (theta, x) training data.

Storage is ragged float32 (see ttvcompanion.simulation.features): only real transits
are kept, so memory scales with the data, not with the padding width.

Generation runs in parallel over fixed-size chunks. Chunk k always gets the
k-th child of SeedSequence(seed), so the dataset is bit-identical whatever
the number of worker processes.
"""

from __future__ import annotations

import logging
import multiprocessing
import os
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from ttvcompanion.config import ExperimentConfig
from ttvcompanion.simulation.features import F32Array, encode_context, encode_rows, pad_batch
from ttvcompanion.simulation.nbody import TransitTimeSimulator, UnstableSystemError
from ttvcompanion.simulation.observe import ObservationModel
from ttvcompanion.simulation.prior import CompanionPrior, to_system
from ttvcompanion.timing.ephemeris import timing_residuals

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

    def subset(self, indices: Sequence[int] | NDArray[np.int64]) -> SimulatedDataset:
        """Keep only the given systems (e.g. those inside a truncation region)."""
        idx = np.asarray(indices, dtype=np.int64)
        rows = [self.rows_of(int(i)) for i in idx]
        lengths = [len(r) for r in rows]
        return SimulatedDataset(
            theta=self.theta[idx],
            context=self.context[idx],
            rows=np.concatenate(rows) if rows else self.rows[:0],
            offsets=np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64),
            n_rejected=0,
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

    The network context uses only what real data can provide: the *mean*
    period fitted to the observed transit times (not the osculating input
    period). The osculating/mean offset is appended to theta as a derived
    parameter, so posterior draws can rebuild the exact simulator input.

    Raises UnstableSystemError when the draw must be rejected.
    """
    theta, context = prior.sample(rng)
    # Real data starts at an arbitrary orbital phase of the transiting planet;
    # randomize it so simulations match (it is a nuisance, not inferred).
    system = to_system(theta, context, phase_b=float(rng.uniform(0.0, 2.0 * np.pi)))
    true_times = simulator.transit_times(system, observer.span_days)
    observed = observer.observe(true_times, rng)
    if len(observed) < 3:
        raise UnstableSystemError("fewer than 3 observed transits")
    if len(observed) > max_transits:
        raise ValueError(f"{len(observed)} transits exceeds max_transits={max_transits}")
    resid = timing_residuals(observed)
    p_mean = resid.ephemeris.period_days
    offset = context[0] / p_mean - 1.0
    lo, hi = prior.derived_bounds["period_b_offset"]
    if not lo <= offset <= hi:
        raise UnstableSystemError(f"osculating/mean period offset {offset:.3g} outside bounds")
    rows = encode_rows(resid, t_ref=observer.t_start, span_days=observer.span_days)
    theta_out = np.append(theta, offset).astype(np.float32)
    return theta_out, rows, encode_context(np.array([p_mean, context[1]]))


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

    t0 = time.perf_counter()

    def progress(i: int) -> None:
        elapsed = time.perf_counter() - t0
        eta = elapsed / i * (len(sizes) - i)
        log.info("chunk %d/%d  %.0f s elapsed  ETA %.0f s", i, len(sizes), elapsed, eta)

    log.info("simulating %d systems in %d chunks on %d workers", n, len(sizes), workers)
    parts = []
    if workers == 1:
        for i, (k, s) in enumerate(zip(sizes, seeds, strict=True), start=1):
            parts.append(_simulate_chunk(cfg, simulator, k, s))
            progress(i)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(_simulate_chunk, cfg, simulator, k, s)
                for k, s in zip(sizes, seeds, strict=True)
            ]
            for i, fut in enumerate(futures, start=1):  # in order -> deterministic
                parts.append(fut.result())
                progress(i)
    return SimulatedDataset.concat(parts)


def epoch_seed(base_seed: int, epoch: int) -> int:
    """Seed of the fresh simulations for one training epoch.

    Offset far from the seeds used for stored datasets (e.g. 88, 1088), so
    fresh training systems never repeat a held-out test set.
    """
    return 1_000_000_000 + base_seed * 100_000 + epoch


class EpochSimulator(Protocol):
    """Anything that can start simulating n systems and hand them over later."""

    def prefetch(self, n: int, seed: int) -> Callable[[], SimulatedDataset]: ...


class FreshSimulations:
    """Simulates new training systems in background processes.

    `prefetch` submits the chunks and returns at once; calling the returned
    function waits for them. Submitting the next epoch's systems before
    training on the current ones overlaps simulation with training.

    Workers are started with "spawn" (not fork): the training process has
    PyTorch threads running, and forking a multi-threaded process can hang.
    Results are identical to `build_dataset(cfg, simulator, n, seed)`.
    """

    def __init__(
        self, cfg: ExperimentConfig, simulator: TransitTimeSimulator, n_workers: int
    ) -> None:
        self.cfg = cfg
        self.simulator = simulator
        self.pool = ProcessPoolExecutor(
            max_workers=n_workers, mp_context=multiprocessing.get_context("spawn")
        )

    def prefetch(self, n: int, seed: int) -> Callable[[], SimulatedDataset]:
        chunk = self.cfg.simulation.chunk_size
        sizes = [min(chunk, n - start) for start in range(0, n, chunk)]
        seeds = np.random.SeedSequence(seed).spawn(len(sizes))
        futures: list[Future[SimulatedDataset]] = [
            self.pool.submit(_simulate_chunk, self.cfg, self.simulator, k, s)
            for k, s in zip(sizes, seeds, strict=True)
        ]

        def collect() -> SimulatedDataset:
            return SimulatedDataset.concat([f.result() for f in futures])

        return collect

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)
