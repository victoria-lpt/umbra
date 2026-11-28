"""Generate (theta, x) training pairs by running the full forward model."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from umbra.config import ExperimentConfig
from umbra.domain import FloatArray
from umbra.simulation.features import encode, feature_dim
from umbra.simulation.nbody import TransitTimeSimulator, UnstableSystemError
from umbra.simulation.observe import ObservationModel
from umbra.simulation.prior import CompanionPrior, to_system
from umbra.timing.ephemeris import timing_residuals

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SimulatedDataset:
    theta: FloatArray
    x: FloatArray
    n_rejected: int

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, theta=self.theta, x=self.x, n_rejected=self.n_rejected)

    @classmethod
    def load(cls, path: Path) -> SimulatedDataset:
        with np.load(path) as f:
            return cls(theta=f["theta"], x=f["x"], n_rejected=int(f["n_rejected"]))


def simulate_one(
    prior: CompanionPrior,
    simulator: TransitTimeSimulator,
    observer: ObservationModel,
    rng: np.random.Generator,
    max_transits: int,
) -> tuple[FloatArray, FloatArray]:
    """One draw from the joint p(theta, x). Raises UnstableSystemError on rejection."""
    theta, context = prior.sample(rng)
    system = to_system(theta, context)
    true_times = simulator.transit_times(system, observer.span_days)
    observed = observer.observe(true_times, rng)
    if len(observed) < 3:
        raise UnstableSystemError("fewer than 3 observed transits")
    resid = timing_residuals(observed)
    x = encode(
        resid,
        context,
        t_ref=observer.t_start,
        span_days=observer.span_days,
        max_transits=max_transits,
    )
    return theta, x


def build_dataset(
    cfg: ExperimentConfig,
    simulator: TransitTimeSimulator,
    n: int,
    rng: np.random.Generator,
) -> SimulatedDataset:
    """Draw n accepted simulations. Unstable systems are rejected and redrawn.

    Rejection truncates the prior to stable systems; that is intended (the
    posterior should not put mass on configurations that cannot exist), and
    n_rejected is recorded so the truncation can be reported.
    """
    prior = CompanionPrior(cfg.prior)
    observer = ObservationModel(cfg.observation)
    max_t = cfg.observation.max_transits
    theta = np.empty((n, len(prior.theta_bounds.low)))
    x = np.empty((n, feature_dim(max_t)))
    rejected = 0
    i = 0
    while i < n:
        try:
            theta[i], x[i] = simulate_one(prior, simulator, observer, rng, max_t)
        except UnstableSystemError:
            rejected += 1
            continue
        i += 1
        if i % 1000 == 0:
            log.info("simulated %d/%d (rejected %d)", i, n, rejected)
    return SimulatedDataset(theta=theta, x=x, n_rejected=rejected)
