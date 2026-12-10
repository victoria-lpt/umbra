"""MCMC on the exact timing likelihood, started from a best fit.

The network posterior is fast but too coarse to resolve minute-level timing
detail (see examples/kepler88_likelihood.py). Once a local fit (`refine`) has
found a configuration that matches the data, this module samples the exact
posterior around it:

    log p(theta | x) = -chi2(theta) / 2 + log prior(theta) + const,

with `emcee`'s affine-invariant ensemble sampler.

Sampling coordinates. Eccentricity and pericentre are poorly defined near
e = 0 and strongly correlated with the mean anomaly, which makes random-walk
samplers crawl. We therefore sample

    (sqrt(e) cos(omega), sqrt(e) sin(omega))   instead of (e, omega)
    lambda = mean_anomaly + omega              instead of mean_anomaly

Both changes have a constant Jacobian, so a prior that is uniform in
(e, omega, mean anomaly) stays uniform in the new coordinates: the inside of a
disc of radius sqrt(e_max), and a full turn for lambda. `period_b_offset` is
held fixed: `TimingLikelihood.model_times` refits the transiting planet's
period, so the likelihood does not depend on it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from ttvcompanion.domain import FloatArray
from ttvcompanion.simulation.prior import DERIVED_NAMES, PriorBounds

TWO_PI = 2.0 * np.pi


class Chi2Model(Protocol):
    """Anything with parameter names and a chi2 (e.g. `TimingLikelihood`)."""

    names: tuple[str, ...]

    def chi2(self, theta: FloatArray) -> float: ...


@dataclass(frozen=True, slots=True)
class _EccPair:
    ecc: int  # index of e in theta
    omega: int  # index of omega in theta
    e_max: float


class SamplingSpace:
    """Map between the full theta vector and the MCMC's free coordinates.

    The free coordinates are, in order: every non-angle, non-eccentricity,
    non-derived parameter (e.g. log masses, period ratio), then for the
    companion (sqrt(e) cos w, sqrt(e) sin w, lambda), then for the transiting
    planet (sqrt(e) cos w, sqrt(e) sin w) when it is eccentric.
    """

    def __init__(self, names: Sequence[str], bounds: PriorBounds, theta_fixed: FloatArray) -> None:
        self.names = tuple(names)
        idx = {n: i for i, n in enumerate(self.names)}
        self.theta_fixed = np.asarray(theta_fixed, dtype=np.float64).copy()
        special = {"ecc_c", "omega_c", "mean_anomaly_c", "ecc_b", "omega_b", *DERIVED_NAMES}
        self.plain = [i for i, n in enumerate(self.names) if n not in special]
        self.low = np.asarray(bounds.low, dtype=np.float64)[self.plain]
        self.high = np.asarray(bounds.high, dtype=np.float64)[self.plain]
        self.mean_anomaly_c = idx["mean_anomaly_c"]
        high = np.asarray(bounds.high, dtype=np.float64)
        self.pairs = [_EccPair(idx["ecc_c"], idx["omega_c"], float(high[idx["ecc_c"]]))]
        if "ecc_b" in idx:
            self.pairs.append(_EccPair(idx["ecc_b"], idx["omega_b"], float(high[idx["ecc_b"]])))
        self.labels = (
            [self.names[i] for i in self.plain]
            + ["sqrt_e_cos_w_c", "sqrt_e_sin_w_c", "lambda_c"]
            + (["sqrt_e_cos_w_b", "sqrt_e_sin_w_b"] if len(self.pairs) > 1 else [])
        )

    @property
    def ndim(self) -> int:
        return len(self.labels)

    def to_free(self, theta: FloatArray) -> FloatArray:
        z = list(np.asarray(theta, dtype=np.float64)[self.plain])
        for k, p in enumerate(self.pairs):
            r, w = np.sqrt(theta[p.ecc]), theta[p.omega]
            z += [r * np.cos(w), r * np.sin(w)]
            if k == 0:
                z.append((theta[self.mean_anomaly_c] + w) % TWO_PI)
        return np.array(z)

    def to_theta(self, z: FloatArray) -> FloatArray:
        theta = self.theta_fixed.copy()
        n = len(self.plain)
        theta[self.plain] = z[:n]
        pos = n
        for k, p in enumerate(self.pairs):
            h, s = z[pos], z[pos + 1]
            theta[p.ecc] = h * h + s * s
            theta[p.omega] = np.arctan2(s, h) % TWO_PI
            pos += 2
            if k == 0:
                theta[self.mean_anomaly_c] = (z[pos] - theta[p.omega]) % TWO_PI
                pos += 1
        return theta

    def in_prior(self, z: FloatArray) -> bool:
        n = len(self.plain)
        if np.any(z[:n] < self.low) or np.any(z[:n] > self.high):
            return False
        pos = n
        for k, p in enumerate(self.pairs):
            if z[pos] ** 2 + z[pos + 1] ** 2 > p.e_max:
                return False
            pos += 3 if k == 0 else 2
        return True


class LogPosterior:
    """Picklable log-posterior for emcee (so it can run in worker processes)."""

    def __init__(self, model: Chi2Model, space: SamplingSpace) -> None:
        self.model = model
        self.space = space

    def __call__(self, z: FloatArray) -> float:
        if not self.space.in_prior(z):
            return -np.inf
        chi2 = self.model.chi2(self.space.to_theta(z))
        return -0.5 * chi2 if np.isfinite(chi2) else -np.inf


@dataclass(frozen=True, slots=True)
class MCMCResult:
    theta: FloatArray  # (n_kept, n_params) in the original parameter names
    chi2: FloatArray  # (n_kept,)
    names: tuple[str, ...]
    acceptance: float  # mean acceptance fraction of the walkers
    autocorr_steps: FloatArray  # integrated autocorrelation time per free coordinate
    n_steps: int
    burn_in: int
    thin: int

    @property
    def converged(self) -> bool:
        """Chain is at least 50 autocorrelation times long (emcee's rule of thumb)."""
        tau = float(np.nanmax(self.autocorr_steps))
        return bool(np.isfinite(tau) and self.n_steps > 50 * tau)

    def summary(self) -> dict[str, list[float]]:
        """Median and 16th / 84th percentiles of every parameter."""
        q = np.percentile(self.theta, [50, 16, 84], axis=0)
        return {n: [float(v) for v in q[:, j]] for j, n in enumerate(self.names)}


def run_mcmc(
    model: Chi2Model,
    theta0: FloatArray,
    bounds: PriorBounds,
    *,
    n_walkers: int = 32,
    n_steps: int = 5000,
    init_scale: float = 1e-4,
    seed: int = 0,
    pool: Any = None,
    progress: bool = False,
) -> MCMCResult:
    """Sample the exact posterior around a best fit `theta0`.

    Walkers start in a tiny ball around `theta0` (relative size `init_scale`)
    and spread out by themselves. The first half of the chain is discarded as
    burn-in, and the rest is thinned by half the autocorrelation time.
    """
    import emcee

    space = SamplingSpace(model.names, bounds, theta0)
    z0 = space.to_free(theta0)
    if not space.in_prior(z0):
        raise ValueError("starting point is outside the prior")
    rng = np.random.default_rng(seed)
    scale = init_scale * np.maximum(np.abs(z0), 1e-2)
    start = z0 + scale * rng.standard_normal((n_walkers, space.ndim))
    for i in range(n_walkers):  # keep every walker inside the prior
        while not space.in_prior(start[i]):
            start[i] = z0 + scale * rng.standard_normal(space.ndim)

    sampler = emcee.EnsembleSampler(
        n_walkers,
        space.ndim,
        LogPosterior(model, space),
        pool=pool,
        moves=[(emcee.moves.DEMove(), 0.8), (emcee.moves.DESnookerMove(), 0.2)],
    )
    sampler.random_state = np.random.RandomState(seed).get_state()
    sampler.run_mcmc(start, n_steps, progress=progress)

    tau = np.asarray(sampler.get_autocorr_time(tol=0, quiet=True), dtype=np.float64)
    burn = n_steps // 2
    thin = max(1, int(np.nanmax(tau) / 2)) if np.all(np.isfinite(tau)) else 1
    chain = sampler.get_chain(discard=burn, thin=thin, flat=True)
    log_p = sampler.get_log_prob(discard=burn, thin=thin, flat=True)
    theta = np.array([space.to_theta(z) for z in chain])
    return MCMCResult(
        theta=theta,
        chi2=-2.0 * log_p,
        names=space.names,
        acceptance=float(np.mean(sampler.acceptance_fraction)),
        autocorr_steps=tau,
        n_steps=n_steps,
        burn_in=burn,
        thin=thin,
    )
