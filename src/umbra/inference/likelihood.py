"""Exact timing likelihood: check the neural posterior against the data itself.

The network posterior q(theta | x) is an approximation. For transit timing the
exact likelihood is cheap: the simulator is deterministic and the timing noise
is Gaussian, so

    -2 log p(x | theta) = chi2 = sum_n ((t_obs,n - t_sim,n(theta)) / sigma_n)^2 + const.

This module computes that chi2 for posterior draws and uses it to
  - importance-reweight NPE samples (weights = likelihood * prior / q), which
    turns the approximate posterior into the exact one when enough draws
    carry weight (effective sample size, ESS, tells how many do), and
  - refine the best draws with a local optimiser, which answers "does ANY
    configuration in this mode actually fit the data?".

Nuisance ephemeris: the network sees O-C after a linear fit, so it cannot
know the transiting planet's exact reference time and mean period. The chi2
therefore removes the best weighted linear trend in epoch from the residuals
(t_obs - t_sim). For a flat prior on that small correction this equals
marginalising it out up to a constant that is the same for every theta.

No torch here: callers pass log q values computed elsewhere.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares

from umbra.domain import FloatArray, LinearEphemeris, PlanetarySystem, TransitTimes
from umbra.inference.predict import phase_at
from umbra.simulation.nbody import TransitTimeSimulator, UnstableSystemError
from umbra.simulation.prior import DERIVED_NAMES, system_from_posterior
from umbra.timing.ephemeris import fit_linear_ephemeris

ANGLE_NAMES = ("omega_c", "mean_anomaly_c", "omega_b", "omega_d", "mean_anomaly_d")
# Low-order resonances whose TTV super-periods match Kepler-88's (~670 d).
RESONANCES: dict[str, float] = {"2:1": 2.0, "5:2": 2.5, "3:1": 3.0}


def linear_marginal_residuals(
    epochs: NDArray[np.int64], resid: FloatArray, sigma: FloatArray
) -> FloatArray:
    """Residuals / sigma after removing the best weighted line a + b * epoch."""
    w = 1.0 / sigma**2
    design = np.column_stack([np.ones(len(epochs)), epochs.astype(np.float64)])
    coef = np.linalg.solve(design.T @ (design * w[:, None]), design.T @ (w * resid))
    out: FloatArray = (resid - design @ coef) / sigma
    return out


def linear_marginal_chi2(epochs: NDArray[np.int64], resid: FloatArray, sigma: FloatArray) -> float:
    """chi2 of residuals after removing the best weighted line a + b * epoch."""
    return float(np.sum(linear_marginal_residuals(epochs, resid, sigma) ** 2))


class TimingLikelihood:
    """chi2(theta) of measured transit times under the N-body model.

    t_ref must be the time origin the model was trained with (the first
    observation window start), because the companion's mean anomaly in theta
    is defined there.
    """

    def __init__(
        self,
        transits: TransitTimes,
        names: Sequence[str],
        stellar_mass: float,
        t_ref: float,
        simulator: TransitTimeSimulator,
        match_iterations: int = 3,
        jitter_days: float = 0.0,
        companion: TransitTimes | None = None,
    ) -> None:
        self.match_iterations = match_iterations
        self.jitter_days = jitter_days
        self.transits = transits
        self.names = tuple(names)
        self.stellar_mass = stellar_mass
        self.t_ref = t_ref
        self.simulator = simulator
        self.ephemeris = fit_linear_ephemeris(transits)
        self.phase_b, _ = phase_at(t_ref, self.ephemeris)
        self.span = float(np.max(transits.times_bjd) - t_ref + self.ephemeris.period_days)
        # Optional measured transits of the companion itself (joint fit). Unlike
        # b's, its phase and period are physical parameters, not nuisances, so
        # its residuals get no linear-ephemeris removal.
        self.companion = companion
        self.companion_ephemeris = None if companion is None else fit_linear_ephemeris(companion)
        if companion is not None and self.companion_ephemeris is not None:
            last = float(np.max(companion.times_bjd)) + self.companion_ephemeris.period_days
            self.span = max(self.span, last - t_ref)

    @property
    def sigma(self) -> FloatArray:
        """Per-transit errors with the jitter added in quadrature (days)."""
        out: FloatArray = np.sqrt(self.transits.sigma_days**2 + self.jitter_days**2)
        return out

    @property
    def quoted_sigma_all(self) -> FloatArray:
        """Quoted errors of every fitted transit (b, then the companion if given)."""
        if self.companion is None:
            return self.transits.sigma_days
        return np.concatenate([self.transits.sigma_days, self.companion.sigma_days])

    @property
    def sigma_all(self) -> FloatArray:
        """`quoted_sigma_all` with the jitter added in quadrature."""
        out: FloatArray = np.sqrt(self.quoted_sigma_all**2 + self.jitter_days**2)
        return out

    def with_jitter(self, jitter_days: float) -> TimingLikelihood:
        """The same likelihood with every error bar inflated by `jitter_days` in quadrature."""
        other = copy.copy(self)
        other.jitter_days = float(jitter_days)
        return other

    def neg2_log_like(self, theta: FloatArray) -> float:
        """-2 log L including the error-bar normalisation (inf if unstable).

        Unlike chi2, this can compare fits with different jitter: inflating the
        errors lowers chi2 but raises sum(log sigma^2).
        """
        return self.chi2(theta) + float(np.sum(np.log(self.sigma_all**2)))

    def _system(self, theta: FloatArray, phase_b: float, scale: float) -> PlanetarySystem:
        system = system_from_posterior(
            theta, self.names, self.ephemeris.period_days, self.stellar_mass, phase_b
        )
        planets = tuple(replace(p, period_days=p.period_days * scale) for p in system.planets)
        return replace(system, planets=planets)

    def _times_at(
        self, system: PlanetarySystem, planet: int, eph: LinearEphemeris, observed: TransitTimes
    ) -> FloatArray:
        """Simulated times of one planet at its observed epochs (NaN where none was found)."""
        sim = self.simulator.transit_times(system, self.span, planet=planet) + self.t_ref
        sim_epochs = np.rint((sim - eph.t0_bjd) / eph.period_days).astype(np.int64)
        out = np.full(len(observed), np.nan)
        pos = {int(e): i for i, e in enumerate(sim_epochs)}
        for k, e in enumerate(observed.epochs):
            if int(e) in pos:
                out[k] = sim[pos[int(e)]]
        return out

    def _simulate(self, theta: FloatArray, phase_b: float, scale: float) -> FloatArray:
        """Simulated times of b at the observed epochs (NaN where none was found)."""
        system = self._system(theta, phase_b, scale)
        return self._times_at(system, 0, self.ephemeris, self.transits)

    def _match(self, theta: FloatArray) -> tuple[float, float]:
        """Phase of b at t_ref and period scale that align the model with the data.

        The network never sees the transiting planet's exact orbital phase at
        t_ref or its exact period (only O-C after a linear fit). They are
        nuisances, so they are fitted here: shift the phase and rescale both
        periods (keeping the ratio) until the model's linear ephemeris matches
        the data's. Raises UnstableSystemError if the system is unstable or
        transits cannot be aligned.
        """
        t, eph = self.transits, self.ephemeris
        phase, scale = self.phase_b, 1.0
        w = 1.0 / self.sigma**2
        e_ref = np.ceil((self.t_ref - eph.t0_bjd) / eph.period_days)
        design = np.column_stack([np.ones(len(t)), t.epochs - e_ref])
        normal = design.T @ (design * w[:, None])
        for _ in range(self.match_iterations):
            model = self._simulate(theta, phase, scale)
            if np.any(np.isnan(model)):
                raise UnstableSystemError("simulated transits do not align with the data")
            shift, slope = np.linalg.solve(normal, design.T @ (w * (t.times_bjd - model)))
            # Model early (shift > 0) -> less orbital phase elapsed at t_ref.
            phase = (phase - 2 * np.pi * shift / eph.period_days) % (2 * np.pi)
            scale *= 1.0 + slope / eph.period_days
        return phase, scale

    def matched_system(self, theta: FloatArray) -> PlanetarySystem:
        """The simulator input `model_times` uses: osculating Jacobi elements at t_ref."""
        return self._system(theta, *self._match(theta))

    def model_times(self, theta: FloatArray) -> FloatArray:
        """Model transit times at the observed epochs, phase- and period-matched (`_match`)."""
        model = self._simulate(theta, *self._match(theta))
        if np.any(np.isnan(model)):
            raise UnstableSystemError("simulated transits do not align with the data")
        return model

    def residuals(self, theta: FloatArray) -> FloatArray:
        """(t_obs - t_model) / sigma: b's after removing a linear ephemeris, then
        the companion's (if given) as they are.

        Raises UnstableSystemError if the system is unstable or misaligned.
        """
        t = self.transits
        resid = t.times_bjd - self.model_times(theta)
        rb = linear_marginal_residuals(t.epochs, resid, self.sigma)
        if self.companion is None or self.companion_ephemeris is None:
            return rb
        c = self.companion
        model_c = self._times_at(self.matched_system(theta), 1, self.companion_ephemeris, c)
        if np.any(np.isnan(model_c)):
            raise UnstableSystemError("simulated companion transits do not align with the data")
        sigma_c = np.sqrt(c.sigma_days**2 + self.jitter_days**2)
        return np.concatenate([rb, (c.times_bjd - model_c) / sigma_c])

    def chi2(self, theta: FloatArray) -> float:
        """chi2 after removing a linear ephemeris; inf if unstable or misaligned."""
        try:
            return float(np.sum(self.residuals(theta) ** 2))
        except UnstableSystemError:
            return float("inf")


def _chi2_chunk(args: tuple[TimingLikelihood, FloatArray]) -> FloatArray:
    like, thetas = args
    return np.array([like.chi2(th) for th in thetas])


def chi2_many(like: TimingLikelihood, thetas: FloatArray, n_workers: int = 1) -> FloatArray:
    """chi2 for many draws, optionally in parallel processes."""
    if n_workers <= 1:
        return _chi2_chunk((like, thetas))
    from concurrent.futures import ProcessPoolExecutor

    chunks = np.array_split(thetas, n_workers * 4)
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        return np.concatenate(list(pool.map(_chi2_chunk, [(like, c) for c in chunks])))


def _companion_period_chunk(args: tuple[TimingLikelihood, FloatArray]) -> FloatArray:
    like, thetas = args
    return np.array([like.matched_system(th).planets[1].period_days for th in thetas])


def companion_periods(like: TimingLikelihood, thetas: FloatArray, n_workers: int = 1) -> FloatArray:
    """Companion's osculating Jacobi period at t_ref, exactly as simulated.

    Not period_ratio * (mean period of b): `model_times` rescales both periods
    so the model matches the data, and b's osculating period differs from its
    mean transit spacing near resonance (10.914 vs 10.953 d for Kepler-88 b).
    """
    if n_workers <= 1:
        return _companion_period_chunk((like, thetas))
    from concurrent.futures import ProcessPoolExecutor

    chunks = np.array_split(thetas, n_workers * 4)
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        parts = pool.map(_companion_period_chunk, [(like, c) for c in chunks])
        return np.concatenate(list(parts))


@dataclass(frozen=True, slots=True)
class ImportanceResult:
    weights: FloatArray  # normalised, sum to 1
    ess: float  # effective sample size, 1 / sum(w^2)


def importance_weights(
    chi2: FloatArray, log_q: FloatArray, in_support: FloatArray
) -> ImportanceResult:
    """Weights p(x|theta) p(theta) / q(theta|x) for draws from q.

    The prior is uniform on its box, so it only enters through `in_support`.
    """
    log_w = -0.5 * chi2 - log_q
    log_w = np.where(np.asarray(in_support, dtype=bool) & np.isfinite(log_w), log_w, -np.inf)
    if not np.any(np.isfinite(log_w)):
        raise ValueError("no draw has finite weight")
    w = np.exp(log_w - np.max(log_w))
    w /= w.sum()
    return ImportanceResult(weights=w, ess=float(1.0 / np.sum(w**2)))


def mode_of(period_ratio: FloatArray, half_width: float = 0.15) -> NDArray[Any]:
    """Label each draw with the nearest resonance ('2:1', ...) or 'other'."""
    labels = np.full(len(period_ratio), "other", dtype=object)
    for name, centre in RESONANCES.items():
        labels[np.abs(period_ratio - centre) < half_width] = name
    return labels


def refine(
    like: TimingLikelihood,
    theta0: FloatArray,
    low: FloatArray,
    high: FloatArray,
    max_evals: int = 100,
) -> tuple[FloatArray, float]:
    """Local least-squares fit of the transit times from one draw.

    Trust-region least squares on the per-transit residuals (much more
    reliable than a simplex search on chi2 alone). Angles may wrap around;
    other parameters stay inside the prior box. `period_b_offset` is held
    fixed: period matching in `model_times` makes the fit independent of it.
    """
    names = like.names
    free = np.array([n not in DERIVED_NAMES for n in names])
    angles = np.array([n in ANGLE_NAMES for n in names])[free]
    lo = np.where(angles, -2 * np.pi, low[free])
    hi = np.where(angles, 4 * np.pi, high[free])
    span = hi - lo
    x0 = np.clip(theta0[free], lo + 1e-6 * span, hi - 1e-6 * span)
    n = len(like.sigma_all)  # b's transits plus the companion's in a joint fit

    def full(x: FloatArray) -> FloatArray:
        th = np.array(theta0, dtype=np.float64)
        x = np.array(x, dtype=np.float64)
        x[angles] = np.mod(x[angles], 2 * np.pi)
        th[free] = x
        return th

    def resid(x: FloatArray) -> FloatArray:
        try:
            return like.residuals(full(x))
        except UnstableSystemError:
            return np.full(n, 1e3)

    res = least_squares(
        resid, x0, bounds=(lo, hi), x_scale="jac", diff_step=1e-6, max_nfev=max_evals
    )
    best = full(res.x)
    return best, like.chi2(best)


def fit_jitter(resid_days: FloatArray, sigma_days: FloatArray) -> float:
    """Maximum-likelihood extra error s (days), added in quadrature to every sigma.

    Minimises sum(r^2 / (sigma^2 + s^2) + log(sigma^2 + s^2)). Returns 0 when the
    residuals are already consistent with the quoted errors.
    """
    from scipy.optimize import minimize_scalar

    r2, s2 = resid_days**2, sigma_days**2

    def f(log_s: float) -> float:
        v = s2 + np.exp(2 * log_s)
        return float(np.sum(r2 / v + np.log(v)))

    hi = np.log(max(float(np.sqrt(np.mean(r2))), 1e-9)) + 1.0
    lo = np.log(float(np.min(sigma_days))) - 5.0
    res = minimize_scalar(f, bounds=(lo, hi), method="bounded")
    zero = float(np.sum(r2 / s2 + np.log(s2)))
    return float(np.exp(res.x)) if res.fun < zero else 0.0


def residual_fap(times: FloatArray, norm_resid: FloatArray, period: float) -> float:
    """False-alarm probability of the strongest periodic signal in residuals / sigma.

    Small (< 1e-3) means the residuals still have a periodic pattern, i.e. a
    signal the model misses; large means they look like white noise.
    """
    from astropy.timeseries import LombScargle

    span = float(np.ptp(times))
    ls = LombScargle(times, norm_resid, np.ones_like(norm_resid))
    fmin, fmax = 1.0 / span, 0.5 / period
    _, power = ls.autopower(minimum_frequency=fmin, maximum_frequency=fmax)
    return float(
        ls.false_alarm_probability(
            float(np.max(power)), minimum_frequency=fmin, maximum_frequency=fmax
        )
    )
