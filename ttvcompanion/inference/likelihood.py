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
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares

from ttvcompanion.domain import (
    FloatArray,
    LinearEphemeris,
    Mission,
    PlanetarySystem,
    TransitTimes,
)
from ttvcompanion.inference.predict import phase_at
from ttvcompanion.simulation.duration import NonTransitingError, transit_duration_variations
from ttvcompanion.simulation.nbody import TransitStates, TransitTimeSimulator, UnstableSystemError
from ttvcompanion.simulation.prior import (
    DERIVED_NAMES,
    GEOMETRY_BOUNDS,
    GEOMETRY_NAMES,
    system_from_posterior,
)
from ttvcompanion.timing.ephemeris import fit_linear_ephemeris

ANGLE_NAMES = ("omega_c", "mean_anomaly_c", "omega_b", "omega_d", "mean_anomaly_d")
# Low-order resonances whose TTV super-periods match Kepler-88's (~670 d).
RESONANCES: dict[str, float] = {"2:1": 2.0, "5:2": 2.5, "3:1": 3.0}


def linear_marginal_residuals(
    epochs: NDArray[np.int64],
    resid: FloatArray,
    sigma: FloatArray,
    offsets: FloatArray | None = None,
) -> FloatArray:
    """Residuals / sigma after removing the best weighted line a + b * epoch.

    `offsets` adds columns to the line, e.g. one free shift per mission
    (`mission_columns`).
    """
    design = np.column_stack([np.ones(len(epochs)), epochs.astype(np.float64)])
    if offsets is not None:
        design = np.column_stack([design, offsets])
    out: FloatArray = (resid - design @ _weighted_coef(design, resid, sigma)) / sigma
    return out


def _weighted_coef(design: FloatArray, y: FloatArray, sigma: FloatArray) -> FloatArray:
    """Weighted least-squares coefficients of `y` on the columns of `design`."""
    w = 1.0 / sigma**2
    coef = np.linalg.solve(design.T @ (design * w[:, None]), design.T @ (w * y))
    return np.asarray(coef, dtype=np.float64)


def mission_columns(transits: TransitTimes, shifted: Sequence[Mission]) -> FloatArray:
    """One 0/1 column per mission in `shifted`: 1 for the transits it observed."""
    cols = [[float(m is s) for m in transits.missions] for s in shifted]
    return np.array(cols, dtype=np.float64).reshape(len(shifted), len(transits)).T


def linear_marginal_chi2(epochs: NDArray[np.int64], resid: FloatArray, sigma: FloatArray) -> float:
    """chi2 of residuals after removing the best weighted line a + b * epoch."""
    return float(np.sum(linear_marginal_residuals(epochs, resid, sigma) ** 2))


def with_geometry(
    names: Sequence[str],
    low: FloatArray,
    high: FloatArray,
    geometry: Sequence[str] = ("impact_b",),
    bounds: dict[str, tuple[float, float]] | None = None,
) -> tuple[tuple[str, ...], FloatArray, FloatArray]:
    """Append geometry parameters (`impact_b`, `impact_b_c`) to names and bounds.

    They are ordinary bounded parameters for `refine`, MCMC and nested
    sampling. `bounds` overrides `GEOMETRY_BOUNDS`, e.g. to keep b̄ where the
    chord duration model is accurate (b̄ ≲ 0.75, design §2).
    """
    box = {**GEOMETRY_BOUNDS, **(bounds or {})}
    extra = [g for g in geometry if g not in names]
    for g in extra:
        if g not in GEOMETRY_NAMES:
            raise ValueError(f"unknown geometry parameter {g!r}")
    lo = np.concatenate([np.asarray(low, float), [box[g][0] for g in extra]])
    hi = np.concatenate([np.asarray(high, float), [box[g][1] for g in extra]])
    return (*names, *extra), lo, hi


@dataclass(frozen=True, slots=True)
class Chi2Parts:
    """chi2 split by data type: transit times (b and companion) and TDVs."""

    time: float
    tdv_b: float
    tdv_c: float
    n_time: int
    n_tdv_b: int
    n_tdv_c: int

    @property
    def tdv(self) -> float:
        return self.tdv_b + self.tdv_c

    @property
    def n_tdv(self) -> int:
        return self.n_tdv_b + self.n_tdv_c

    @property
    def total(self) -> float:
        return self.time + self.tdv


def tdv_residuals(
    tdv: FloatArray,
    sigma: FloatArray,
    r: FloatArray,
    v_sky: FloatArray,
    impact_b: float,
    radius_ratio: float,
) -> FloatArray:
    """(tdv_obs - tdv_model - c) / sigma with the best weighted constant c removed.

    The model is the Holczer-style template stretch (`simulation.duration`),
    referenced to the weighted mean like the data's template; c absorbs what
    is left of the unknown template reference. Raises UnstableSystemError if
    some transit would not happen at this impact parameter.
    """
    w = 1.0 / sigma**2
    try:
        model = transit_duration_variations(r, v_sky, impact_b, radius_ratio, weights=w)
    except NonTransitingError as err:
        raise UnstableSystemError(str(err)) from err
    d = tdv - model
    out: FloatArray = (d - np.sum(w * d) / np.sum(w)) / sigma
    return out


def _finite_tdv(transits: TransitTimes | None) -> NDArray[np.bool_]:
    if transits is None:
        return np.zeros(0, dtype=bool)
    if transits.tdv is None:
        return np.zeros(len(transits), dtype=bool)
    return np.asarray(np.isfinite(transits.tdv), dtype=bool)


class TimingLikelihood:
    """chi2(theta) of measured transit times (and optionally durations) under the N-body model.

    t_ref must be the time origin the model was trained with (the first
    observation window start), because the companion's mean anomaly in theta
    is defined there.

    With `durations=True` the transit duration variations (TDVs) of b, and of
    the companion in a joint fit, are fitted too. theta must then carry
    `impact_b` (and `impact_b_c` if the companion has TDVs), the mean impact
    parameters; the radius ratios are fixed. The
    TDV residuals come after all timing residuals, so `refine`, `chi2_many`,
    MCMC and nested sampling see one longer residual vector. With the
    default `durations=False` everything is exactly as before.

    `with_mission_offsets()` gives every mission but the one with the most
    transits of b a free timing offset, separately for each planet. The offsets
    are linear, so they are solved for exactly, like b's ephemeris.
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
        durations: bool = False,
        tdv_jitter: float = 0.0,
        radius_ratio: float = 0.0,
        radius_ratio_c: float = 0.0,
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

        # Durations (TDVs): which transits have one, and the fixed geometry.
        self.durations = durations
        self.shifted: tuple[Mission, ...] = ()  # missions with a free offset
        self.tdv_jitter = float(tdv_jitter)
        self.radius_ratio = float(radius_ratio)
        self.radius_ratio_c = float(radius_ratio_c)
        self.tdv_mask_b = _finite_tdv(transits) if durations else np.zeros(len(transits), bool)
        self.tdv_mask_c = (
            _finite_tdv(companion)
            if durations
            else np.zeros(0 if companion is None else len(companion), bool)
        )
        if durations:
            if not (self.tdv_mask_b.any() or self.tdv_mask_c.any()):
                raise ValueError("durations=True but no transit has a finite TDV")
            if not hasattr(simulator, "transit_states"):
                raise TypeError(f"{type(simulator).__name__} cannot report transit states")
            for name, mask in (("impact_b", self.tdv_mask_b), ("impact_b_c", self.tdv_mask_c)):
                if mask.any() and name not in self.names:
                    raise ValueError(f"durations=True needs {name!r} in names")

    # -- sizes and errors ---------------------------------------------------

    @property
    def n_time(self) -> int:
        """Number of timing residuals (b's transits plus the companion's)."""
        return len(self.transits) + (0 if self.companion is None else len(self.companion))

    @property
    def n_tdv_b(self) -> int:
        return int(self.tdv_mask_b.sum())

    @property
    def n_tdv_c(self) -> int:
        return int(self.tdv_mask_c.sum())

    @property
    def tdv_slice(self) -> slice:
        """Where the TDV residuals sit in `residuals()` (b's first, then the companion's)."""
        return slice(self.n_time, self.n_time + self.n_tdv_b + self.n_tdv_c)

    @property
    def sigma(self) -> FloatArray:
        """Per-transit errors with the jitter added in quadrature (days)."""
        out: FloatArray = np.sqrt(self.transits.sigma_days**2 + self.jitter_days**2)
        return out

    def _quoted_sigma_tdv(self) -> FloatArray:
        parts = []
        if self.n_tdv_b:
            assert self.transits.sigma_tdv is not None
            parts.append(self.transits.sigma_tdv[self.tdv_mask_b])
        if self.n_tdv_c:
            assert self.companion is not None and self.companion.sigma_tdv is not None
            parts.append(self.companion.sigma_tdv[self.tdv_mask_c])
        return np.concatenate(parts) if parts else np.zeros(0)

    @property
    def sigma_tdv(self) -> FloatArray:
        """TDV errors of the fitted TDVs, with `tdv_jitter` in quadrature (fractional)."""
        out: FloatArray = np.sqrt(self._quoted_sigma_tdv() ** 2 + self.tdv_jitter**2)
        return out

    @property
    def quoted_sigma_all(self) -> FloatArray:
        """Quoted errors of every fitted transit time (b, then the companion if given).

        Timing only: these are the errors the timing jitter is fitted against.
        """
        if self.companion is None:
            return self.transits.sigma_days
        return np.concatenate([self.transits.sigma_days, self.companion.sigma_days])

    @property
    def sigma_all(self) -> FloatArray:
        """Errors of every residual: times with the jitter, then TDVs with the TDV jitter."""
        times: FloatArray = np.sqrt(self.quoted_sigma_all**2 + self.jitter_days**2)
        if not self.durations:
            return times
        return np.concatenate([times, self.sigma_tdv])

    def with_jitter(self, jitter_days: float) -> TimingLikelihood:
        """The same likelihood with every timing error inflated by `jitter_days` in quadrature."""
        other = copy.copy(self)
        other.jitter_days = float(jitter_days)
        return other

    def with_tdv_jitter(self, tdv_jitter: float) -> TimingLikelihood:
        """The same likelihood with every TDV error inflated by `tdv_jitter` in quadrature."""
        other = copy.copy(self)
        other.tdv_jitter = float(tdv_jitter)
        return other

    def with_mission_offsets(self) -> TimingLikelihood:
        """The same likelihood with a free timing offset for every mission but the main one.

        Raises ValueError unless b was observed by more than one mission.
        """
        counts = Counter(self.transits.missions)
        if len(counts) < 2:
            raise ValueError("mission offsets need transits of b from two or more missions")
        main = counts.most_common(1)[0][0]
        other = copy.copy(self)
        other.shifted = tuple(m for m in counts if m is not main)
        return other

    def _offsets_b(self) -> FloatArray | None:
        return mission_columns(self.transits, self.shifted) if self.shifted else None

    def _companion_residuals(self, resid: FloatArray, sigma: FloatArray) -> FloatArray:
        """The companion's residuals / sigma, after its free mission offsets if any."""
        c = self.companion
        assert c is not None
        seen = [m for m in self.shifted if m in c.missions]
        if seen:
            cols = mission_columns(c, seen)
            resid = resid - cols @ _weighted_coef(cols, resid, sigma)
        out: FloatArray = resid / sigma
        return out

    def mission_offsets(self, theta: FloatArray) -> dict[str, dict[str, float]]:
        """Fitted offsets [d] as {"b": {"tess": ...}, "c": {...}}; positive = observed late."""
        out: dict[str, dict[str, float]] = {"b": {}}
        if not self.shifted:
            return out
        t = self.transits
        system = self.matched_system(theta)
        resid = t.times_bjd - self._times_at(system, 0, self.ephemeris, t)
        cols = mission_columns(t, self.shifted)
        design = np.column_stack([np.ones(len(t)), t.epochs.astype(np.float64), cols])
        coef = _weighted_coef(design, resid, self.sigma)[2:]
        out["b"] = {m.value: float(v) for m, v in zip(self.shifted, coef, strict=True)}
        c = self.companion
        if c is None or self.companion_ephemeris is None:
            return out
        out["c"] = {}
        seen = [m for m in self.shifted if m in c.missions]
        if seen:
            resid_c = c.times_bjd - self._times_at(system, 1, self.companion_ephemeris, c)
            sigma_c = np.sqrt(c.sigma_days**2 + self.jitter_days**2)
            coef = _weighted_coef(mission_columns(c, seen), resid_c, sigma_c)
            out["c"] = {m.value: float(v) for m, v in zip(seen, coef, strict=True)}
        return out

    def neg2_log_like(self, theta: FloatArray) -> float:
        """-2 log L including the error-bar normalisation (inf if unstable).

        Unlike chi2, this can compare fits with different jitter: inflating the
        errors lowers chi2 but raises sum(log sigma^2).
        """
        return self.chi2(theta) + float(np.sum(np.log(self.sigma_all**2)))

    # -- model --------------------------------------------------------------

    def _system(self, theta: FloatArray, phase_b: float, scale: float) -> PlanetarySystem:
        system = system_from_posterior(
            theta, self.names, self.ephemeris.period_days, self.stellar_mass, phase_b
        )
        planets = tuple(replace(p, period_days=p.period_days * scale) for p in system.planets)
        return replace(system, planets=planets)

    def _at_epochs(
        self, sim_times: FloatArray, eph: LinearEphemeris, observed: TransitTimes
    ) -> NDArray[np.int64]:
        """Index into the simulated transits for each observed epoch (-1 where none)."""
        sim_epochs = np.rint((sim_times - eph.t0_bjd) / eph.period_days).astype(np.int64)
        pos = {int(e): i for i, e in enumerate(sim_epochs)}
        return np.array([pos.get(int(e), -1) for e in observed.epochs], dtype=np.int64)

    def _times_at(
        self, system: PlanetarySystem, planet: int, eph: LinearEphemeris, observed: TransitTimes
    ) -> FloatArray:
        """Simulated times of one planet at its observed epochs (NaN where none was found)."""
        sim = self.simulator.transit_times(system, self.span, planet=planet) + self.t_ref
        idx = self._at_epochs(sim, eph, observed)
        return np.where(idx >= 0, sim[idx], np.nan)

    def _states_at(
        self, system: PlanetarySystem, planet: int, eph: LinearEphemeris, observed: TransitTimes
    ) -> TransitStates:
        """Times, r and sky speed of one planet at its observed epochs (NaN where none).

        One N-body run gives both the times and the states. For TTVFast the
        states need a small tilt that moves the times by ~0.01 s (PR 2), far
        below any timing error.
        """
        states = self.simulator.transit_states(system, self.span, planet=planet)  # type: ignore[attr-defined]
        sim = states.times + self.t_ref
        idx = self._at_epochs(sim, eph, observed)
        ok = idx >= 0
        return TransitStates(
            times=np.where(ok, sim[idx], np.nan),
            r=np.where(ok, states.r[idx], np.nan),
            v_sky=np.where(ok, states.v_sky[idx], np.nan),
        )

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
        offsets = self._offsets_b()
        if offsets is not None:  # align with the main mission; the offsets absorb the rest
            design = np.column_stack([design, offsets])
        normal = design.T @ (design * w[:, None])
        for _ in range(self.match_iterations):
            model = self._simulate(theta, phase, scale)
            if np.any(np.isnan(model)):
                raise UnstableSystemError("simulated transits do not align with the data")
            shift, slope = np.linalg.solve(normal, design.T @ (w * (t.times_bjd - model)))[:2]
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

    def _value(self, theta: FloatArray, name: str) -> float:
        return float(theta[self.names.index(name)])

    def _residuals_with_durations(self, theta: FloatArray) -> FloatArray:
        system = self.matched_system(theta)
        t = self.transits
        sb = self._states_at(system, 0, self.ephemeris, t)
        if np.any(np.isnan(sb.times)):
            raise UnstableSystemError("simulated transits do not align with the data")
        resid_b = t.times_bjd - sb.times
        parts = [linear_marginal_residuals(t.epochs, resid_b, self.sigma, self._offsets_b())]
        sc = None
        c = self.companion
        if c is not None and self.companion_ephemeris is not None:
            sc = self._states_at(system, 1, self.companion_ephemeris, c)
            if np.any(np.isnan(sc.times)):
                raise UnstableSystemError("simulated companion transits do not align with the data")
            sigma_c = np.sqrt(c.sigma_days**2 + self.jitter_days**2)
            parts.append(self._companion_residuals(c.times_bjd - sc.times, sigma_c))
        if self.n_tdv_b:
            assert t.tdv is not None and t.sigma_tdv is not None
            m = self.tdv_mask_b
            sig = np.sqrt(t.sigma_tdv[m] ** 2 + self.tdv_jitter**2)
            parts.append(
                tdv_residuals(
                    t.tdv[m],
                    sig,
                    sb.r[m],
                    sb.v_sky[m],
                    self._value(theta, "impact_b"),
                    self.radius_ratio,
                )
            )
        if self.n_tdv_c:
            assert c is not None and c.tdv is not None and c.sigma_tdv is not None
            assert sc is not None
            m = self.tdv_mask_c
            sig = np.sqrt(c.sigma_tdv[m] ** 2 + self.tdv_jitter**2)
            parts.append(
                tdv_residuals(
                    c.tdv[m],
                    sig,
                    sc.r[m],
                    sc.v_sky[m],
                    self._value(theta, "impact_b_c"),
                    self.radius_ratio_c,
                )
            )
        return np.concatenate(parts)

    def residuals(self, theta: FloatArray) -> FloatArray:
        """(data - model) / sigma: b's times after removing a linear ephemeris, the
        companion's times (if given) as they are, then (with `durations=True`)
        b's and the companion's TDVs, each after removing a weighted constant.

        Raises UnstableSystemError if the system is unstable or misaligned.
        """
        if self.durations:
            return self._residuals_with_durations(theta)
        t = self.transits
        resid = t.times_bjd - self.model_times(theta)
        rb = linear_marginal_residuals(t.epochs, resid, self.sigma, self._offsets_b())
        if self.companion is None or self.companion_ephemeris is None:
            return rb
        c = self.companion
        model_c = self._times_at(self.matched_system(theta), 1, self.companion_ephemeris, c)
        if np.any(np.isnan(model_c)):
            raise UnstableSystemError("simulated companion transits do not align with the data")
        sigma_c = np.sqrt(c.sigma_days**2 + self.jitter_days**2)
        return np.concatenate([rb, self._companion_residuals(c.times_bjd - model_c, sigma_c)])

    def chi2(self, theta: FloatArray) -> float:
        """chi2 after removing a linear ephemeris; inf if unstable or misaligned."""
        try:
            return float(np.sum(self.residuals(theta) ** 2))
        except UnstableSystemError:
            return float("inf")

    def chi2_parts(self, theta: FloatArray) -> Chi2Parts:
        """chi2 of the times and of b's and the companion's TDVs, separately (inf if unstable)."""
        nb, nc = self.n_tdv_b, self.n_tdv_c
        try:
            r2 = self.residuals(theta) ** 2
        except UnstableSystemError:
            inf = float("inf")
            return Chi2Parts(inf, inf if nb else 0.0, inf if nc else 0.0, self.n_time, nb, nc)
        n = self.n_time
        return Chi2Parts(
            time=float(np.sum(r2[:n])),
            tdv_b=float(np.sum(r2[n : n + nb])),
            tdv_c=float(np.sum(r2[n + nb : n + nb + nc])),
            n_time=n,
            n_tdv_b=nb,
            n_tdv_c=nc,
        )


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
