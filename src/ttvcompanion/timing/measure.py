"""Measure individual mid-transit times from a light curve.

Two stages per transit:

1. `search_transit_time`: matched filter over a wide window. For each trial
   centre the model ``baseline(t) - depth * shape(t)`` is linear in
   (offset, slope, depth), so each trial is one small least-squares solve.
   This finds transits even when TTVs move them hours from the prediction
   (Kepler-88 b is ~10 h off).
2. `measure_transit_time`: non-linear fit of a trapezoid times a linear
   baseline, started from the search result, with a Jacobian-based error.

The trapezoid shape is simple and adequate for timing, because mid-transit
time is set mostly by ingress/egress, not limb darkening.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from ttvcompanion.domain import FloatArray


def trapezoid(
    t: FloatArray, tc: float, depth: float, duration: float, ingress: float
) -> FloatArray:
    """Normalized flux of a symmetric trapezoid transit centred at tc."""
    ingress = float(np.clip(ingress, 1e-6, duration / 2))
    x = np.abs(t - tc)
    half = duration / 2
    flux = np.ones_like(t)
    flat = x <= half - ingress
    slope = (x > half - ingress) & (x < half)
    flux[flat] -= depth
    flux[slope] -= depth * (half - x[slope]) / ingress
    return flux


def _shape(t: FloatArray, tc: float, duration: float, ingress: float) -> FloatArray:
    """Unit-depth transit profile (0 out of transit, 1 at full depth)."""
    return 1.0 - trapezoid(t, tc, 1.0, duration, ingress)


@dataclass(frozen=True, slots=True)
class TransitFit:
    tc: float
    tc_err: float
    depth: float
    duration: float
    ingress: float
    baseline: tuple[float, float]  # flux = b0 + b1 * (t - tc) outside transit
    delta_chi2: float  # improvement over a no-transit (baseline only) model
    n_points: int


@dataclass(frozen=True, slots=True)
class SearchResult:
    tc: float
    depth: float
    delta_chi2: float


def search_transit_time(
    time: FloatArray,
    flux: FloatArray,
    flux_err: FloatArray,
    duration: float,
    t_lo: float,
    t_hi: float,
    step: float | None = None,
) -> SearchResult:
    """Grid search for the best transit centre in [t_lo, t_hi]."""
    w = 1.0 / flux_err
    step = step or duration / 20
    t_mid = 0.5 * (t_lo + t_hi)
    base = np.column_stack([np.ones_like(time), time - t_mid]) * w[:, None]
    yw = flux * w
    chi2_null = float(np.sum((yw - base @ np.linalg.lstsq(base, yw, rcond=None)[0]) ** 2))

    best = SearchResult(tc=t_mid, depth=0.0, delta_chi2=0.0)
    for tc in np.arange(t_lo, t_hi + step, step):
        s = _shape(time, tc, duration, duration / 8)
        if s.sum() < 3:  # fewer than ~3 in-transit points: not testable here
            continue
        design = np.column_stack([base, -s * w])
        coef, *_ = np.linalg.lstsq(design, yw, rcond=None)
        if coef[2] <= 0:
            continue
        dchi2 = chi2_null - float(np.sum((yw - design @ coef) ** 2))
        if dchi2 > best.delta_chi2:
            best = SearchResult(tc=float(tc), depth=float(coef[2]), delta_chi2=dchi2)
    return best


def measure_transit_time(
    time: FloatArray,
    flux: FloatArray,
    flux_err: FloatArray,
    tc_guess: float,
    duration_guess: float,
    depth_guess: float,
) -> TransitFit:
    """Fit one transit window and return its mid-time with a 1-sigma error.

    The error comes from the Jacobian at the optimum, scaled by the reduced
    chi-squared so that underestimated flux errors don't produce overconfident
    transit times.
    """
    if not (len(time) == len(flux) == len(flux_err)):
        raise ValueError("time, flux and flux_err must have equal length")

    def model(p: FloatArray) -> FloatArray:
        tc, depth, duration, ingress, b0, b1 = p
        out: FloatArray = (b0 + b1 * (time - tc_guess)) * trapezoid(
            time, tc, depth, duration, ingress
        )
        return out

    def resid(p: FloatArray) -> FloatArray:
        r: FloatArray = (flux - model(p)) / flux_err
        return r

    b0 = float(np.median(flux))
    p0 = np.array([tc_guess, depth_guess, duration_guess, duration_guess / 8, b0, 0.0])
    lower = [tc_guess - duration_guess / 2, 0.0, duration_guess / 3, 1e-4, 0.5, -np.inf]
    upper = [
        tc_guess + duration_guess / 2,
        1.0,
        duration_guess * 2,
        duration_guess / 2,
        1.5,
        np.inf,
    ]
    sol = least_squares(resid, p0, bounds=(lower, upper), x_scale="jac")

    dof = max(len(time) - len(p0), 1)
    chi2 = float(np.sum(sol.fun**2))
    red_chi2 = max(chi2 / dof, 1.0)
    cov = np.linalg.pinv(sol.jac.T @ sol.jac) * red_chi2

    tc, depth, duration, ingress, b0, b1 = sol.x
    null = np.polyfit(time - tc_guess, flux, 1, w=1.0 / flux_err)
    chi2_null = float(np.sum(((flux - np.polyval(null, time - tc_guess)) / flux_err) ** 2))
    return TransitFit(
        tc=float(tc),
        tc_err=float(np.sqrt(cov[0, 0])),
        depth=float(depth),
        duration=float(duration),
        ingress=float(ingress),
        baseline=(float(b0), float(b1)),
        delta_chi2=chi2_null - chi2,
        n_points=len(time),
    )
