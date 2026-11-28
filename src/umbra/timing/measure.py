"""Measure individual mid-transit times from a light curve.

Uses a trapezoid transit shape: simple, fast and adequate for timing, because
mid-transit time is set mostly by ingress/egress, not limb darkening. Swap in
a physical model (e.g. batman) behind the same function signature later.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from umbra.domain import FloatArray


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


@dataclass(frozen=True, slots=True)
class TransitFit:
    tc: float
    tc_err: float
    depth: float
    duration: float
    ingress: float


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

    def resid(p: FloatArray) -> FloatArray:
        tc, depth, duration, ingress = p
        model = trapezoid(time, tc, depth, duration, ingress)
        r: FloatArray = (flux - model) / flux_err
        return r

    p0 = np.array([tc_guess, depth_guess, duration_guess, duration_guess / 8])
    lower = [tc_guess - duration_guess, 0.0, duration_guess / 4, 1e-5]
    upper = [tc_guess + duration_guess, 1.0, duration_guess * 3, duration_guess]
    sol = least_squares(resid, p0, bounds=(lower, upper), x_scale="jac")

    dof = max(len(time) - len(p0), 1)
    red_chi2 = max(float(np.sum(sol.fun**2)) / dof, 1.0)
    jac = sol.jac
    cov = np.linalg.pinv(jac.T @ jac) * red_chi2
    tc, depth, duration, ingress = sol.x
    return TransitFit(
        tc=float(tc),
        tc_err=float(np.sqrt(cov[0, 0])),
        depth=float(depth),
        duration=float(duration),
        ingress=float(ingress),
    )
