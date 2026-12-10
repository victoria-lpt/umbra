"""Weighted linear ephemeris fit and O-C (TTV) residuals."""

from __future__ import annotations

import numpy as np

from ttvcompanion.domain import LinearEphemeris, TimingResiduals, TransitTimes


def fit_linear_ephemeris(transits: TransitTimes) -> LinearEphemeris:
    """Weighted least-squares fit of T(n) = t0 + n * P."""
    if len(transits) < 2:
        raise ValueError("need at least two transits to fit an ephemeris")
    n = transits.epochs.astype(np.float64)
    w = 1.0 / transits.sigma_days**2
    design = np.column_stack([np.ones_like(n), n])
    normal = design.T @ (design * w[:, None])
    cov = np.linalg.inv(normal)
    t0, period = cov @ (design.T @ (w * transits.times_bjd))
    return LinearEphemeris(
        t0_bjd=float(t0),
        period_days=float(period),
        t0_err=float(np.sqrt(cov[0, 0])),
        period_err=float(np.sqrt(cov[1, 1])),
    )


def timing_residuals(transits: TransitTimes) -> TimingResiduals:
    """Subtract the best linear ephemeris to expose transit timing variations."""
    eph = fit_linear_ephemeris(transits)
    predicted = eph.t0_bjd + transits.epochs * eph.period_days
    return TimingResiduals(
        epochs=transits.epochs,
        times_bjd=transits.times_bjd,
        oc_days=transits.times_bjd - predicted,
        sigma_days=transits.sigma_days,
        ephemeris=eph,
        tdv=transits.tdv,
        sigma_tdv=transits.sigma_tdv,
    )
