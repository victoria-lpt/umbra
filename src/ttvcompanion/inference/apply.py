"""Apply a trained posterior to real transit times (no torch imports here)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ttvcompanion.config import ExperimentConfig
from ttvcompanion.domain import FloatArray, TransitTimes
from ttvcompanion.simulation.features import F32Array, encode_context, encode_rows
from ttvcompanion.simulation.observe import ObservationModel
from ttvcompanion.timing.ephemeris import timing_residuals


def encode_observation(
    transits: TransitTimes, cfg: ExperimentConfig, stellar_mass_msun: float
) -> tuple[F32Array, F32Array, float]:
    """Encode real data exactly like simulated data.

    Returns (rows, context, mean_period_days). Uses the same time reference
    and span as the simulations in `cfg`, so real and simulated inputs match.
    """
    observer = ObservationModel(cfg.observation)
    resid = timing_residuals(transits)
    period = resid.ephemeris.period_days
    lo, hi = cfg.prior.transiting_period_days
    if not lo <= period <= hi:
        raise ValueError(f"period {period:.3f} d outside the trained range [{lo}, {hi}]")
    if len(transits) > cfg.observation.max_transits:
        raise ValueError("more transits than the model's max_transits")
    rows = encode_rows(resid, t_ref=observer.t_start, span_days=observer.span_days)
    context = encode_context(np.array([period, stellar_mass_msun]))
    return rows, context, period


@dataclass(frozen=True, slots=True)
class ParamSummary:
    name: str
    median: float
    lo68: float
    hi68: float


def summarize(samples: FloatArray, names: tuple[str, ...]) -> list[ParamSummary]:
    q = np.percentile(samples, [16, 50, 84], axis=0)
    return [
        ParamSummary(n, float(q[1, j]), float(q[0, j]), float(q[2, j])) for j, n in enumerate(names)
    ]
