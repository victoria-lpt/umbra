"""Posterior-guided stacked transit search for low-SNR data (e.g. TESS).

Single faint transits cannot be detected blind. But if a posterior predicts
*when* each transit happens (centre mu_k, with an uncertainty), we can
(1) stack all transits in a season at their predicted centres and
(2) search only for a small common offset delta within the predicted
spread. Fewer trials -> fewer false alarms -> fainter signals are usable.

Significance is empirical: the same search is run at many off-transit
positions (mu_k + shift, with shifts that cannot contain a transit), giving
the null distribution of the best delta-chi2.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ttvcompanion.domain import FloatArray
from ttvcompanion.timing.measure import trapezoid


@dataclass(frozen=True, slots=True)
class Segment:
    """Light-curve data around one predicted transit (flux already detrended)."""

    time: FloatArray
    flux: FloatArray
    flux_err: FloatArray
    mu: float  # predicted mid-transit time


@dataclass(frozen=True, slots=True)
class StackedResult:
    offsets: FloatArray
    delta_chi2: FloatArray  # vs no-transit model, summed over segments
    best_offset: float
    best_delta_chi2: float
    offset_err: float  # half-width of the delta-chi2 >= max-1 interval
    null_best: FloatArray  # best delta-chi2 at off-transit positions
    false_alarm_prob: float  # fraction of null searches beating the real one


def _dchi2_curve(
    segments: Sequence[Segment], shift: float, offsets: FloatArray, depth: float, duration: float
) -> FloatArray:
    total = np.zeros(len(offsets))
    for s in segments:
        w = 1.0 / s.flux_err**2
        chi0 = float(np.sum(w * (s.flux - 1.0) ** 2))
        for j, d in enumerate(offsets):
            model = trapezoid(s.time, s.mu + shift + d, depth, duration, duration / 8)
            total[j] += chi0 - float(np.sum(w * (s.flux - model) ** 2))
    return total


def stacked_offset_search(
    segments: Sequence[Segment],
    depth: float,
    duration: float,
    half_width: float,
    null_shifts: FloatArray,
    step: float | None = None,
) -> StackedResult:
    """Search a common offset in [-half_width, +half_width] around predictions."""
    step = step or duration / 30
    offsets = np.arange(-half_width, half_width + step / 2, step)
    curve = _dchi2_curve(segments, 0.0, offsets, depth, duration)
    k = int(np.argmax(curve))
    inside = offsets[curve >= curve[k] - 1.0]
    null = np.array(
        [float(np.max(_dchi2_curve(segments, s, offsets, depth, duration))) for s in null_shifts]
    )
    return StackedResult(
        offsets=offsets,
        delta_chi2=curve,
        best_offset=float(offsets[k]),
        best_delta_chi2=float(curve[k]),
        offset_err=float(max((inside.max() - inside.min()) / 2, step)),
        null_best=null,
        false_alarm_prob=float(np.mean(null >= curve[k])) if len(null) else float("nan"),
    )
