"""Measure transit times from Kepler/TESS light curves downloaded from MAST.

Flow per target: download -> normalize/flatten -> for each predicted epoch,
cut a window around the predicted time -> fit mid-time (timing.measure).
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from umbra.domain import LinearEphemeris, Mission, TransitTimes
from umbra.timing.measure import measure_transit_time
from umbra.timing.timesys import MISSION_OFFSETS, mission_to_bjd

log = logging.getLogger(__name__)

_AUTHORS = {Mission.KEPLER: "Kepler", Mission.TESS: "SPOC"}


def measure_target(
    target: str,
    mission: Mission,
    ephemeris: LinearEphemeris,
    duration_days: float,
    depth: float,
    cache_dir: Path,
    window_durations: float = 3.0,
    min_points: int = 10,
) -> TransitTimes:
    """Measure every observable transit of one planet in one mission's data."""
    import lightkurve as lk  # deferred: optional dependency

    search = lk.search_lightcurve(
        target, mission=mission.value.capitalize(), author=_AUTHORS[mission]
    )
    if len(search) == 0:
        raise LookupError(f"no {mission.value} light curves found for {target}")
    lc = search.download_all(download_dir=str(cache_dir)).stitch().remove_nans()
    lc = lc.flatten(
        window_length=901,
        mask=lc.create_transit_mask(
            period=ephemeris.period_days,
            transit_time=ephemeris.t0_bjd - MISSION_OFFSETS[mission],
            duration=duration_days,
        ),
    )

    t_bjd = mission_to_bjd(lc.time.value, mission).jd
    flux = np.asarray(lc.flux.value, dtype=np.float64)
    err = np.asarray(lc.flux_err.value, dtype=np.float64)

    n_first = int(np.ceil((t_bjd.min() - ephemeris.t0_bjd) / ephemeris.period_days))
    n_last = int(np.floor((t_bjd.max() - ephemeris.t0_bjd) / ephemeris.period_days))
    half = window_durations * duration_days / 2

    epochs, times, sigmas = [], [], []
    for n in range(n_first, n_last + 1):
        tc_pred = ephemeris.t0_bjd + n * ephemeris.period_days
        sel = np.abs(t_bjd - tc_pred) < half
        if sel.sum() < min_points:
            continue
        try:
            fit = measure_transit_time(
                t_bjd[sel], flux[sel], err[sel], tc_pred, duration_days, depth
            )
        except (ValueError, np.linalg.LinAlgError) as exc:
            log.warning("%s epoch %d: fit failed (%s)", target, n, exc)
            continue
        epochs.append(n)
        times.append(fit.tc)
        sigmas.append(fit.tc_err)

    return TransitTimes(
        epochs=np.asarray(epochs, dtype=np.int64),
        times_bjd=np.asarray(times),
        sigma_days=np.asarray(sigmas),
        missions=tuple(mission for _ in epochs),
    )
