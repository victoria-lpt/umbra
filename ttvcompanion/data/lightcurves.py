"""Measure transit times from Kepler/TESS light curves on MAST.

Memory-light by design: light-curve files are downloaded once into a cache
and processed one at a time; only small per-transit windows are kept.

Per predicted transit (from a mean linear ephemeris):
  1. cut a window of +/- (search + duration) around the prediction,
  2. matched-filter search for the true centre (TTVs can be many hours),
  3. require both ingress and egress to be covered and delta-chi2 >= threshold,
  4. fit the trapezoid + linear baseline for the final time and error.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from astropy.coordinates import SkyCoord

from ttvcompanion.domain import FloatArray, LinearEphemeris, Mission, TransitTimes
from ttvcompanion.timing.measure import TransitFit, measure_transit_time, search_transit_time

log = logging.getLogger(__name__)

DEFAULT_SOURCES: dict[Mission, tuple[str, int]] = {
    Mission.KEPLER: ("Kepler", 1800),  # long cadence
    Mission.TESS: ("SPOC", 120),  # 2-minute cadence
}


@dataclass(frozen=True, slots=True)
class MeasuredTransit:
    epoch: int
    mission: Mission
    label: str  # quarter / sector
    fit: TransitFit
    time: FloatArray  # window data, kept for plots
    flux: FloatArray
    flux_err: FloatArray


@dataclass
class MeasurementReport:
    transits: list[MeasuredTransit] = field(default_factory=list)
    n_predicted: int = 0
    n_no_coverage: int = 0
    n_weak: int = 0

    def to_transit_times(self) -> TransitTimes:
        ts = sorted(self.transits, key=lambda m: m.epoch)
        return TransitTimes(
            epochs=np.array([m.epoch for m in ts], dtype=np.int64),
            times_bjd=np.array([m.fit.tc for m in ts]),
            sigma_days=np.array([m.fit.tc_err for m in ts]),
            missions=tuple(m.mission for m in ts),
        )


def measure_windows(
    time_bjd: FloatArray,
    flux: FloatArray,
    flux_err: FloatArray,
    ephemeris: LinearEphemeris,
    duration: float,
    depth: float,
    mission: Mission,
    label: str,
    search_days: float,
    min_delta_chi2: float,
    report: MeasurementReport,
) -> None:
    """Measure every predicted transit inside one light-curve segment."""
    p, t0 = ephemeris.period_days, ephemeris.t0_bjd
    n_first = int(np.ceil((float(np.min(time_bjd)) - t0 - search_days) / p))
    n_last = int(np.floor((float(np.max(time_bjd)) - t0 + search_days) / p))
    half = search_days + duration
    for n in range(n_first, n_last + 1):
        pred = t0 + n * p
        sel = np.abs(time_bjd - pred) < half
        if sel.sum() < 10:
            continue
        report.n_predicted += 1
        t, f, e = time_bjd[sel], flux[sel], flux_err[sel]
        found = search_transit_time(t, f, e, duration, pred - search_days, pred + search_days)
        if found.delta_chi2 < min_delta_chi2:
            report.n_weak += 1
            continue
        tc = found.tc
        ingress_side = np.any((t > tc - duration) & (t < tc - duration / 2))
        egress_side = np.any((t > tc + duration / 2) & (t < tc + duration))
        if not (ingress_side and egress_side):
            report.n_no_coverage += 1
            continue
        local = np.abs(t - tc) < 2 * duration
        fit = measure_transit_time(t[local], f[local], e[local], tc, duration, found.depth)
        if fit.delta_chi2 < min_delta_chi2 or not np.isfinite(fit.tc_err):
            report.n_weak += 1
            continue
        report.transits.append(
            MeasuredTransit(n, mission, label, fit, t[local], f[local], e[local])
        )


def measure_mission(
    coord: SkyCoord,
    mission: Mission,
    ephemeris: LinearEphemeris,
    duration: float,
    depth: float,
    cache_dir: Path,
    search_days: float = 1.0,
    min_delta_chi2: float = 25.0,
    author: str | None = None,
    exptime: int | None = None,
) -> MeasurementReport:
    """Download (cached) and measure all transits of one planet in one mission."""
    import lightkurve as lk  # deferred: optional dependency

    default_author, default_exptime = DEFAULT_SOURCES[mission]
    search = lk.search_lightcurve(
        coord,
        radius=5,
        mission=mission.value.capitalize() if mission is Mission.KEPLER else "TESS",
        author=author or default_author,
        exptime=exptime or default_exptime,
    )
    if len(search) == 0:
        raise LookupError(f"no {mission.value} light curves at {coord.to_string()}")
    report = MeasurementReport()
    for i in range(len(search)):
        label = str(search.table["mission"][i]).split()[-1]
        lc = search[i].download(download_dir=str(cache_dir), quality_bitmask="default")
        lc = lc.remove_nans().normalize()
        measure_windows(
            np.asarray(lc.time.tdb.jd, dtype=np.float64),  # BKJD/BTJD -> BJD_TDB via astropy
            np.asarray(lc.flux.value, dtype=np.float64),
            np.asarray(lc.flux_err.value, dtype=np.float64),
            ephemeris,
            duration,
            depth,
            mission,
            label,
            search_days,
            min_delta_chi2,
            report,
        )
        del lc  # one file in memory at a time
        log.info("%s %s: %d transits so far", mission.value, label, len(report.transits))
    return report
