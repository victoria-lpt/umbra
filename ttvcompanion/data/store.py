"""Save and load measured transit times as ECSV (human-readable, keeps units).

Optional columns `tdv` and `sigma_tdv` hold transit duration variations
(dimensionless; NaN where a transit has no duration). They are written only
when present, and files without them still load.
"""

from __future__ import annotations

from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.table import Table

from ttvcompanion.domain import FloatArray, Mission, TransitTimes


def save_transit_times(tt: TransitTimes, path: Path, meta: dict[str, str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns: dict[str, object] = {
        "epoch": tt.epochs,
        "time_bjd_tdb": tt.times_bjd * u.day,
        "sigma": (tt.sigma_days * u.day).to(u.min),
        "mission": [m.value for m in tt.missions] if tt.missions else [""] * len(tt),
    }
    if tt.tdv is not None and tt.sigma_tdv is not None:
        columns["tdv"] = tt.tdv
        columns["sigma_tdv"] = tt.sigma_tdv
    table = Table(columns, meta=meta or {})
    table.write(path, format="ascii.ecsv", overwrite=True)


def load_transit_times(path: Path) -> TransitTimes:
    t = Table.read(path, format="ascii.ecsv")
    missions = tuple(Mission(m) for m in t["mission"]) if all(t["mission"]) else ()
    durations = "tdv" in t.colnames
    return TransitTimes(
        epochs=np.asarray(t["epoch"], dtype=np.int64),
        times_bjd=np.asarray(t["time_bjd_tdb"], dtype=np.float64),
        sigma_days=np.asarray(t["sigma"].to(u.day).value, dtype=np.float64),
        missions=missions,
        tdv=_column(t, "tdv") if durations else None,
        sigma_tdv=_column(t, "sigma_tdv") if durations else None,
    )


def _column(t: Table, name: str) -> FloatArray:
    col = t[name]
    if hasattr(col, "filled"):  # masked on read when the file has blanks
        col = col.filled(np.nan)
    return np.asarray(col, dtype=np.float64)


def merge(*parts: TransitTimes) -> TransitTimes:
    """Combine measurements (e.g. Kepler + TESS) into one time-ordered series.

    If any part has durations, parts without them get NaN (not measured).
    """
    epochs = np.concatenate([p.epochs for p in parts])
    order = np.argsort(epochs)
    missions = sum((p.missions for p in parts), ())
    tdv = sigma_tdv = None
    if any(p.has_durations for p in parts):
        tdv = np.concatenate([_or_nan(p.tdv, len(p)) for p in parts])[order]
        sigma_tdv = np.concatenate([_or_nan(p.sigma_tdv, len(p)) for p in parts])[order]
    return TransitTimes(
        epochs=epochs[order],
        times_bjd=np.concatenate([p.times_bjd for p in parts])[order],
        sigma_days=np.concatenate([p.sigma_days for p in parts])[order],
        missions=tuple(missions[i] for i in order) if missions else (),
        tdv=tdv,
        sigma_tdv=sigma_tdv,
    )


def _or_nan(values: FloatArray | None, n: int) -> FloatArray:
    return np.full(n, np.nan) if values is None else np.asarray(values, dtype=np.float64)
