"""Save and load measured transit times as ECSV (human-readable, keeps units)."""

from __future__ import annotations

from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.table import Table

from umbra.domain import Mission, TransitTimes


def save_transit_times(tt: TransitTimes, path: Path, meta: dict[str, str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = Table(
        {
            "epoch": tt.epochs,
            "time_bjd_tdb": tt.times_bjd * u.day,
            "sigma": (tt.sigma_days * u.day).to(u.min),
            "mission": [m.value for m in tt.missions] if tt.missions else [""] * len(tt),
        },
        meta=meta or {},
    )
    table.write(path, format="ascii.ecsv", overwrite=True)


def load_transit_times(path: Path) -> TransitTimes:
    t = Table.read(path, format="ascii.ecsv")
    missions = tuple(Mission(m) for m in t["mission"]) if all(t["mission"]) else ()
    return TransitTimes(
        epochs=np.asarray(t["epoch"], dtype=np.int64),
        times_bjd=np.asarray(t["time_bjd_tdb"], dtype=np.float64),
        sigma_days=np.asarray(t["sigma"].to(u.day).value, dtype=np.float64),
        missions=missions,
    )


def merge(*parts: TransitTimes) -> TransitTimes:
    """Combine measurements (e.g. Kepler + TESS) into one time-ordered series."""
    epochs = np.concatenate([p.epochs for p in parts])
    order = np.argsort(epochs)
    missions = sum((p.missions for p in parts), ())
    return TransitTimes(
        epochs=epochs[order],
        times_bjd=np.concatenate([p.times_bjd for p in parts])[order],
        sigma_days=np.concatenate([p.sigma_days for p in parts])[order],
        missions=tuple(missions[i] for i in order) if missions else (),
    )
