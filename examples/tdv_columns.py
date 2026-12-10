"""Add Holczer et al. (2016) transit duration variations to the example ECSVs.

Each file keeps its rows and metadata as they are (Kepler-88 b's times are
the finder's own light-curve fits; Kepler-396 b has epoch 19 dropped, see the
`dropped` key). Holczer TDVs are matched by epoch; a row gets NaN when
Holczer has no usable TDV for it (no duration fit, `f_TDV = *`, `Out != 0`,
`Over != 0`) or it is not a Kepler transit. Running it twice gives the same
files.

Run (reads the cached VizieR table, network only on a cache miss):
    uv run python examples/tdv_columns.py
"""

from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

import numpy as np
from astropy.table import Table

from ttvcompanion.data.catalogs import holczer_transit_times
from ttvcompanion.data.store import load_transit_times, save_transit_times
from ttvcompanion.domain import Mission, TransitTimes

DATA = Path("examples/data")
# file stem: Holczer KOI
FILES = {
    "kepler88b": "142.01",
    "kepler396b": "2672.02",
    "kepler396c": "2672.01",
    "kepler396b_kepler_tess": "2672.02",
    "kepler396c_kepler_tess": "2672.01",
}
TDV_SOURCE = "holczer2016"
MAX_TIME_MISMATCH_DAYS = 0.1  # same epoch numbering check (timing errors are minutes)


def with_holczer_tdv(tt: TransitTimes, holczer: TransitTimes) -> TransitTimes:
    """`tt` with TDV columns taken from `holczer` for matching Kepler epochs."""
    assert holczer.tdv is not None and holczer.sigma_tdv is not None
    tdv = np.full(len(tt), np.nan)
    sigma = np.full(len(tt), np.nan)
    kepler = (
        np.array([m is Mission.KEPLER for m in tt.missions])
        if tt.missions
        else np.ones(len(tt), dtype=bool)
    )
    _, i_tt, i_h = np.intersect1d(tt.epochs, holczer.epochs, return_indices=True)
    keep = kepler[i_tt]
    i_tt, i_h = i_tt[keep], i_h[keep]
    mismatch = np.abs(tt.times_bjd[i_tt] - holczer.times_bjd[i_h])
    if np.any(mismatch > MAX_TIME_MISMATCH_DAYS):
        raise ValueError(f"epoch numbering differs from Holczer (max {mismatch.max():.3f} d)")
    tdv[i_tt] = holczer.tdv[i_h]
    sigma[i_tt] = holczer.sigma_tdv[i_h]
    return dataclasses.replace(tt, tdv=tdv, sigma_tdv=sigma)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", type=Path, default=Path("data/raw/cache"))
    args = ap.parse_args()
    for stem, koi in FILES.items():
        path = DATA / f"{stem}.ecsv"
        meta = {str(k): str(v) for k, v in Table.read(path, format="ascii.ecsv").meta.items()}
        tt = with_holczer_tdv(
            load_transit_times(path), holczer_transit_times(koi, args.cache, durations=True)
        )
        meta["tdv_source"] = TDV_SOURCE
        meta["tdv_definition"] = (
            f"Holczer et al. 2016 TDV of KOI {koi}: fractional stretch of the KOI's transit "
            "template; NaN = no usable TDV (none fitted, f_TDV=*, Out!=0 or Over!=0)"
        )
        save_transit_times(tt, path, meta=meta)
        assert tt.tdv is not None
        print(f"{stem}: {int(np.isfinite(tt.tdv).sum())}/{len(tt)} transits with a TDV")


if __name__ == "__main__":
    main()
