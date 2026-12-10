"""Targets for the catalog run: Holczer et al. (2016) KOIs with significant TTVs.

Holczer Table 5 lists the 260 KOIs whose transit times vary significantly.
Their transiting periods span 0.9-284 d, too wide for one amortized model, so
the run works in period bands; this script prepares one band (default
10-30 d, 84 KOIs). For each KOI it writes:

  - examples/data/catalog/<koi>.ecsv: Holczer transit times, with the stellar
    mass from the NASA Exoplanet Archive KOI table (koi_smass) in the metadata;
  - examples/data/catalog/targets.ecsv: one row per KOI (period, number of
    transits, TTV amplitude and super-period from Holczer, multiplicity);
  - examples/data/catalog/sigmas.ecsv: every KOI's per-transit errors, pooled,
    for the simulator's noise model.

Run (needs network access):
    uv run python examples/catalog_data.py --band 10 30
"""

from __future__ import annotations

import argparse
import csv
import io
import urllib.parse
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.table import Table

from ttvcompanion.data.archive import TAP_URL
from ttvcompanion.data.catalogs import fetch_vizier, holczer_transit_times
from ttvcompanion.data.http import cached_get
from ttvcompanion.data.store import save_transit_times

CACHE = Path("data/raw/cache")
OUT = Path("examples/data/catalog")
HOLCZER_TTV_LIST = "J/ApJS/225/9/table5"
MIN_TRANSITS = 20  # fewer cannot constrain a 9-parameter two-planet model


def koi_label(koi: float) -> str:
    return f"{koi:.2f}"


def stellar_masses(kois: list[str]) -> dict[str, float]:
    """koi_smass from the archive's cumulative KOI table, keyed by '142.01'."""
    names = ",".join(f"'K{int(float(k)):05d}.{k.split('.')[1]}'" for k in kois)
    query = f"select kepoi_name,koi_smass from cumulative where kepoi_name in ({names})"
    url = f"{TAP_URL}?{urllib.parse.urlencode({'query': query, 'format': 'csv'})}"
    rows = csv.DictReader(io.StringIO(cached_get(url, CACHE, accept="kepoi_name")))
    out = {}
    for r in rows:
        if r["koi_smass"]:
            k = r["kepoi_name"][1:]  # 'K00142.01' -> '00142.01'
            out[f"{int(k.split('.')[0])}.{k.split('.')[1]}"] = float(r["koi_smass"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--band", nargs=2, type=float, default=(10.0, 30.0), metavar=("LO", "HI"))
    ap.add_argument(
        "--refresh-sigmas", action="store_true", help="rewrite the noise pool (sigmas.ecsv)"
    )
    args = ap.parse_args()
    lo, hi = args.band

    table = fetch_vizier(HOLCZER_TTV_LIST, {}, CACHE)
    per = np.asarray(table["Per"], dtype=float)
    sel = table[(per >= lo) & (per <= hi)]
    kois = [koi_label(float(k)) for k in sel["KOI"]]
    masses = stellar_masses(kois)

    rows, sigmas = [], []
    for row, koi in zip(sel, kois, strict=True):
        if koi not in masses:
            print(f"KOI {koi}: no stellar mass in the archive, skipped")
            continue
        times = holczer_transit_times(koi, CACHE)
        if len(times) < MIN_TRANSITS:
            print(f"KOI {koi}: only {len(times)} transits, skipped")
            continue
        save_transit_times(
            times,
            OUT / f"koi{koi}.ecsv",
            meta={
                "planet": f"KOI-{koi}",
                "koi": koi,
                "source": "Holczer et al. 2016",
                "stellar_mass_msun": str(masses[koi]),
            },
        )
        sigmas.append(times.sigma_days)
        rows.append(
            {
                "koi": koi,
                "kepler_name": str(row["Kepler"]).strip(),
                "period_days": float(row["Per"]),
                "n_transits": len(times),
                "median_sigma_min": float(np.median(times.sigma_days) * 1440),
                "ttv_amplitude_min": float(row["Amp"]),
                "ttv_period_days": float(row["Per2"]),
                "ttv_model": str(row["Model"]).strip(),
                "multiplicity": int(row["Mult"]),
                "stellar_mass_msun": masses[koi],
            }
        )
    Table(rows=rows).write(OUT / "targets.ecsv", format="ascii.ecsv", overwrite=True)
    if (OUT / "sigmas.ecsv").exists() and not args.refresh_sigmas:
        print("kept the existing sigmas.ecsv (the band's model was trained on it)")
        print(f"{len(rows)} of {len(sel)} KOIs in [{lo}, {hi}] d written to {OUT}")
        return
    sigma = np.concatenate(sigmas) * u.day
    Table(
        {"sigma": sigma.to(u.min), "mission": ["kepler"] * len(sigma)},
        meta={"use": f"pooled timing errors of Holczer TTV KOIs with P in [{lo}, {hi}] d"},
    ).write(OUT / "sigmas.ecsv", format="ascii.ecsv", overwrite=True)
    print(f"{len(rows)} of {len(sel)} KOIs in [{lo}, {hi}] d written to {OUT}")


if __name__ == "__main__":
    main()
