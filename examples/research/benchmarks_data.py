"""Transit times for the benchmark systems Kepler-396 and Kepler-51.

Both stars have a second planet whose mass and orbit are published, so they
test the finder on systems where the answer is known. As for Kepler-88, the finder sees
only the transit times of the inner planet (b) and must infer the companion.

  - Kepler-396 (KOI-2672): b at 43.0 d; c at 88.5 d (period ratio 2.06).
    A clean two-planet system.
  - Kepler-51 (KOI-620): b at 45.2 d; c at 85.3 d (ratio 1.89), d at 130.2 d,
    and e at 264 d found from timing variations. A deliberately hard case:
    the finder's two-planet model is too simple for it.

Times are Holczer et al. (2016). Note the catalogue numbering: KOI-2672.02 is
Kepler-396 b, and KOI-620.01 is Kepler-51 b. Writes one ECSV per planet plus a
pooled file of their error bars for the simulator's noise model.

Run (needs the [data] extra and network access):
    uv run python examples/research/benchmarks_data.py
"""

from __future__ import annotations

import json
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.table import Table

from ttvcompanion.data.archive import fetch_planet, fetch_system
from ttvcompanion.data.catalogs import holczer_transit_times
from ttvcompanion.data.store import save_transit_times

CACHE = Path("data/raw/cache")
OUT = Path("examples/data")
TARGETS = {
    # file stem: (archive planet name, Holczer KOI)
    "kepler396b": ("Kepler-396 b", "2672.02"),
    "kepler51b": ("Kepler-51 b", "620.01"),
}
# Transiting companions, for the joint two-planet fit (`ttvcompanion infer --companion-times`).
# Not pooled into the noise model: the benchmark model was trained without them.
COMPANIONS = {"kepler396c": ("Kepler-396 c", "2672.01")}


def main() -> None:
    parts = []
    published: dict[str, object] = {}
    for stem, (name, koi) in TARGETS.items():
        info = fetch_planet(name, CACHE)
        times = holczer_transit_times(koi, CACHE)
        save_transit_times(
            times,
            OUT / f"{stem}.ecsv",
            meta={
                "planet": info.name,
                "koi": koi,
                "source": "Holczer et al. 2016",
                "stellar_mass_msun": str(info.stellar_mass_msun),
            },
        )
        parts.append(times)
        published[stem] = {
            "planet": info.name,
            "n_transits": len(times),
            "median_sigma_min": round(float(np.median(times.sigma_days) * 1440), 2),
            "stellar_mass_msun": info.stellar_mass_msun,
            "system": fetch_system(info.host, CACHE),
        }
        print(f"{name}: {len(times)} transits -> {OUT / stem}.ecsv")
    # Pooled error bars for the noise model (load_measured_sigmas reads sigma + mission).
    sigma = np.concatenate([p.sigma_days for p in parts]) * u.day
    Table(
        {"sigma": sigma.to(u.min), "mission": ["kepler"] * len(sigma)},
        meta={"use": "pooled timing errors of Kepler-396 b and Kepler-51 b"},
    ).write(OUT / "benchmark_sigmas.ecsv", format="ascii.ecsv", overwrite=True)
    (OUT / "benchmarks_published.json").write_text(json.dumps(published, indent=2) + "\n")
    for stem, (name, koi) in COMPANIONS.items():
        info = fetch_planet(name, CACHE)
        times = holczer_transit_times(koi, CACHE)
        meta = {"planet": info.name, "koi": koi, "source": "Holczer et al. 2016"}
        meta["stellar_mass_msun"] = str(info.stellar_mass_msun)
        save_transit_times(times, OUT / f"{stem}.ecsv", meta=meta)
        print(f"{name}: {len(times)} transits -> {OUT / stem}.ecsv")


if __name__ == "__main__":
    main()
