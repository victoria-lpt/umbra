"""Kepler + TESS transit times for Kepler-396 b and c.

TESS times are from the literature (BJD_TDB):
  - Sectors 14, 15, 41: Jontof-Hutter, Dalba & Livingston (2022, AJ 164, 42),
    Table 4. Their errors are asymmetric; the larger side is used here
    (conservative, symmetric 1-sigma).
  - Sectors 54, 74, 76: Yeh et al. (2026, arXiv 2611.17667), Table 2.
    For c in sector 74, Table 2 (3326.5860) and Table B.2 (3326.5849) differ by
    0.0011 d, well inside the 0.0286 d error; Table 2 is used.
Epochs continue the Holczer numbering of the Kepler files (linear ephemeris of
the Kepler times). Writes kepler396{b,c}_kepler_tess.ecsv and prints each TESS
time's O-C against the Kepler-only linear ephemeris.

Run:
    uv run python examples/research/kepler396_tess_times.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.table import Table

from ttvcompanion.data.store import load_transit_times, merge, save_transit_times
from ttvcompanion.domain import Mission, TransitTimes
from ttvcompanion.timing.ephemeris import fit_linear_ephemeris

OFFSET = 2457000.0
JH22 = "Jontof-Hutter et al. 2022 (AJ 164, 42), Table 4"
YEH26 = "Yeh et al. 2026 (arXiv 2611.17667), Table 2"
# planet: [(sector, BTJD mid-time, +err, -err, source)]
TESS: dict[str, list[tuple[int, float, float, float, str]]] = {
    "b": [
        (14, 1692.9172, 0.0069, 0.0060, JH22),
        (15, 1735.887, 0.047, 0.036, JH22),
        (41, 2423.8437, 0.0077, 0.0070, JH22),
        (74, 3326.6200, 0.0582, 0.0582, YEH26),
        (76, 3369.6727, 0.0288, 0.0288, YEH26),
    ],
    "c": [
        (15, 1733.3103, 0.0064, 0.0039, JH22),
        (41, 2441.2730, 0.0079, 0.0061, JH22),
        (54, 2795.3749, 0.0221, 0.0221, YEH26),
        (74, 3326.5860, 0.0286, 0.0286, YEH26),
    ],
}


def with_tess(kepler_path: Path, rows: list[tuple[int, float, float, float, str]]) -> TransitTimes:
    kepler = load_transit_times(kepler_path)
    eph = fit_linear_ephemeris(kepler)

    def epoch_of(t: float) -> int:
        return int(np.rint((t - eph.t0_bjd) / eph.period_days))

    assert all(epoch_of(t) == e for t, e in zip(kepler.times_bjd, kepler.epochs, strict=True))
    times = np.array([OFFSET + r[1] for r in rows])
    sigma = np.array([max(r[2], r[3]) for r in rows])
    tess = TransitTimes(
        epochs=np.array([epoch_of(t) for t in times], dtype=np.int64),
        times_bjd=times,
        sigma_days=sigma,
        missions=(Mission.TESS,) * len(rows),
    )
    for (sector, *_), e, t, s in zip(rows, tess.epochs, times, sigma, strict=True):
        oc = (t - (eph.t0_bjd + e * eph.period_days)) * 1440
        print(
            f"  sector {sector:2d}  epoch {e:3d}  O-C vs Kepler ephemeris {oc:7.1f} min"
            f"  (± {s * 1440:.1f})"
        )
    return merge(kepler, tess)


def main() -> None:
    data = Path("examples/data")
    for planet in ("b", "c"):
        src = data / f"kepler396{planet}.ecsv"
        meta = dict(Table.read(src, format="ascii.ecsv").meta)
        print(f"Kepler-396 {planet}:")
        tt = with_tess(src, TESS[planet])
        meta["source"] = f"{meta.get('source', 'Holczer et al. 2016')} + TESS: {JH22}; {YEH26}"
        out = data / f"kepler396{planet}_kepler_tess.ecsv"
        save_transit_times(tt, out, meta={k: str(v) for k, v in meta.items()})
        print(f"  -> {out} ({len(tt)} transits)")


if __name__ == "__main__":
    main()
