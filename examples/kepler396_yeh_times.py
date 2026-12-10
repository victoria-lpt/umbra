"""Kepler-396 b and c transit times exactly as used by Yeh et al. (2026).

Yeh et al. (arXiv 2611.17667) list every mid-transit time they fit in Tables B.1
(b) and B.2 (c): Kepler times from Thompson et al. (2018, DR25) and the same nine
TESS times as examples/data/kepler396b_kepler_tess.ecsv. This writes them as
kepler396{b,c}_yeh2026.ecsv, with their stellar mass (0.946 M_sun, Table 1), so
the finder's fits can be rerun on their data. Asymmetric TESS errors use the larger
side, as in kepler396_tess_times.py. Epochs are theirs; they match the Holczer
numbering of the other files.

Differences from kepler396{b,c}_kepler_tess.ecsv: different Kepler times and
errors; b has epochs 3 and 19 (we drop 19 as an overlap with c), c has 7 and 12;
c's sector 74 time is Table B.2's 2460326.5849 (Table 2: ...5860).

Run:
    uv run python examples/kepler396_yeh_times.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ttvcompanion.data.store import save_transit_times
from ttvcompanion.domain import Mission, TransitTimes

SOURCE = "Yeh et al. 2026 (arXiv 2611.17667), Tables B.1/B.2 (Kepler: Thompson et al. 2018)"
STELLAR_MASS = "0.946"  # Yeh et al. Table 1
# planet: [(epoch, BJD_TDB, sigma_days, mission)]
K, T = Mission.KEPLER, Mission.TESS
TIMES: dict[str, list[tuple[int, float, float, Mission]]] = {
    "b": [
        (0, 2454995.5046550, 0.0027128, K),
        (1, 2455038.5056457, 0.0043931, K),
        (2, 2455081.4929876, 0.0018318, K),
        (3, 2455124.4832444, 0.0038654, K),
        (4, 2455167.4786777, 0.0012499, K),
        (5, 2455210.4751203, 0.0038194, K),
        (6, 2455253.4561320, 0.0040595, K),
        (7, 2455296.4588458, 0.0034318, K),
        (8, 2455339.4395981, 0.0026923, K),
        (9, 2455382.4349892, 0.0022908, K),
        (10, 2455425.4203794, 0.0022872, K),
        (11, 2455468.4009739, 0.0025360, K),
        (12, 2455511.3960510, 0.0036016, K),
        (14, 2455597.3769857, 0.0023602, K),
        (16, 2455683.3609161, 0.0042476, K),
        (17, 2455726.3546024, 0.0018195, K),
        (18, 2455769.3450915, 0.0016349, K),
        (19, 2455812.3485682, 0.0066320, K),
        (20, 2455855.3360638, 0.0042448, K),
        (21, 2455898.3312578, 0.0029204, K),
        (22, 2455941.3232484, 0.0038981, K),
        (23, 2455984.3157597, 0.0017386, K),
        (24, 2456027.3114447, 0.0026943, K),
        (25, 2456070.3162920, 0.0022518, K),
        (26, 2456113.3051406, 0.0019665, K),
        (27, 2456156.2980625, 0.0051616, K),
        (28, 2456199.3034817, 0.0032386, K),
        (29, 2456242.2963682, 0.0040752, K),
        (30, 2456285.2984696, 0.0034537, K),
        (31, 2456328.2923114, 0.0021861, K),
        (32, 2456371.2930071, 0.0022548, K),
        (33, 2456414.2972786, 0.0050519, K),
        (86, 2458692.9172, 0.0069, T),
        (87, 2458735.8870, 0.047, T),
        (103, 2459423.8437, 0.0077, T),
        (124, 2460326.6200, 0.0582, T),
        (125, 2460369.6727, 0.0288, T),
    ],
    "c": [
        (1, 2455104.1775816, 0.0011803, K),
        (2, 2455192.6831741, 0.0029773, K),
        (3, 2455281.1953293, 0.0039428, K),
        (4, 2455369.7129499, 0.0035767, K),
        (5, 2455458.2365655, 0.0026320, K),
        (6, 2455546.7562663, 0.0018285, K),
        (7, 2455635.2698463, 0.0030252, K),
        (8, 2455723.8038602, 0.0016501, K),
        (9, 2455812.3319296, 0.0038559, K),
        (10, 2455900.8309857, 0.0013251, K),
        (11, 2455989.3354928, 0.0038198, K),
        (12, 2456077.8139020, 0.0046143, K),
        (13, 2456166.3118562, 0.0013619, K),
        (14, 2456254.8051466, 0.0012024, K),
        (15, 2456343.2963388, 0.0040067, K),
        (42, 2458733.3103, 0.0064, T),
        (50, 2459441.2730, 0.0079, T),
        (54, 2459795.3749, 0.0221, T),
        (60, 2460326.5849, 0.0286, T),
    ],
}


def main() -> None:
    data = Path("examples/data")
    for planet, rows in TIMES.items():
        tt = TransitTimes(
            epochs=np.array([r[0] for r in rows], dtype=np.int64),
            times_bjd=np.array([r[1] for r in rows]),
            sigma_days=np.array([r[2] for r in rows]),
            missions=tuple(r[3] for r in rows),
        )
        out = data / f"kepler396{planet}_yeh2026.ecsv"
        meta = {
            "planet": f"Kepler-396 {planet}",
            "koi": "2672.02" if planet == "b" else "2672.01",
            "source": SOURCE,
            "stellar_mass_msun": STELLAR_MASS,
        }
        save_transit_times(tt, out, meta=meta)
        print(f"Kepler-396 {planet}: {len(tt)} times -> {out}")


if __name__ == "__main__":
    main()
