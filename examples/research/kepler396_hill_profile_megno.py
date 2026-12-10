"""MEGNO of the best relaxed-Hill profile points per d-period window (Kepler-396).

The relaxed-Hill d-period profiles (research log section 23) may now reach
systems the default pre-filter used to reject. This integrates the best point
of each window with the same WHFast + MEGNO setup as
kepler396_hill_stability.py, so the chi2 comparison comes with a stability
verdict.

Run (4 cores, a few minutes):
    uv run python examples/research/kepler396_hill_profile_megno.py
"""

from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))  # sibling research scripts
sys.path.insert(0, str(Path(__file__).parent.parent))  # kepler396_tess_predictions
import kepler396_hill_stability as hs
import kepler396_tess_predictions as k396

DATA = Path("examples/data")
WINDOWS = {"144 d (140-148)": (140.0, 148.0), "~158 d (155-160)": (155.0, 160.0)}
WINDOWS_TESS = {**WINDOWS, "~196 d (190-200)": (190.0, 200.0)}
PROFILES = {
    "yeh_hill0": ("kepler396_period_d_profile_yeh_hill0.json", k396.YEH, WINDOWS),
    "yeh_hill0_noseed": ("kepler396_period_d_profile_yeh_hill0_noseed.json", k396.YEH, WINDOWS),
    "tess_hill0": ("kepler396_period_d_profile_tess_hill0.json", k396.HOLCZER_TESS, WINDOWS_TESS),
}


def _job(args: tuple[str, Any, float]) -> tuple[str, dict[str, Any]]:
    key, system, orbits = args
    out = hs.integrate(system, orbits)
    out["hill_gaps_rh"] = [round(g, 2) for g in hs.hill_gaps(system)]
    return key, out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--orbits", type=float, default=1e5)
    ap.add_argument("--results", type=Path, default=DATA / "kepler396_hill_profile_megno.json")
    args = ap.parse_args()
    k396._hill(True)

    jobs, rows = [], {}
    for name, (fname, data, windows) in PROFILES.items():
        path = DATA / fname
        if not path.exists():
            print(f"skip {name}: {path} missing")
            continue
        prof = json.loads(path.read_text())["profile"]
        like, _ = k396.make_like(data)
        for wname, (lo, hi) in windows.items():
            ok = [r for r in prof if r["chi2"] is not None and lo <= r["period_d_days"] <= hi]
            if not ok:
                continue
            best = min(ok, key=lambda r: r["chi2"])
            key = f"{name}/{wname}"
            rows[key] = {
                "period_d_days": best["period_d_days"],
                "chi2": best["chi2"],
                "masses_earth": [best["mass_b_earth"], best["mass_c_earth"], best["mass_d_earth"]],
                "ecc": [best["ecc_b"], best["ecc_c"], best["ecc_d"]],
            }
            system = hs.system_from(like, best["theta"])
            jobs.append((key, system, args.orbits))
    with Pool(args.workers) as pool:
        for key, res in pool.imap_unordered(_job, jobs):
            rows[key].update(res)
            r = rows[key]
            print(
                f"{key}: P_d {r['period_d_days']} chi2 {r['chi2']} gaps {r['hill_gaps_rh']} "
                f"MEGNO {r['megno']} fate {r['fate']}",
                flush=True,
            )
    args.results.write_text(json.dumps({"orbits_b": args.orbits, "best": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
