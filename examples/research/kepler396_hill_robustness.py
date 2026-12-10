"""Robustness of the Kepler-396 MEGNO results in kepler396_hill_stability.py.

kepler396_hill_stability.py finds both ~158 d solutions chaotic (MEGNO >> 2)
and the 144 d (Yeh 3pA2) and ~196 d solutions regular. This script checks
that the verdict does not depend on the integrator or the run, and that it
holds for the mode, not just its best point:

1. "integrator": each nominal solution with IAS15 (adaptive, machine precision)
   and with WHFast at dt = P_b / 50, against WHFast at P_b / 20.
2. "long": the two ~158 d solutions and 3pA2 for --long-orbits orbits of b.
3. "mode_draws": --draws draws around each solution of the finder from its calibrated
   Laplace spread (kepler396_tess_predictions.json, PR #24), --draw-orbits each.

Run (4 cores, ~20 min):
    uv run python examples/research/kepler396_hill_robustness.py --workers 4
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))  # sibling research scripts
sys.path.insert(0, str(Path(__file__).parent.parent))  # kepler396_tess_predictions
import kepler396_hill_stability as hs
import kepler396_tess_predictions as k396

from ttvcompanion.domain import PlanetarySystem

DATA = Path("examples/data")


def _job(args: tuple[str, PlanetarySystem, float, str, float]) -> tuple[str, dict[str, Any]]:
    key, system, orbits, integrator, steps = args
    out = hs.integrate(system, orbits, integrator=integrator, steps_per_b=steps)
    out["hill_gaps_rh"] = [round(g, 2) for g in hs.hill_gaps(system)]
    return key, out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--ias15-orbits", type=float, default=2e4)
    ap.add_argument("--fine-orbits", type=float, default=1e5)
    ap.add_argument("--long-orbits", type=float, default=1e6)
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--draw-orbits", type=float, default=3e4)
    ap.add_argument("--results", type=Path, default=DATA / "kepler396_hill_robustness.json")
    args = ap.parse_args()
    clock = time.perf_counter()
    rng = np.random.default_rng(1396)
    k396._hill(True)

    preds = json.loads((DATA / "kepler396_tess_predictions.json").read_text())["solutions"]
    info = json.loads((DATA / "kepler396_tess_predictions.json").read_text())["yeh_3pA2"]
    likes = {
        "d144_yeh3pA2": k396.make_like(k396.YEH, info["t0_bjd"])[0],
        "d196": k396.make_like(k396.HOLCZER_TESS)[0],
        "d158_tess": k396.make_like(k396.HOLCZER_TESS)[0],
        "d158_yeh": k396.make_like(k396.YEH)[0],
    }
    nominal = {k: hs.system_from(likes[k], preds[k]["theta"]) for k in likes}

    jobs: list[tuple[str, PlanetarySystem, float, str, float]] = []
    for k, s in nominal.items():
        jobs.append((f"integrator/{k}/ias15", s, args.ias15_orbits, "ias15", 20))
        jobs.append((f"integrator/{k}/whfast20_short", s, args.ias15_orbits, "whfast", 20))
        jobs.append((f"integrator/{k}/whfast50", s, args.fine_orbits, "whfast", 50))
    for k in ("d158_tess", "d158_yeh", "d144_yeh3pA2"):
        jobs.append((f"long/{k}", nominal[k], args.long_orbits, "whfast", 20))
    for k in ("d196", "d158_tess", "d158_yeh"):
        like = likes[k]
        sd = preds[k]["calibrated_laplace_sd"]
        for i in range(args.draws):
            th = {n: v + sd[n] * rng.standard_normal() for n, v in preds[k]["theta"].items()}
            try:
                s = hs.system_from(like, th)
            except Exception:  # a draw the likelihood cannot phase-match is skipped
                continue
            jobs.append((f"mode_draws/{k}/{i:02d}", s, args.draw_orbits, "whfast", 20))

    jobs.sort(key=lambda j: -j[2] * (5 if j[3] == "ias15" else 1))  # longest first
    out: dict[str, Any] = {}
    with Pool(args.workers) as pool:
        for key, res in pool.imap_unordered(_job, jobs, chunksize=1):
            out[key] = res
            print(
                key,
                res["fate"],
                res["orbits_b"],
                res["megno"],
                res["lyapunov_time_orbits_b"],
                res["seconds"],
                flush=True,
            )

    summary: dict[str, Any] = {}
    for k in ("d196", "d158_tess", "d158_yeh"):
        meg = np.array([v["megno"] for kk, v in out.items() if kk.startswith(f"mode_draws/{k}/")])
        summary[k] = {
            "n": int(meg.size),
            "regular_megno_lt_2p5": int(np.sum(meg < 2.5)),
            "megno_median": round(float(np.nanmedian(meg)), 2),
            "unstable": int(np.sum(~np.isfinite(meg))),
        }
    results = {
        "target": "Kepler-396: robustness of the MEGNO verdicts in kepler396_hill_stability.json",
        "integrator": {
            k.split("/", 1)[1]: v for k, v in out.items() if k.startswith("integrator/")
        },
        "long": {k.split("/", 1)[1]: v for k, v in out.items() if k.startswith("long/")},
        "mode_draws_summary": summary,
        "mode_draws": {
            k.split("/", 1)[1]: v for k, v in out.items() if k.startswith("mode_draws/")
        },
        "seconds": round(time.perf_counter() - clock, 1),
    }
    args.results.write_text(json.dumps(results, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
