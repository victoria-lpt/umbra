"""Is the finder's Hill pre-filter too strict for Kepler-396? Long-term N-body check.

The finder's `is_hill_stable` rejects any system in which a neighbouring pair's gap
(outer pericentre - inner apocentre) is at most 2 sqrt(3) mutual Hill radii
(Gladman 1993). Yeh et al.'s (2026) model 3pA2, with d at 144 d, has a c-d gap
of 2.8 R_H and so is rejected by every fit by the finder. Gladman's criterion is
sufficient for two-planet Hill stability, not necessary, so this script asks
directly whether such systems are long-term stable.

Each system is the exact initial state `TimingLikelihood` simulates (osculating
Jacobi elements at t_ref, coplanar), integrated with REBOUND WHFast
(dt = P_b / 20, symplectic corrector 11, safe mode, which MEGNO needs) together
with MEGNO. MEGNO -> 2 for quasi-periodic orbits and grows without bound for
chaotic ones. The run stops early on a close encounter (any pair closer than
one mutual Hill radius) or an escape (any planet beyond 5 AU).

Runs:
1. "nominal": Yeh 3pA2 as reproduced in PR #24 (Table 5, astrocentric ->
   Jacobi, epoch from the chi2 scan, c's and d's mean anomalies refit) and the
   finder's controls (~196 d MCMC best, ~158 d best on Holczer + TESS times and on
   Yeh's times), each for --orbits orbits of b.
2. "draws": --draws systems with Yeh's Table 5 elements drawn from their quoted
   1-sigma errors (independent Gaussians), each converted and phase-shifted the
   same way as the nominal solution.
3. "map": MEGNO on a (P_d, e_d) grid around 144 d, every other element at the
   3pA2 values, --map-orbits orbits of b each, with the finder's 2 sqrt(3) R_H
   boundary drawn on it.

Run (4 cores, ~80 min):
    uv run python examples/research/kepler396_hill_stability.py --workers 4
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import rebound

sys.path.insert(0, str(Path(__file__).parent))  # sibling research scripts
sys.path.insert(0, str(Path(__file__).parent.parent))  # kepler396_tess_predictions
import kepler396_tess_predictions as k396

from ttvcompanion.domain import PlanetarySystem
from ttvcompanion.simulation.nbody import EARTH_TO_SUN

DATA = Path("examples/data")
HILL_REQUIRED = 2 * np.sqrt(3)

# Yeh et al. 2026, Table 5, model 3pA2: 1-sigma errors on
# mass [M_earth], period [d], e cos w, e sin w, mean anomaly [deg].
YEH_3PA2_SIGMA = {
    "b": (0.34, 0.0001, 0.0046, 0.0027, 1.68),
    "c": (0.21, 0.0020, 0.0027, 0.0034, 0.89),
    "d": (0.41, 0.0188, 0.007, 0.009, 1.12),
}


def hill_gaps(system: PlanetarySystem) -> list[float]:
    """(outer pericentre - inner apocentre) / mutual Hill radius, per neighbouring pair.

    The same quantity the finder's `is_hill_stable` compares with 2 sqrt(3).
    """
    star = system.star.mass_msun
    ps = system.planets
    a = [((p.period_days / 365.25) ** 2 * star) ** (1 / 3) for p in ps]
    m = [p.mass_earth * EARTH_TO_SUN for p in ps]
    out = []
    for k in range(len(ps) - 1):
        gap = a[k + 1] * (1 - ps[k + 1].eccentricity) - a[k] * (1 + ps[k].eccentricity)
        rh = ((m[k] + m[k + 1]) / (3 * star)) ** (1 / 3) * (a[k] + a[k + 1]) / 2
        out.append(gap / rh)
    return out


def build(
    system: PlanetarySystem, orbits_b: float, integrator: str = "whfast", steps_per_b: float = 20
) -> tuple[rebound.Simulation, float, float]:
    sim = rebound.Simulation()
    sim.units = ("day", "AU", "Msun")
    sim.add(m=system.star.mass_msun)
    for p in system.planets:
        sim.add(
            m=p.mass_earth * EARTH_TO_SUN,
            P=p.period_days,
            e=p.eccentricity,
            omega=p.omega,
            M=p.mean_anomaly,
        )
    sim.move_to_com()
    pb = system.planets[0].period_days
    sim.integrator = integrator
    if integrator == "whfast":
        sim.integrator.corrector = 11
    sim.dt = pb / steps_per_b
    sim.exit_max_distance = 5.0
    sim.init_megno()
    return sim, pb, orbits_b * pb


def integrate(
    system: PlanetarySystem,
    orbits_b: float,
    n_samples: int = 400,
    integrator: str = "whfast",
    steps_per_b: float = 20,
) -> dict[str, Any]:
    """MEGNO, Lyapunov time, largest relative change in a and change in e, fate."""
    sim, pb, t_end = build(system, orbits_b, integrator, steps_per_b)
    star_m = system.star.mass_msun
    n = len(system.planets)
    a0 = np.array([o.a for o in sim.orbits()])
    e0 = np.array([o.e for o in sim.orbits()])
    m = np.array([sim.particles[i + 1].m for i in range(n)])
    da, de = np.zeros(n), np.zeros(n)
    fate = "survived"
    t_stop = t_end
    min_sep_rh = np.inf
    clock = time.perf_counter()
    for t in np.linspace(0, t_end, n_samples + 1)[1:]:
        try:
            sim.integrate(t, exact_finish_time=0)
        except rebound.Escape:
            fate, t_stop = "escape", sim.t
            break
        sim.synchronize()
        orb = sim.orbits()
        a = np.array([o.a for o in orb])
        e = np.array([o.e for o in orb])
        if np.any(~np.isfinite(a)) or np.any(a <= 0) or np.any(e >= 1):
            fate, t_stop = "unbound", sim.t
            break
        da = np.maximum(da, np.abs(a / a0 - 1))
        de = np.maximum(de, np.abs(e - e0))
        for k in range(n - 1):
            p1, p2 = sim.particles[k + 1], sim.particles[k + 2]
            d = np.sqrt((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2 + (p1.z - p2.z) ** 2)
            rh = ((m[k] + m[k + 1]) / (3 * star_m)) ** (1 / 3) * (a[k] + a[k + 1]) / 2
            min_sep_rh = min(min_sep_rh, d / rh)
        if min_sep_rh < 1.0:
            fate, t_stop = "close_encounter", sim.t
            break
    megno = float(sim.megno()) if fate == "survived" else float("nan")
    lyap = float(sim.lyapunov()) if fate == "survived" else float("nan")
    return {
        "fate": fate,
        "orbits_b": round(t_stop / pb, 1),
        "megno": round(megno, 3),
        "lyapunov_time_orbits_b": None
        if not np.isfinite(lyap) or lyap <= 0
        else float(f"{1 / lyap / pb:.3g}"),
        "max_rel_da": [float(f"{x:.3g}") for x in da],
        "max_de": [float(f"{x:.3g}") for x in de],
        "min_sampled_separation_rh": round(float(min_sep_rh), 2),
        "seconds": round(time.perf_counter() - clock, 1),
    }


# ----------------------------------------------------------- systems


def yeh_like() -> Any:
    info = json.loads((DATA / "kepler396_tess_predictions.json").read_text())["yeh_3pA2"]
    like, _ = k396.make_like(k396.YEH, info["t0_bjd"])
    return like, info


def system_from(like: Any, theta: dict[str, float]) -> PlanetarySystem:
    return like.matched_system(np.array([theta[n] for n in like.names]))


def yeh_draw_system(like: Any, info: dict[str, Any], table: dict[str, tuple]) -> PlanetarySystem:
    """A Table-5-like element set, converted and phase-shifted as in PR #24."""
    saved = k396.YEH_3PA2
    k396.YEH_3PA2 = table
    try:
        th = k396.yeh_3pa2_theta(like)
    finally:
        k396.YEH_3PA2 = saved
    th["mean_anomaly_c"] += np.radians(info["shift_mean_anomaly_c_deg"])
    th["mean_anomaly_d"] += np.radians(info["shift_mean_anomaly_d_deg"])
    return system_from(like, th)


def _job(args: tuple[str, PlanetarySystem, float]) -> tuple[str, dict[str, Any]]:
    key, system, orbits = args
    out = integrate(system, orbits)
    out["hill_gaps_rh"] = [round(g, 2) for g in hill_gaps(system)]
    out["period_d_days"] = round(system.planets[2].period_days, 3)
    out["ecc_d"] = round(system.planets[2].eccentricity, 4)
    return key, out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--orbits", type=float, default=1e5, help="orbits of b, nominal and draws")
    ap.add_argument("--draws", type=int, default=100)
    ap.add_argument("--map-orbits", type=float, default=2e4)
    ap.add_argument("--map-p", type=float, nargs=3, default=(138.0, 150.0, 30))
    ap.add_argument("--map-e", type=float, nargs=3, default=(0.0, 0.3, 15))
    ap.add_argument("--results", type=Path, default=DATA / "kepler396_hill_stability.json")
    ap.add_argument(
        "--plot", type=Path, default=Path("docs/images/benchmarks/kepler396_hill_stability.png")
    )
    ap.add_argument("--replot", action="store_true", help="only redraw the figure from --results")
    args = ap.parse_args()
    if args.replot:
        plot(args.plot, json.loads(args.results.read_text()))
        return
    clock = time.perf_counter()
    rng = np.random.default_rng(396)
    k396._hill(True)  # matched_system runs the simulator; 3pA2 fails the filter under test

    like_y, info = yeh_like()
    preds = json.loads((DATA / "kepler396_tess_predictions.json").read_text())["solutions"]
    yeh_sys = system_from(like_y, preds["d144_yeh3pA2"]["theta"])
    like_t, _ = k396.make_like(k396.HOLCZER_TESS)
    like_y0, _ = k396.make_like(k396.YEH)
    nominal = {
        "d144_yeh3pA2": yeh_sys,
        "d196": system_from(like_t, preds["d196"]["theta"]),
        "d158_tess": system_from(like_t, preds["d158_tess"]["theta"]),
        "d158_yeh": system_from(like_y0, preds["d158_yeh"]["theta"]),
    }

    draws = {}
    for i in range(args.draws):
        table = {
            p: tuple(
                float(v + s * rng.standard_normal())
                for v, s in zip(k396.YEH_3PA2[p], YEH_3PA2_SIGMA[p], strict=True)
            )
            for p in "bcd"
        }
        draws[f"draw{i:03d}"] = yeh_draw_system(like_y, info, table)

    p_grid = np.linspace(args.map_p[0], args.map_p[1], int(args.map_p[2]))
    e_grid = np.linspace(args.map_e[0], args.map_e[1], int(args.map_e[2]))
    grid = {}
    d0 = yeh_sys.planets[2]
    for i, p in enumerate(p_grid):
        for j, e in enumerate(e_grid):
            d = replace(d0, period_days=float(p), eccentricity=float(e))
            grid[f"map_{i}_{j}"] = replace(yeh_sys, planets=(*yeh_sys.planets[:2], d))

    jobs = [(k, s, args.orbits) for k, s in {**nominal, **draws}.items()]
    jobs += [(k, s, args.map_orbits) for k, s in grid.items()]
    out: dict[str, dict[str, Any]] = {}
    with Pool(args.workers) as pool:
        for n_done, (key, res) in enumerate(pool.imap_unordered(_job, jobs, chunksize=1), 1):
            out[key] = res
            if key in nominal or n_done % 25 == 0:
                print(f"[{n_done}/{len(jobs)}] {key}: {res}", flush=True)

    draw_res = [out[k] for k in draws]
    megno_d = np.array([r["megno"] for r in draw_res])
    gaps_cd = np.array([r["hill_gaps_rh"][1] for r in draw_res])
    summary_draws = {
        "n": len(draw_res),
        "survived": int(sum(r["fate"] == "survived" for r in draw_res)),
        "megno_lt_2p5": int(np.sum(megno_d < 2.5)),
        "megno_median": round(float(np.nanmedian(megno_d)), 3),
        "megno_max": round(float(np.nanmax(megno_d)), 3),
        "fail_umbra_hill_filter": int(
            np.sum(
                np.min([gaps_cd, [r["hill_gaps_rh"][0] for r in draw_res]], axis=0) <= HILL_REQUIRED
            )
        ),
        "cd_gap_rh_range": [round(float(gaps_cd.min()), 2), round(float(gaps_cd.max()), 2)],
        "max_rel_da_max": float(f"{max(max(r['max_rel_da']) for r in draw_res):.3g}"),
        "max_de_max": float(f"{max(max(r['max_de']) for r in draw_res):.3g}"),
    }
    megno_map = np.array(
        [[out[f"map_{i}_{j}"]["megno"] for j in range(len(e_grid))] for i in range(len(p_grid))]
    )
    gap_map = np.array(
        [
            [min(out[f"map_{i}_{j}"]["hill_gaps_rh"]) for j in range(len(e_grid))]
            for i in range(len(p_grid))
        ]
    )
    ok = np.isfinite(megno_map) & (megno_map < 2.5)
    below = gap_map <= HILL_REQUIRED
    summary_map = {
        "cells": int(megno_map.size),
        "regular_megno_lt_2p5": int(ok.sum()),
        "rejected_by_filter": int(below.sum()),
        "rejected_but_regular": int((ok & below).sum()),
        "fraction_of_regular_cells_rejected": round(
            float((ok & below).sum() / max(ok.sum(), 1)), 3
        ),
    }
    results = {
        "target": "Kepler-396: long-term stability vs the finder's Hill pre-filter",
        "method": (
            "REBOUND WHFast (dt = P_b/20, corrector 11) + MEGNO; Jacobi elements at t_ref as "
            "TimingLikelihood simulates them; stop on separation < 1 mutual R_H or r > 5 AU"
        ),
        "hill_required_rh": round(HILL_REQUIRED, 3),
        "orbits_b": args.orbits,
        "map_orbits_b": args.map_orbits,
        "nominal": {k: out[k] for k in nominal},
        "yeh_3pA2_draws": summary_draws,
        "map": {
            **summary_map,
            "period_d_days": [round(float(p), 3) for p in p_grid],
            "ecc_d": [round(float(e), 4) for e in e_grid],
            "megno": [
                [None if not np.isfinite(v) else round(float(v), 3) for v in row]
                for row in megno_map
            ],
            "min_hill_gap_rh": [[round(float(v), 2) for v in row] for row in gap_map],
        },
        "draws": {k: out[k] for k in draws},
        "seconds": round(time.perf_counter() - clock, 1),
    }
    args.results.write_text(json.dumps(results, indent=1) + "\n")
    print(json.dumps({k: results[k] for k in ("nominal", "yeh_3pA2_draws")}, indent=1))
    print(json.dumps(summary_map))
    plot(args.plot, results)


def plot(path: Path, results: dict[str, Any]) -> None:
    """Figure from the results JSON (so it can be redrawn with --replot)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mp = results["map"]
    p_grid, e_grid = np.array(mp["period_d_days"]), np.array(mp["ecc_d"])
    megno_map = np.array([[np.nan if v is None else v for v in row] for row in mp["megno"]])
    gap_map = np.array(mp["min_hill_gap_rh"])
    nominal, draws = results["nominal"], results["draws"]

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.6, 1]})
    shown = np.where(np.isfinite(megno_map), np.clip(megno_map, 1.5, 8.0), np.nan)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#b0b0b0")
    dp, de = np.diff(p_grid).mean() / 2, np.diff(e_grid).mean() / 2
    im = ax.imshow(
        shown.T,
        origin="lower",
        aspect="auto",
        extent=(p_grid[0] - dp, p_grid[-1] + dp, e_grid[0] - de, e_grid[-1] + de),
        cmap=cmap,
        vmin=1.5,
        vmax=8.0,
    )
    fig.colorbar(im, ax=ax, label="MEGNO, clipped at 8 (2 = regular; grey = unstable)")
    cs = ax.contour(p_grid, e_grid, gap_map.T, levels=[HILL_REQUIRED], colors="white", linewidths=2)
    ax.clabel(cs, fmt={HILL_REQUIRED: "2√3 R_H (finder filter)"}, fontsize=8)
    d = nominal["d144_yeh3pA2"]
    ax.plot(d["period_d_days"], d["ecc_d"], "r*", ms=14, mec="white", label="Yeh 3pA2")
    ax.scatter(
        [r["period_d_days"] for r in draws.values()],
        [r["ecc_d"] for r in draws.values()],
        s=6,
        c="red",
        alpha=0.5,
        label="3pA2 draws",
    )
    ax.set_xlim(p_grid[0] - dp, p_grid[-1] + dp)
    ax.set_xlabel("P_d [d] (other elements at Yeh 3pA2)")
    ax.set_ylabel("e_d")
    ax.set_title("MEGNO around d = 144 d; the filter rejects everything above the white line")
    ax.legend(loc="upper left", fontsize=8)

    ax2.scatter(
        [r["hill_gaps_rh"][1] for r in draws.values()],
        [r["megno"] for r in draws.values()],
        s=12,
        c="red",
        alpha=0.6,
        label="3pA2 draws",
    )
    colors = {
        "d144_yeh3pA2": "#d83b3b",
        "d196": "#3b4fd8",
        "d158_tess": "#d8873b",
        "d158_yeh": "#2a9d4b",
    }
    for k, r in nominal.items():
        ax2.scatter(
            r["hill_gaps_rh"][1], r["megno"], s=90, marker="*", c=colors[k], label=k, edgecolor="k"
        )
    ax2.axvline(HILL_REQUIRED, color="k", ls="--", lw=1)
    ax2.axhline(2.0, color="grey", ls=":", lw=1)
    ax2.set_yscale("log")
    ax2.set_xlabel("c-d gap [mutual R_H] (filter needs > 2√3)")
    ax2.set_ylabel(f"MEGNO after {results['orbits_b']:.0e} orbits of b")
    ax2.set_title("Nominal solutions and 3pA2 draws")
    ax2.legend(fontsize=7)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)


if __name__ == "__main__":
    main()
