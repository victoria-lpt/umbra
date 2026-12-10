"""Profile chi2 of the Kepler-396 joint fit over a grid of the two masses.

The joint fit of both planets' transit times pins the period ratio but not the
masses: it prefers ~2-3 M_earth on eccentric orbits, while Xie (2014) gives
b 75.5 and c 17.9 M_earth. Is that a mass-eccentricity degeneracy (chi2 flat
along a valley) or do the published masses fit clearly worse?

For each (m_b, m_c) cell both log10 masses are held fixed (bounds of +-1e-6)
and every other parameter is refit from several starts: ecc_c, ecc_b in
{0.02, 0.15}, each with random omegas. The companion's mean longitude
lambda_c = mean_anomaly_c + omega_c is kept from the start point, since c's
own transits pin its phase; the period ratio also starts from there. Each start
gets 3 x refine(max_evals=300); the best chi2 and theta per cell are kept.

Run (long; writes the JSON after every finished cell):
    uv run python examples/research/kepler396_profile.py \\
        --plot docs/images/benchmarks/kepler396_profile.png

With --durations, Holczer TDVs of both planets are fitted too (design
docs/design/tdv.md §4): theta gains the mean impact parameters impact_b and
impact_b_c (started at the KOI table values, refit in every cell), and the
JSON records chi2_time and chi2_tdv per cell. Radius ratios are fixed at the
KOI table values (koi_ror: 0.0321 for b = K02672.02, 0.0456 for c = K02672.01).

    uv run python examples/research/kepler396_profile.py --durations \
        --results examples/data/kepler396_profile_tdv.json

Smoke test:
    uv run python examples/research/kepler396_profile.py --masses-b 75.5 --masses-c 17.9 \\
        --n-omega 1 --max-evals 30 --results /tmp/p.json
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
from astropy.table import Table

from ttvcompanion.config import load_config
from ttvcompanion.data.store import load_transit_times
from ttvcompanion.inference.likelihood import TimingLikelihood, refine, with_geometry
from ttvcompanion.simulation.nbody import make_simulator
from ttvcompanion.simulation.observe import ObservationModel
from ttvcompanion.simulation.prior import CompanionPrior

TWO_PI = 2 * np.pi
PUBLISHED = {"mass_b_earth": 75.5, "mass_c_earth": 17.9}  # Xie (2014)
# KOI cumulative table (NASA Exoplanet Archive): koi_ror and koi_impact.
RADIUS_RATIO = {"b": 0.0321, "c": 0.0456}
KOI_IMPACT = {"impact_b": 0.643, "impact_b_c": 0.242}

_LIKE: TimingLikelihood | None = None
_LOW: np.ndarray | None = None
_HIGH: np.ndarray | None = None
_NREFINE = 3
_MAX_EVALS = 300


def build_likelihood(
    config: Path,
    transits_path: Path,
    companion_path: Path,
    jitter_minutes: float,
    durations: bool = False,
    impact_max: float = 1.0,
) -> tuple[TimingLikelihood, np.ndarray, np.ndarray]:
    """The joint likelihood and its parameter bounds (with impact parameters if durations)."""
    cfg = load_config(config)
    transits = load_transit_times(transits_path)
    meta = Table.read(transits_path, format="ascii.ecsv").meta
    prior = CompanionPrior(cfg.prior)
    names, low, high = prior.names, prior.theta_bounds.low, prior.theta_bounds.high
    if durations:
        box = {g: (0.0, impact_max) for g in ("impact_b", "impact_b_c")}
        names, low, high = with_geometry(names, low, high, ("impact_b", "impact_b_c"), box)
    like = TimingLikelihood(
        transits,
        names,
        float(meta["stellar_mass_msun"]),
        ObservationModel(cfg.observation).t_start,
        make_simulator("ttvfast"),
        jitter_days=jitter_minutes / 1440.0,
        companion=load_transit_times(companion_path),
        durations=durations,
        radius_ratio=RADIUS_RATIO["b"],
        radius_ratio_c=RADIUS_RATIO["c"],
    )
    return like, low, high


def _init(like: TimingLikelihood, low: np.ndarray, high: np.ndarray, n: int, ev: int) -> None:
    global _LIKE, _LOW, _HIGH, _NREFINE, _MAX_EVALS
    _LIKE, _LOW, _HIGH, _NREFINE, _MAX_EVALS = like, low, high, n, ev


def _fit(task: tuple[int, np.ndarray, int, int]) -> tuple[int, float, list[float]]:
    """Refit one start with both masses fixed; returns (cell, chi2, theta)."""
    cell, theta, i_mc, i_mb = task
    assert _LIKE is not None and _LOW is not None and _HIGH is not None
    low, high = _LOW.copy(), _HIGH.copy()
    for i in (i_mc, i_mb):
        low[i], high[i] = theta[i] - 1e-6, theta[i] + 1e-6
    chi2 = float("inf")
    for _ in range(_NREFINE):
        theta, chi2 = refine(_LIKE, theta, low, high, max_evals=_MAX_EVALS)
    return cell, float(chi2), [float(v) for v in theta]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, default=Path("configs/benchmarks_wide_ecc.yaml"))
    ap.add_argument("--transits", type=Path, default=Path("examples/data/kepler396b.ecsv"))
    ap.add_argument("--companion", type=Path, default=Path("examples/data/kepler396c.ecsv"))
    ap.add_argument("--start", type=Path, default=Path("examples/data/kepler396_joint_jitter.json"))
    ap.add_argument("--masses-b", type=float, nargs="+", default=[2, 5, 10, 20, 40, 75, 120])
    ap.add_argument("--masses-c", type=float, nargs="+", default=[2, 5, 10, 18, 30])
    ap.add_argument("--eccs", type=float, nargs="+", default=[0.02, 0.15])
    ap.add_argument("--n-omega", type=int, default=2, help="random omega draws per ecc pair")
    ap.add_argument("--n-refine", type=int, default=3)
    ap.add_argument("--max-evals", type=int, default=300)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--results", type=Path, default=Path("examples/data/kepler396_profile.json"))
    ap.add_argument("--plot", type=Path, default=None)
    ap.add_argument("--durations", action="store_true", help="fit Holczer TDVs too")
    ap.add_argument(
        "--impact-max",
        type=float,
        default=0.75,
        help="upper bound of both impact parameters (chord duration model valid to ~0.75)",
    )
    args = ap.parse_args()
    t0 = time.perf_counter()

    start = json.loads(args.start.read_text())
    jitter_min = float(start.get("jitter_minutes") or 0.0)
    like, low, high = build_likelihood(
        args.config, args.transits, args.companion, jitter_min, args.durations, args.impact_max
    )
    names = like.names
    idx = {n: i for i, n in enumerate(names)}
    start_theta = {**KOI_IMPACT, **start["theta"]}
    theta0 = np.clip(np.array([start_theta[n] for n in names]), low + 1e-9, high - 1e-9)
    lambda_c = float(theta0[idx["mean_anomaly_c"]] + theta0[idx["omega_c"]])
    chi2_start = like.chi2(theta0)
    print(f"start chi2 {chi2_start:.2f}, lambda_c {lambda_c:.4f}", flush=True)

    rng = np.random.default_rng(args.seed)
    cells: list[tuple[float, float]] = []
    tasks: list[tuple[int, np.ndarray, int, int]] = []
    for mb in args.masses_b:
        for mc in args.masses_c:
            cell = len(cells)
            cells.append((mb, mc))
            for ecc_c in args.eccs:
                for ecc_b in args.eccs:
                    for _ in range(args.n_omega):
                        th = theta0.copy()
                        th[idx["log10_mass_b_earth"]] = np.log10(mb)
                        th[idx["log10_mass_c_earth"]] = np.log10(mc)
                        th[idx["ecc_c"]] = ecc_c
                        th[idx["ecc_b"]] = ecc_b
                        om_c, om_b = rng.uniform(0, TWO_PI, 2)
                        th[idx["omega_c"]] = om_c
                        th[idx["omega_b"]] = om_b
                        th[idx["mean_anomaly_c"]] = (lambda_c - om_c) % TWO_PI
                        tasks.append(
                            (cell, th, idx["log10_mass_c_earth"], idx["log10_mass_b_earth"])
                        )
    per_cell = len(tasks) // len(cells)
    print(f"{len(cells)} cells x {per_cell} starts = {len(tasks)} fits", flush=True)

    best: dict[int, tuple[float, list[float]]] = {}
    parts: dict[int, Any] = {}  # chi2_parts of the best theta, per cell (durations only)
    done: dict[int, int] = {}
    results: dict[str, Any] = {}

    def write() -> None:
        grid = []
        for c, (mb, mc) in enumerate(cells):
            row: dict[str, Any] = {
                "mass_b_earth": mb,
                "mass_c_earth": mc,
                "starts_done": done.get(c, 0),
            }
            if c in best:
                chi2, th = best[c]
                row["chi2"] = round(chi2, 3) if np.isfinite(chi2) else None
                row["theta"] = dict(zip(names, th, strict=True))
                if args.durations and np.isfinite(chi2):
                    if c not in parts:
                        parts[c] = like.chi2_parts(np.array(th))
                    row["chi2_time"] = round(parts[c].time, 3)
                    row["chi2_tdv_b"] = round(parts[c].tdv_b, 3)
                    row["chi2_tdv_c"] = round(parts[c].tdv_c, 3)
            grid.append(row)
        finite = [r for r in grid if r.get("chi2") is not None]
        results.update(
            {
                "target": "Kepler-396 (joint b + c)",
                "config": str(args.config),
                "jitter_minutes": jitter_min,
                "durations": args.durations,
                "impact_max": args.impact_max if args.durations else None,
                "radius_ratio": RADIUS_RATIO if args.durations else None,
                "n_tdv_b": like.n_tdv_b,
                "n_tdv_c": like.n_tdv_c,
                "n_transits_b": len(like.transits),
                "start_chi2": round(chi2_start, 3),
                "published_xie2014": PUBLISHED,
                "starts_per_cell": per_cell,
                "n_refine": args.n_refine,
                "max_evals": args.max_evals,
                "best_cell": min(finite, key=lambda r: r["chi2"]) if finite else None,
                "grid": grid,
                "seconds": round(time.perf_counter() - t0, 1),
            }
        )
        args.results.parent.mkdir(parents=True, exist_ok=True)
        args.results.write_text(json.dumps(results, indent=2) + "\n")

    with Pool(
        args.workers, initializer=_init, initargs=(like, low, high, args.n_refine, args.max_evals)
    ) as pool:
        for cell, chi2, th in pool.imap_unordered(_fit, tasks):
            done[cell] = done.get(cell, 0) + 1
            if cell not in best or chi2 < best[cell][0]:
                best[cell] = (chi2, th)
                parts.pop(cell, None)
            if done[cell] == per_cell:
                mb, mc = cells[cell]
                th_b = dict(zip(names, best[cell][1], strict=True))
                print(
                    f"m_b {mb:6.1f} m_c {mc:5.1f}: chi2 {best[cell][0]:9.2f} "
                    f"ecc_b {th_b['ecc_b']:.3f} ecc_c {th_b['ecc_c']:.3f} "
                    f"[{time.perf_counter() - t0:.0f} s]",
                    flush=True,
                )
                write()
    write()
    print(json.dumps(results["best_cell"], indent=2))

    if args.plot is not None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        mbs, mcs = list(args.masses_b), list(args.masses_c)
        z = np.full((len(mcs), len(mbs)), np.nan)
        for c, (mb, mc) in enumerate(cells):
            if c in best and np.isfinite(best[c][0]):
                z[mcs.index(mc), mbs.index(mb)] = best[c][0]
        dz = z - np.nanmin(z)
        fig, ax = plt.subplots(figsize=(8, 4.8))
        im = ax.imshow(np.clip(dz, 0, 100), origin="lower", cmap="viridis_r", aspect="auto")
        for i in range(len(mcs)):
            for j in range(len(mbs)):
                if np.isfinite(dz[i, j]):
                    ax.text(
                        j,
                        i,
                        f"{dz[i, j]:.1f}",
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="w" if dz[i, j] > 50 else "k",
                    )
        ax.set_xticks(range(len(mbs)), [f"{m:g}" for m in mbs])
        ax.set_yticks(range(len(mcs)), [f"{m:g}" for m in mcs])
        ax.set_xlabel("planet b mass [M⊕] (fixed)")
        ax.set_ylabel("planet c mass [M⊕] (fixed)")
        fig.colorbar(im, ax=ax, label="Δχ² vs best cell (clipped at 100)")
        ax.set_title(
            f"Kepler-396 joint fit: profile χ² (min {np.nanmin(z):.1f}); Xie 2014: b 75.5, c 17.9"
        )
        fig.tight_layout()
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot, dpi=130)


if __name__ == "__main__":
    main()
