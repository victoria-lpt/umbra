"""Profile chi2 over the third planet's period (Kepler-396).

The three-planet search (examples/kepler396_three_planet.py) put d at ~151 d,
while Yeh et al. (2026) found 144 d with Kepler + TESS times. Here d's period
is held fixed on a grid and everything else (12 parameters) is refit, to see
whether 144 and 151 d are separate minima or one broad dip.

For each period: start from the 10 best three-planet solutions (with d moved
to that period) plus the best one with d's mean longitude scanned over a grid;
the starts are screened by chi2 and the best few refined (quoted errors, no
jitter unless --jitter-minutes is given).

Run (~45 min on 8 cores):
    uv run python examples/research/kepler396_period_d_profile.py

Kepler + TESS times, d's period up to ~280 d:
    uv run python examples/research/kepler396_period_d_profile.py \\
        --config configs/kepler396_three_planet_wide.yaml \\
        --transits examples/data/kepler396b_kepler_tess.ecsv \\
        --companion examples/data/kepler396c_kepler_tess.ecsv \\
        --search examples/data/kepler396_three_planet_tess.json \\
        --periods $(seq 135 2.5 280) $(seq 140 0.5 150) $(seq 188 0.5 205) \\
        --label "Kepler + TESS times" \\
        --results examples/data/kepler396_period_d_profile_tess.json \\
        --plot docs/images/benchmarks/kepler396_period_d_profile_tess.png

Relaxed Hill pre-filter, seeded with Yeh et al.'s 3pA2 (research log section 23):
    uv run python examples/research/kepler396_yeh_seed.py
    uv run python examples/research/kepler396_period_d_profile.py --workers 16 \\
        --config configs/kepler396_three_planet_yeh.yaml \\
        --transits examples/data/kepler396b_yeh2026.ecsv \\
        --companion examples/data/kepler396c_yeh2026.ecsv \\
        --search examples/data/kepler396_three_planet_yeh.json \\
        --extra-seeds examples/data/kepler396_yeh_3pa2_seed.json "Yeh et al. times" \\
        --hill-factor 0 --periods $(seq 135 0.5 165) --label "Yeh et al. 2026 times" \\
        --results examples/data/kepler396_period_d_profile_yeh_hill0.json \\
        --plot docs/images/benchmarks/kepler396_period_d_profile_yeh_hill0.png

Smoke test:
    uv run python examples/research/kepler396_period_d_profile.py --periods 144 151 \\
        --n-refine-starts 1 --max-evals 15 --results /tmp/pd.json --plot /tmp/pd.png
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
from ttvcompanion.inference.likelihood import TimingLikelihood, refine
from ttvcompanion.simulation.nbody import HILL_FACTOR, make_simulator
from ttvcompanion.simulation.observe import ObservationModel
from ttvcompanion.simulation.prior import CompanionPrior

TWO_PI = 2 * np.pi
MIN = 1440.0
YEH_PERIOD_D = 144.0

_LIKE: TimingLikelihood | None = None
_CFG: dict[str, Any] = {}


def _init(like: TimingLikelihood, cfg: dict[str, Any]) -> None:
    global _LIKE, _CFG
    _LIKE, _CFG = like, cfg


def _profile_point(ratio: float) -> tuple[float, float, list[float]]:
    """Best chi2 with P_d / P_b held at `ratio`; returns (ratio, chi2, theta)."""
    assert _LIKE is not None
    c = _CFG
    i_ratio = c["i_ratio"]
    low, high = c["low"].copy(), c["high"].copy()
    low[i_ratio], high[i_ratio] = ratio - 1e-6, ratio + 1e-6
    starts = []
    for th in c["seeds"]:
        s = np.array(th)
        s[i_ratio] = ratio
        starts.append(s)
    best = np.array(c["seeds"][0])
    om = best[c["i_omega_d"]]
    for lam in np.linspace(0, TWO_PI, c["phases"], endpoint=False):
        s = best.copy()
        s[i_ratio] = ratio
        s[c["i_mean_d"]] = (lam - om) % TWO_PI
        starts.append(s)
    if c["max_ecc_d"] is not None:
        # Short P_d: seeds carry e_d ~ 0.2, which makes d's orbit cross c's and
        # fail the Hill check; cap e_d so the starts are near-circular.
        for s in starts:
            s[c["i_ecc_d"]] = min(s[c["i_ecc_d"]], c["max_ecc_d"])
    if c["max_ecc_c"] is not None:
        # Below ~125 d even a circular d crosses c's orbit when e_c ~ 0.13, so
        # add copies of the starts with c's eccentricity capped too.
        extra = [s.copy() for s in starts]
        for s in extra:
            s[c["i_ecc_c"]] = min(s[c["i_ecc_c"]], c["max_ecc_c"])
        starts += extra
    starts = [np.clip(s, low + 1e-9, high - 1e-9) for s in starts]
    chi2s = [_LIKE.chi2(s) for s in starts]
    out_chi2, out_th = np.inf, starts[0]
    for k in np.argsort(chi2s)[: c["n_refine_starts"]]:
        th, chi2 = starts[k], chi2s[k]
        for _ in range(c["n_refine"]):
            th, chi2 = refine(_LIKE, th, low, high, max_evals=c["max_evals"])
        if chi2 < out_chi2:
            out_chi2, out_th = chi2, th
    return ratio, float(out_chi2), [float(v) for v in out_th]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, default=Path("configs/kepler396_three_planet.yaml"))
    ap.add_argument("--transits", type=Path, default=Path("examples/data/kepler396b.ecsv"))
    ap.add_argument("--companion", type=Path, default=Path("examples/data/kepler396c.ecsv"))
    ap.add_argument(
        "--search", type=Path, default=Path("examples/data/kepler396_three_planet.json")
    )
    ap.add_argument("--jitter-minutes", type=float, default=0.0)
    ap.add_argument("--label", default="Kepler times only", help="data label for title/results")
    ap.add_argument(
        "--periods",
        type=float,
        nargs="+",
        default=None,
        help="d's periods [d] (default: 135-200 by 1, plus 141-155 by 0.25)",
    )
    ap.add_argument("--phases", type=int, default=8)
    ap.add_argument("--n-refine-starts", type=int, default=3)
    ap.add_argument("--n-refine", type=int, default=2)
    ap.add_argument("--max-evals", type=int, default=300)
    ap.add_argument(
        "--max-ecc-d",
        type=float,
        default=None,
        help="cap d's eccentricity in the starts (refits may raise it); for short P_d",
    )
    ap.add_argument(
        "--max-ecc-c",
        type=float,
        default=None,
        help="also try every start with c's eccentricity capped at this value",
    )
    ap.add_argument(
        "--hill-factor",
        default=str(HILL_FACTOR),
        help="gap required by the Hill pre-filter, in mutual Hill radii (default 2 sqrt(3); "
        "0: only crossing orbits are rejected; 'none': no pre-filter, the N-body run decides)",
    )
    ap.add_argument(
        "--extra-seeds",
        nargs=2,
        metavar=("FILE", "KEY"),
        default=None,
        help="add the start in FILE's seeds[KEY]['theta'] (kepler396_yeh_seed.py)",
    )
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument(
        "--results", type=Path, default=Path("examples/data/kepler396_period_d_profile.json")
    )
    ap.add_argument(
        "--plot",
        type=Path,
        default=Path("docs/images/benchmarks/kepler396_period_d_profile.png"),
    )
    args = ap.parse_args()
    hill_factor = None if args.hill_factor.lower() == "none" else float(args.hill_factor)
    t0 = time.perf_counter()

    cfg = load_config(args.config)
    prior = CompanionPrior(cfg.prior)
    names = prior.names
    like = TimingLikelihood(
        load_transit_times(args.transits),
        names,
        float(Table.read(args.transits, format="ascii.ecsv").meta["stellar_mass_msun"]),
        ObservationModel(cfg.observation).t_start,
        make_simulator("ttvfast", hill_factor=hill_factor),
        jitter_days=args.jitter_minutes / MIN,
        companion=load_transit_times(args.companion),
    )
    p_b = like.ephemeris.period_days
    search = json.loads(args.search.read_text())
    seeds = [[r["theta"][n] for n in names] for r in search["three_planet_top10"]]
    if args.extra_seeds is not None:
        path, key = args.extra_seeds
        extra = json.loads(Path(path).read_text())["seeds"][key]
        if abs(extra["t_ref"] - like.t_ref) > 1e-6:
            raise SystemExit(f"{path}: seed is for t_ref {extra['t_ref']}, not {like.t_ref}")
        seeds.append([extra["theta"][n] for n in names])
    periods = (
        sorted({round(p, 2) for p in args.periods})
        if args.periods is not None
        else sorted(
            {round(float(p), 2) for p in np.arange(135.0, 200.01, 1.0)}
            | {round(float(p), 2) for p in np.arange(141.0, 155.01, 0.25)}
        )
    )
    idx = {n: i for i, n in enumerate(names)}
    shared = {
        "seeds": seeds,
        "low": prior.theta_bounds.low,
        "high": prior.theta_bounds.high,
        "i_ratio": idx["period_ratio_d"],
        "i_omega_d": idx["omega_d"],
        "i_mean_d": idx["mean_anomaly_d"],
        "i_ecc_d": idx["ecc_d"],
        "max_ecc_d": args.max_ecc_d,
        "i_ecc_c": idx["ecc_c"],
        "max_ecc_c": args.max_ecc_c,
        "phases": args.phases,
        "n_refine_starts": args.n_refine_starts,
        "n_refine": args.n_refine,
        "max_evals": args.max_evals,
    }
    print(f"{len(periods)} periods, P_b {p_b:.4f} d", flush=True)

    rows: list[dict[str, Any]] = []
    with Pool(args.workers, initializer=_init, initargs=(like, shared)) as pool:
        for ratio, chi2, th in pool.imap_unordered(_profile_point, [p / p_b for p in periods]):
            t = dict(zip(names, th, strict=True))
            rows.append(
                {
                    "period_d_days": round(ratio * p_b, 3),
                    "chi2": round(chi2, 2) if np.isfinite(chi2) else None,
                    "mass_b_earth": round(10 ** t["log10_mass_b_earth"], 3),
                    "mass_c_earth": round(10 ** t["log10_mass_c_earth"], 3),
                    "mass_d_earth": round(10 ** t["log10_mass_d_earth"], 3),
                    "ecc_b": round(t["ecc_b"], 4),
                    "ecc_c": round(t["ecc_c"], 4),
                    "ecc_d": round(t["ecc_d"], 4),
                    "theta": t,
                }
            )
            print(
                f"P_d {ratio * p_b:7.2f} d: chi2 {chi2:8.1f} "
                f"[{len(rows)}/{len(periods)}, {time.perf_counter() - t0:.0f} s]",
                flush=True,
            )
    rows.sort(key=lambda r: r["period_d_days"])
    finite = [r for r in rows if r["chi2"] is not None]
    best = min(finite, key=lambda r: r["chi2"])
    near_yeh = min(finite, key=lambda r: abs(r["period_d_days"] - YEH_PERIOD_D))
    results = {
        "target": f"Kepler-396, d's period profile ({args.label})",
        "jitter_minutes": args.jitter_minutes,
        "hill_factor": hill_factor,
        "extra_seeds": args.extra_seeds,
        "max_ecc_d_start": args.max_ecc_d,
        "max_ecc_c_start": args.max_ecc_c,
        "n_times": len(like.sigma_all),
        "best": {k: v for k, v in best.items() if k != "theta"},
        "at_yeh_144d": {k: v for k, v in near_yeh.items() if k != "theta"},
        "delta_chi2_yeh_minus_best": round(near_yeh["chi2"] - best["chi2"], 2),
        "profile": rows,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps({k: v for k, v in results.items() if k != "profile"}, indent=2))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = np.array([r["period_d_days"] for r in finite])
    fig, (ax, axm) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    ax.plot(p, [r["chi2"] for r in finite], "o-", color="#3b4fd8", ms=3)
    if p.min() <= YEH_PERIOD_D <= p.max():
        ax.axvline(YEH_PERIOD_D, color="#d83b3b", ls="--", label="Yeh et al. 2026: 144 d")
    p_c = p_b * float(np.median([s[idx["period_ratio"]] for s in seeds]))
    for k, lab in ((1.5, "3:2 with c"), (5 / 3, "5:3 with c"), (2.0, "2:1 with c")):
        if p.min() <= k * p_c <= p.max():
            ax.axvline(k * p_c, color="0.6", ls=":", lw=1)
            ax.text(k * p_c, ax.get_ylim()[1], lab, fontsize=7, rotation=90, va="top")
    ax.set_ylabel("best χ² (d's period fixed)")
    ax.set_yscale("log")
    ax.legend(fontsize=8)
    for key, lab, color in (
        ("mass_b_earth", "b", "#3b4fd8"),
        ("mass_c_earth", "c", "#2a9d4b"),
        ("mass_d_earth", "d", "#d8873b"),
    ):
        axm.plot(p, [r[key] for r in finite], "o-", ms=3, color=color, label=lab)
    axm.set_ylabel("best-fit mass [M⊕]")
    axm.set_xlabel("period of d [d]")
    axm.set_yscale("log")
    axm.legend(fontsize=8)
    fig.suptitle(f"Kepler-396: χ² profile over the third planet's period ({args.label})")
    fig.tight_layout()
    args.plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.plot, dpi=130)


if __name__ == "__main__":
    main()
