"""Does a third planet fit Kepler-396's transit times without extra error?

The two-planet joint fit of b's 31 and c's 13 Kepler transit times leaves
chi2 ~ 628 with the quoted errors (it needs ~5 min of jitter on c to fit).
Yeh et al. (2026, arXiv 2611.17667) add a non-transiting planet d at 144 d
(4-5 M_earth), which fits Kepler + TESS times far better. This searches for
d with the Kepler times only, using the quoted errors (no jitter):

1. Two-planet baseline: refine the best joint fit (and a Yeh-like b/c start)
   without jitter.
2. Scan: for each base, add d over a grid of P_d / P_b, d's mean longitude
   and mass; one chi2 evaluation per start (cheap).
3. Refine the best scan starts, plus Yeh's d (144 d) at every scanned phase,
   with all 13 parameters free.
Reports chi2, BIC (k ln n with 8 vs 13 parameters) and the best solution, and
plots the O-C of both planets for the best two- and three-planet fits.

Run (long, ~1-2 h on 8 cores):
    uv run python examples/kepler396_three_planet.py

Smoke test:
    uv run python examples/kepler396_three_planet.py --ratios 3.35 --phases 2 \\
        --masses 4.5 --n-refine-starts 2 --max-evals 20 --results /tmp/t.json --plot /tmp/t.png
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
from ttvcompanion.simulation.nbody import make_simulator
from ttvcompanion.simulation.observe import ObservationModel
from ttvcompanion.simulation.prior import D_NAMES, CompanionPrior

TWO_PI = 2 * np.pi
MIN = 1440.0
YEH_D = {"period_days": 144.0, "mass_earth": 4.5, "ecc": 0.05}  # Yeh et al. 2026, model 3pA2
YEH_BC = {"mass_b_earth": 9.2, "mass_c_earth": 4.2, "ecc_b": 0.13, "ecc_c": 0.11}

_LIKE: TimingLikelihood | None = None
_LOW: np.ndarray | None = None
_HIGH: np.ndarray | None = None
_NREFINE = 2
_MAX_EVALS = 300


def _init(like: TimingLikelihood, low: np.ndarray, high: np.ndarray, n: int, ev: int) -> None:
    global _LIKE, _LOW, _HIGH, _NREFINE, _MAX_EVALS
    _LIKE, _LOW, _HIGH, _NREFINE, _MAX_EVALS = like, low, high, n, ev


def _chi2(theta: np.ndarray) -> float:
    assert _LIKE is not None
    return _LIKE.chi2(theta)


def _refit(theta: np.ndarray) -> tuple[float, list[float]]:
    assert _LIKE is not None and _LOW is not None and _HIGH is not None
    chi2 = _LIKE.chi2(theta)
    for _ in range(_NREFINE):
        theta, chi2 = refine(_LIKE, theta, _LOW, _HIGH, max_evals=_MAX_EVALS)
    return float(chi2), [float(v) for v in theta]


def make_likelihood(
    config: Path, transits: Path, companion: Path, jitter_minutes: float
) -> tuple[TimingLikelihood, CompanionPrior]:
    cfg = load_config(config)
    prior = CompanionPrior(cfg.prior)
    like = TimingLikelihood(
        load_transit_times(transits),
        prior.names,
        float(Table.read(transits, format="ascii.ecsv").meta["stellar_mass_msun"]),
        ObservationModel(cfg.observation).t_start,
        make_simulator("ttvfast"),
        jitter_days=jitter_minutes / MIN,
        companion=load_transit_times(companion),
    )
    return like, prior


def seed_starts(
    args: argparse.Namespace, names: tuple[str, ...], low: np.ndarray, high: np.ndarray
) -> list[np.ndarray]:
    """Best solutions from earlier runs, at least 0.02 apart in P_d / P_b."""
    out: list[np.ndarray] = []
    for path in args.seeds:
        data = json.loads(Path(path).read_text())
        rows = data.get("profile") or data.get("three_planet_top10") or []
        rows = sorted((r for r in rows if r.get("chi2") is not None), key=lambda r: r["chi2"])
        picked: list[float] = []
        for r in rows:
            ratio = r["theta"]["period_ratio_d"]
            if all(abs(ratio - q) >= 0.02 for q in picked):
                picked.append(ratio)
                th = np.array([r["theta"][n] for n in names])
                out.append(np.clip(th, low + 1e-9, high - 1e-9))
            if len(picked) >= args.n_seeds:
                break
    print(f"{len(out)} seed starts from {len(args.seeds)} file(s)", flush=True)
    return out


def summary(names: tuple[str, ...], theta: list[float], chi2: float) -> dict[str, Any]:
    t = dict(zip(names, theta, strict=True))
    out: dict[str, Any] = {
        "chi2": round(chi2, 2) if np.isfinite(chi2) else None,
        "mass_b_earth": round(10 ** t["log10_mass_b_earth"], 3),
        "mass_c_earth": round(10 ** t["log10_mass_c_earth"], 3),
        "ecc_b": round(t["ecc_b"], 4),
        "ecc_c": round(t["ecc_c"], 4),
    }
    if "log10_mass_d_earth" in t:
        out["mass_d_earth"] = round(10 ** t["log10_mass_d_earth"], 3)
        out["ecc_d"] = round(t["ecc_d"], 4)
        out["period_ratio_d"] = round(t["period_ratio_d"], 5)
    out["theta"] = t
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config3", type=Path, default=Path("configs/kepler396_three_planet.yaml"))
    ap.add_argument("--transits", type=Path, default=Path("examples/data/kepler396b.ecsv"))
    ap.add_argument("--companion", type=Path, default=Path("examples/data/kepler396c.ecsv"))
    ap.add_argument("--start", type=Path, default=Path("examples/data/kepler396_joint_jitter.json"))
    ap.add_argument("--jitter-minutes", type=float, default=0.0)
    ap.add_argument(
        "--ratios",
        type=float,
        nargs="+",
        default=None,
        help="P_d / P_b grid (default: 2.2-4.5 by 0.05 plus 3.0-3.6 by 0.01)",
    )
    ap.add_argument("--phases", type=int, default=12, help="d's mean longitude grid size")
    ap.add_argument("--masses", type=float, nargs="+", default=[1.0, 4.5, 15.0])
    ap.add_argument("--n-refine-starts", type=int, default=48)
    ap.add_argument(
        "--seeds",
        type=Path,
        nargs="*",
        default=[],
        help="earlier results (this script's JSON or kepler396_period_d_profile.py's) "
        "whose best distinct solutions are refined as extra starts",
    )
    ap.add_argument("--n-seeds", type=int, default=12, help="per seed file")
    ap.add_argument("--n-refine", type=int, default=2)
    ap.add_argument("--max-evals", type=int, default=300)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument(
        "--results", type=Path, default=Path("examples/data/kepler396_three_planet.json")
    )
    ap.add_argument(
        "--plot", type=Path, default=Path("docs/images/benchmarks/kepler396_three_planet.png")
    )
    args = ap.parse_args()
    t0 = time.perf_counter()

    like3, prior3 = make_likelihood(
        args.config3, args.transits, args.companion, args.jitter_minutes
    )
    names3 = prior3.names
    names2 = tuple(n for n in names3 if n not in D_NAMES)
    i3 = {n: k for k, n in enumerate(names3)}
    two_cols = [i3[n] for n in names2]
    low3, high3 = prior3.theta_bounds.low, prior3.theta_bounds.high
    low2, high2 = low3[two_cols], high3[two_cols]
    # The two-planet likelihood on the same data: same names minus d's block.
    like2 = TimingLikelihood(
        like3.transits,
        names2,
        like3.stellar_mass,
        like3.t_ref,
        like3.simulator,
        jitter_days=like3.jitter_days,
        companion=like3.companion,
    )

    start = json.loads(args.start.read_text())["theta"]
    base_joint = np.array([start[n] for n in names2])
    i2 = {n: k for k, n in enumerate(names2)}
    base_yeh = base_joint.copy()
    base_yeh[i2["log10_mass_b_earth"]] = np.log10(YEH_BC["mass_b_earth"])
    base_yeh[i2["log10_mass_c_earth"]] = np.log10(YEH_BC["mass_c_earth"])
    base_yeh[i2["ecc_b"]] = YEH_BC["ecc_b"]
    base_yeh[i2["ecc_c"]] = YEH_BC["ecc_c"]
    bases = {"joint fit": base_joint, "Yeh-like b/c": base_yeh}

    # 1. Two-planet baseline, same errors.
    with Pool(
        2, initializer=_init, initargs=(like2, low2, high2, args.n_refine + 1, args.max_evals)
    ) as pool:
        base_fits = pool.map(
            _refit, [np.clip(b, low2 + 1e-9, high2 - 1e-9) for b in bases.values()]
        )
    two = min(
        (
            summary(names2, th, c) | {"start": k}
            for k, (c, th) in zip(bases, base_fits, strict=True)
        ),
        key=lambda r: r["chi2"] if r["chi2"] is not None else np.inf,
    )
    print(f"two-planet baseline chi2 {two['chi2']} ({two['start']})", flush=True)

    # 2. Scan d on top of each refined base.
    ratios = (
        args.ratios
        if args.ratios is not None
        else sorted(
            {round(r, 3) for r in np.arange(2.2, 4.501, 0.05)}
            | {round(r, 3) for r in np.arange(3.0, 3.601, 0.01)}
        )
    )
    yeh_ratio = YEH_D["period_days"] / like3.ephemeris.period_days
    lambdas = np.linspace(0, TWO_PI, args.phases, endpoint=False)
    rng = np.random.default_rng(0)
    scan: list[np.ndarray] = []
    yeh_starts: list[np.ndarray] = []
    for _, th2 in base_fits:
        for ratio in [*ratios, yeh_ratio]:
            for lam in lambdas:
                for m_d in args.masses if ratio != yeh_ratio else [YEH_D["mass_earth"]]:
                    th = np.zeros(len(names3))
                    th[two_cols] = th2
                    om = rng.uniform(0, TWO_PI)
                    th[i3["log10_mass_d_earth"]] = np.log10(m_d)
                    th[i3["period_ratio_d"]] = ratio
                    th[i3["ecc_d"]] = YEH_D["ecc"]
                    th[i3["omega_d"]] = om
                    th[i3["mean_anomaly_d"]] = (lam - om) % TWO_PI
                    th = np.clip(th, low3 + 1e-9, high3 - 1e-9)
                    (yeh_starts if ratio == yeh_ratio else scan).append(th)
    with Pool(
        args.workers,
        initializer=_init,
        initargs=(like3, low3, high3, args.n_refine, args.max_evals),
    ) as pool:
        scan_chi2 = np.array(pool.map(_chi2, scan, chunksize=16))
        print(
            f"scan: {len(scan)} starts, best chi2 {np.min(scan_chi2):.1f} "
            f"[{time.perf_counter() - t0:.0f} s]",
            flush=True,
        )
        order = np.argsort(scan_chi2)[: args.n_refine_starts]
        starts = [scan[k] for k in order] + yeh_starts + seed_starts(args, names3, low3, high3)
        fits: list[tuple[float, list[float]]] = []
        for k, fit in enumerate(pool.imap_unordered(_refit, starts)):
            fits.append(fit)
            if (k + 1) % 8 == 0:
                print(
                    f"refined {k + 1}/{len(starts)}, best chi2 {min(c for c, _ in fits):.1f} "
                    f"[{time.perf_counter() - t0:.0f} s]",
                    flush=True,
                )
    fits.sort(key=lambda r: r[0])
    three = [summary(names3, th_fit, c) for c, th_fit in fits[:10]]
    n = len(like3.sigma_all)
    best3 = fits[0]

    def bic(chi2: float | None, k: int) -> float | None:
        return None if chi2 is None else round(chi2 + k * np.log(n), 2)

    results: dict[str, Any] = {
        "target": "Kepler-396 (b, c transit; d searched)",
        "data": f"{args.transits.name} + {args.companion.name}",
        "jitter_minutes": args.jitter_minutes,
        "n_times": n,
        "two_planet": two | {"bic": bic(two["chi2"], 8)},
        "three_planet_best": three[0] | {"bic": bic(three[0]["chi2"], 13)},
        "three_planet_top10": three,
        "delta_bic_three_minus_two": (
            None
            if two["chi2"] is None or three[0]["chi2"] is None
            else round(three[0]["chi2"] + 13 * np.log(n) - two["chi2"] - 8 * np.log(n), 2)
        ),
        "period_d_days_best": round(
            best3[1][i3["period_ratio_d"]] * like3.ephemeris.period_days, 3
        ),
        "scan_starts": len(scan),
        "refined_starts": len(starts),
        "yeh2026": {"d": YEH_D, "bc_3pA2": YEH_BC},
        "seconds": round(time.perf_counter() - t0, 1),
    }
    # Same fits with the 4.9 min jitter, for comparison with the two-planet chi2 43.
    jit = like3.with_jitter(4.905 / MIN)
    results["chi2_with_4p9min_jitter"] = {
        "two_planet": round(
            like2.with_jitter(4.905 / MIN).chi2(np.array([two["theta"][k] for k in names2])), 2
        ),
        "three_planet": round(jit.chi2(np.array(best3[1])), 2),
    }
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps({k: v for k, v in results.items() if k != "three_planet_top10"}, indent=2))

    plot(args.plot, like2, like3, np.array([two["theta"][k] for k in names2]), np.array(best3[1]))


def plot(
    path: Path,
    like2: TimingLikelihood,
    like3: TimingLikelihood,
    theta2: np.ndarray,
    theta3: np.ndarray,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tb, tc = like3.transits, like3.companion
    assert tc is not None
    nb = len(tb)
    sig = like3.sigma_all
    sig_b, sig_c = sig[:nb], sig[nb:]

    def line(epochs: np.ndarray, t: np.ndarray, s: np.ndarray) -> np.ndarray:
        w = 1.0 / s**2
        design = np.column_stack([np.ones(len(epochs)), epochs.astype(np.float64)])
        coef = np.linalg.solve(design.T @ (design * w[:, None]), design.T @ (w * t))
        out: np.ndarray = design @ coef
        return out

    lin_b, lin_c = line(tb.epochs, tb.times_bjd, sig_b), line(tc.epochs, tc.times_bjd, sig_c)
    models = []
    for like, th, label, color in (
        (like2, theta2, "two planets", "#3b4fd8"),
        (like3, theta3, "three planets (b, c, d)", "#d8873b"),
    ):
        r = like.residuals(th)
        models.append(
            (label, color, tb.times_bjd - r[:nb] * sig_b, tc.times_bjd - r[nb:] * sig_c, r)
        )
    fig, axes = plt.subplots(
        2, 2, figsize=(12, 7), sharex="col", gridspec_kw={"height_ratios": [2.2, 1]}
    )
    for col, (tr, lin, s, title, sl) in enumerate(
        [
            (tb, lin_b, sig_b, "Kepler-396 b", slice(0, nb)),
            (tc, lin_c, sig_c, "Kepler-396 c", slice(nb, None)),
        ]
    ):
        ax, axr = axes[0, col], axes[1, col]
        ax.errorbar(tr.epochs, (tr.times_bjd - lin) * MIN, yerr=s * MIN, fmt="o", color="k", ms=3)
        for k, (label, color, mb, mc, r) in enumerate(models):
            m = mb if col == 0 else mc
            chi2 = float(np.sum(r[sl] ** 2))
            ax.plot(tr.epochs, (m - lin) * MIN, "-", color=color, label=f"{label} (χ² {chi2:.0f})")
            axr.plot(tr.epochs + 0.15 * (k - 0.5), r[sl], "o", color=color, ms=3.5)
        axr.axhline(0, color="k", lw=0.8)
        ax.set_title(title)
        ax.set_ylabel("O - C [min]")
        axr.set_ylabel("residual / sigma")
        axr.set_xlabel("epoch")
        ax.legend(fontsize=8)
    fig.suptitle("Kepler-396: two- vs three-planet fit of the Kepler transit times (quoted errors)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)


if __name__ == "__main__":
    main()
