"""Kepler-88: fit the transit durations (TDVs) together with the transit times.

Design docs/design/tdv.md §4 (PR 3). Section 21 of the research log showed that
Kepler-88 b's Holczer TDVs vary (χ² 255 / 118) with about the amplitude the
timing solution predicts at impact parameter 0. This script asks the exact
likelihood:

  1. the timing-only best fit (`kepler88_mcmc.json`) with its TDVs predicted:
     χ²_tdv as a function of the mean impact parameter b̄ (nothing refitted),
  2. a joint refit of times and TDVs with b̄ free, from each local minimum,
  3. the TDV jitter, and a periodogram of the TDV residuals,
  4. χ²_tdv against m_c at a fixed b̄ (everything else at the joint best
     fit): which mass the TDVs alone would prefer,
  5. optionally (--steps > 0) an MCMC on times + TDVs, to compare with the
     timing-only MCMC.

The radius ratio is fixed at the KOI table value (koi_ror = 0.0386 for
K00142.01, NASA Exoplanet Archive cumulative table); its light-curve impact
parameter is koi_impact = 0.77 (+0.06 / -0.34).

Run:
    uv run python examples/research/kepler88_tdv.py --results examples/data/kepler88_tdv.json \\
        --plot docs/images/kepler88_tdv.png --steps 20000
"""

from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
from astropy.table import Table
from scipy.optimize import minimize_scalar

from ttvcompanion.config import load_config
from ttvcompanion.data.store import load_transit_times
from ttvcompanion.inference.likelihood import (
    TimingLikelihood,
    companion_periods,
    fit_jitter,
    refine,
    residual_fap,
    with_geometry,
)
from ttvcompanion.inference.mcmc import run_mcmc
from ttvcompanion.simulation.nbody import make_simulator
from ttvcompanion.simulation.observe import ObservationModel
from ttvcompanion.simulation.prior import CompanionPrior, PriorBounds

TRANSITS = Path("examples/data/kepler88b.ecsv")
RADIUS_RATIO = 0.0386  # koi_ror, K00142.01
LIGHT_CURVE_B = (0.77, 0.06, 0.34)  # koi_impact, +err, -err
# Chord S(b) is within 10% of a template stretch fit up to b̄ ≈ 0.75 (design §2);
# the fit is allowed higher so that the result shows where the data go.
B_MAX = 0.95


def r5(x: float) -> float:
    return round(float(x), 5)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, default=Path("configs/kepler88.yaml"))
    ap.add_argument("--start", type=Path, default=Path("examples/data/kepler88_mcmc.json"))
    ap.add_argument("--max-evals", type=int, default=300)
    ap.add_argument("--steps", type=int, default=0, help="MCMC steps (0 = skip)")
    ap.add_argument("--walkers", type=int, default=32)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--results", type=Path, default=Path("examples/data/kepler88_tdv.json"))
    ap.add_argument("--plot", type=Path, default=None)
    args = ap.parse_args()
    t0 = time.perf_counter()

    cfg = load_config(args.config)
    transits = load_transit_times(TRANSITS)
    stellar_mass = float(Table.read(TRANSITS, format="ascii.ecsv").meta["stellar_mass_msun"])
    prior = CompanionPrior(cfg.prior)
    t_ref = ObservationModel(cfg.observation).t_start
    sim = make_simulator("ttvfast")
    timing = TimingLikelihood(transits, prior.names, stellar_mass, t_ref, sim)
    names, low, high = with_geometry(
        prior.names,
        prior.theta_bounds.low,
        prior.theta_bounds.high,
        ("impact_b",),
        {"impact_b": (0.0, B_MAX)},
    )
    like = TimingLikelihood(
        transits, names, stellar_mass, t_ref, sim, durations=True, radius_ratio=RADIUS_RATIO
    )
    i_b, i_mc = names.index("impact_b"), names.index("log10_mass_c_earth")
    start = json.loads(args.start.read_text())
    theta_t = np.array([start["best_theta"][n] for n in prior.names])
    chi2_time_only = timing.chi2(theta_t)
    print(f"timing-only best fit: chi2 {chi2_time_only:.2f} ({timing.n_time} times)")

    # 1. TDVs predicted by the timing solution, as a function of b̄.
    grid_b = np.round(np.arange(0.0, B_MAX + 1e-9, 0.025), 3)
    scan = []
    for b in grid_b:
        p = like.chi2_parts(np.append(theta_t, b))
        scan.append({"impact_b": float(b), "chi2_tdv": round(p.tdv, 3)})
    chi2_flat = like.chi2_parts(np.append(theta_t, 0.0))  # for the null model below
    tdv = transits.tdv[like.tdv_mask_b]  # type: ignore[index]
    sig = transits.sigma_tdv[like.tdv_mask_b]  # type: ignore[index]
    w = 1 / sig**2
    chi2_null = float(np.sum(w * (tdv - np.sum(w * tdv) / np.sum(w)) ** 2))
    print(f"chi2_tdv about the weighted mean (no model): {chi2_null:.1f} / {like.n_tdv_b}")
    for row in scan[::4]:
        print(f"  b̄ {row['impact_b']:.3f}: chi2_tdv {row['chi2_tdv']:.1f}")
    chi2s = np.array([r["chi2_tdv"] for r in scan])
    padded = np.concatenate([[np.inf], chi2s, [np.inf]])
    minima = [i for i in range(len(chi2s)) if padded[i + 1] <= min(padded[i], padded[i + 2])]

    # 2. Joint refit from each local minimum of the scan.
    fits = []
    for i in minima:
        theta = np.append(theta_t, grid_b[i])
        theta[i_b] = np.clip(theta[i_b], 1e-4, B_MAX - 1e-4)
        chi2 = like.chi2(theta)
        for _ in range(3):
            theta, chi2 = refine(like, theta, low, high, max_evals=args.max_evals)
        p = like.chi2_parts(theta)
        fits.append((chi2, theta, p))
        print(
            f"refit from b̄ {grid_b[i]:.3f}: b̄ {theta[i_b]:.4f}, chi2_time {p.time:.2f}, "
            f"chi2_tdv {p.tdv:.2f}, m_c {10 ** theta[i_mc]:.2f}"
        )
    chi2_best, theta_best, parts = min(fits, key=lambda f: f[0])
    b_best = float(theta_best[i_b])

    # 3. TDV jitter and periodogram of the TDV residuals.
    r_tdv = like.residuals(theta_best)[like.tdv_slice]
    jit = fit_jitter(r_tdv * like.sigma_tdv, like.sigma_tdv)
    t_tdv = transits.times_bjd[like.tdv_mask_b]
    fap = residual_fap(t_tdv, r_tdv, timing.ephemeris.period_days)
    print(f"TDV jitter {jit:.4f}; residual FAP {fap:.3g}")

    # 4. TDVs alone vs m_c at fixed b̄ (everything else at the joint best fit).
    def tdv_mass_curve(b: float) -> dict[str, Any]:
        factors = np.linspace(0.1, 2.0, 20)  # TDV amplitude ~ m_c, so chi2 ~ parabola
        out = []
        for f in factors:
            th = theta_best.copy()
            th[i_b] = b
            th[i_mc] += np.log10(f)
            out.append(like.chi2_parts(th).tdv)
        c2 = np.array(out)
        # Not a parabola: with the other parameters held, a different m_c also
        # changes the matched orbit, so report the grid minimum only.
        return {
            "impact_b": round(b, 4),
            "factors": [round(float(f), 3) for f in factors],
            "chi2_tdv": [round(float(c), 3) for c in c2],
            "best_factor": r5(factors[int(np.argmin(c2))]),
        }

    mass_curves = [tdv_mass_curve(b_best), tdv_mass_curve(0.0)]
    for curve in mass_curves:
        print(
            f"TDVs alone at b̄ {curve['impact_b']}: chi2_tdv lowest at m_c x {curve['best_factor']}"
        )

    # What b̄ the TDVs need for exactly the timing mass (1-D, timing theta fixed).
    res_b = minimize_scalar(
        lambda b: like.chi2_parts(np.append(theta_t, b)).tdv,
        bounds=(0.0, B_MAX),
        method="bounded",
    )

    results: dict[str, Any] = {
        "target": "Kepler-88 b times + Holczer TDVs",
        "radius_ratio": RADIUS_RATIO,
        "light_curve_impact_b": LIGHT_CURVE_B,
        "n_times": timing.n_time,
        "n_tdv": like.n_tdv_b,
        "chi2_tdv_about_mean": round(chi2_null, 2),
        "timing_only": {
            "chi2_time": round(chi2_time_only, 3),
            "chi2_tdv_at_b0": round(chi2_flat.tdv, 3),
            "best_b_for_tdv": r5(res_b.x),
            "chi2_tdv_at_best_b": round(float(res_b.fun), 3),
            "scan": scan,
        },
        "joint": {
            "chi2": round(chi2_best, 3),
            "chi2_time": round(parts.time, 3),
            "chi2_tdv": round(parts.tdv, 3),
            "impact_b": r5(b_best),
            "mass_c_earth": r5(10 ** theta_best[i_mc]),
            "theta": dict(zip(names, map(float, theta_best), strict=True)),
            "starts": [
                {
                    "impact_b": r5(f[1][i_b]),
                    "chi2_time": round(f[2].time, 3),
                    "chi2_tdv": round(f[2].tdv, 3),
                }
                for f in fits
            ],
            "tdv_jitter": r5(jit),
            "tdv_residual_fap": float(f"{fap:.3g}"),
        },
        "tdv_only_mass": mass_curves,
    }

    # 5. MCMC on times + TDVs.
    if args.steps > 0:
        with Pool(args.workers) as pool:
            mc = run_mcmc(
                like,
                theta_best,
                PriorBounds(low=low, high=high),
                n_walkers=args.walkers,
                n_steps=args.steps,
                seed=0,
                pool=pool,
                progress=True,
            )
        th = mc.theta
        idx = {n: i for i, n in enumerate(names)}
        derived = {
            "mass_c_earth": 10 ** th[:, idx["log10_mass_c_earth"]],
            "mass_b_earth": 10 ** th[:, idx["log10_mass_b_earth"]],
            "period_ratio": th[:, idx["period_ratio"]],
            "ecc_c": th[:, idx["ecc_c"]],
            "ecc_b": th[:, idx["ecc_b"]],
            "impact_b": th[:, idx["impact_b"]],
            "period_c_days": companion_periods(like, th, n_workers=args.workers),
        }
        results["mcmc"] = {
            "walkers": args.walkers,
            "steps": mc.n_steps,
            "burn_in": mc.burn_in,
            "kept_samples": len(th),
            "acceptance": round(mc.acceptance, 3),
            "autocorr_steps": [round(float(t), 1) for t in mc.autocorr_steps],
            "converged_50_tau": mc.converged,
            "median_chi2": round(float(np.median(mc.chi2)), 2),
            "median_16_84": {
                k: [r5(x) for x in np.percentile(v, [50, 16, 84])] for k, v in derived.items()
            },
            "timing_only_median_16_84": start["median_16_84"],
        }
        print(json.dumps(results["mcmc"], indent=2))

    results["seconds"] = round(time.perf_counter() - t0, 1)
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps({k: v for k, v in results.items() if k != "timing_only"}, indent=2))

    if args.plot is not None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4), width_ratios=[2, 1])
        ax1.errorbar(t_tdv - 2454900, tdv, sig, fmt="o", ms=3, color="#555", label="Holczer TDV")
        dense = like.residuals(theta_best)[like.tdv_slice] * like.sigma_tdv
        model_best = tdv - dense
        order = np.argsort(t_tdv)
        ax1.plot(
            t_tdv[order] - 2454900,
            model_best[order],
            color="#3b4fd8",
            label=f"joint fit, b̄ = {b_best:.2f}",
        )
        th0 = np.append(theta_t, 0.0)
        model0 = tdv - like.residuals(th0)[like.tdv_slice] * like.sigma_tdv
        ax1.plot(
            t_tdv[order] - 2454900,
            model0[order],
            color="#c8641e",
            ls="--",
            label="timing fit, b̄ = 0",
        )
        ax1.set_xlabel("BJD - 2454900")
        ax1.set_ylabel("fractional duration change")
        ax1.legend(fontsize=8)
        ax2.plot(grid_b, chi2s, color="#3b4fd8")
        ax2.axhline(chi2_null, color="#999", ls=":", label="no TDV model")
        ax2.axvspan(
            LIGHT_CURVE_B[0] - LIGHT_CURVE_B[2],
            LIGHT_CURVE_B[0] + LIGHT_CURVE_B[1],
            color="#c8641e",
            alpha=0.15,
            label="light-curve b̄",
        )
        ax2.axvline(0.75, color="k", lw=0.8, ls="--")
        ax2.set_xlabel("mean impact parameter b̄")
        ax2.set_ylabel("χ²_tdv at the timing fit")
        ax2.legend(fontsize=8)
        fig.tight_layout()
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot, dpi=130)
        print(f"wrote {args.plot}")


if __name__ == "__main__":
    main()
