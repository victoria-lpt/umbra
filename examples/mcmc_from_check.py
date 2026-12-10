"""MCMC error bars for any star, starting from an `ttvcompanion infer --report` file.

`ttvcompanion infer` (with the physics check) ends with the best-fitting parameters
of the winning period-ratio family. This script re-refines that point and runs
the ensemble MCMC of `ttvcompanion.inference.mcmc` around it, reporting medians and
68% intervals for the companion. It is the general version of
examples/research/kepler88_mcmc.py and is used for the benchmark systems.

Run:
    uv run python examples/mcmc_from_check.py \\
        --config configs/benchmarks.yaml \\
        --transits examples/data/kepler396b.ecsv \\
        --check examples/data/kepler396_infer_check.json \\
        --results examples/data/kepler396_mcmc.json \\
        --plot docs/images/benchmarks/kepler396_mcmc.png

Three planets: pass a kepler396_three_planet.py results file as --check (its
"three_planet_best" is the start) and a config with a third_planet block.

Joint fit (both planets transit): pass the companion's times and a
`--companion-times` report as the start. The error bars get the report's
jitter unless --jitter-minutes overrides it:

    uv run python examples/mcmc_from_check.py \\
        --config configs/benchmarks.yaml \\
        --transits examples/data/kepler396b.ecsv \\
        --companion examples/data/kepler396c.ecsv \\
        --check examples/data/kepler396_joint_jitter.json \\
        --results examples/data/kepler396_joint_mcmc.json \\
        --plot docs/images/benchmarks/kepler396_joint_mcmc.png
"""

from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from astropy.table import Table

from ttvcompanion.config import load_config
from ttvcompanion.data.store import load_transit_times
from ttvcompanion.inference.likelihood import TimingLikelihood, companion_periods, refine
from ttvcompanion.inference.mcmc import run_mcmc
from ttvcompanion.simulation.nbody import make_simulator
from ttvcompanion.simulation.observe import ObservationModel
from ttvcompanion.simulation.prior import CompanionPrior


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--transits", type=Path, required=True)
    ap.add_argument("--check", type=Path, required=True, help="ttvcompanion infer --report JSON")
    ap.add_argument("--family", default=None, help="default: the check's best family")
    ap.add_argument("--companion", type=Path, default=None, help="companion's transit times")
    ap.add_argument("--jitter-minutes", type=float, default=None, help="default: the report's")
    ap.add_argument("--walkers", type=int, default=32)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--plot", type=Path, default=None)
    args = ap.parse_args()
    t_start = time.perf_counter()

    cfg = load_config(args.config)
    transits = load_transit_times(args.transits)
    meta = Table.read(args.transits, format="ascii.ecsv").meta
    stellar_mass = float(meta["stellar_mass_msun"])
    prior = CompanionPrior(cfg.prior)
    names = prior.names
    bounds = prior.theta_bounds
    observer = ObservationModel(cfg.observation)
    companion = load_transit_times(args.companion) if args.companion else None
    check = json.loads(args.check.read_text())
    jitter_min = (
        args.jitter_minutes
        if args.jitter_minutes is not None
        else float(check.get("jitter_minutes") or 0.0)
    )
    like = TimingLikelihood(
        transits,
        names,
        stellar_mass,
        observer.t_start,
        make_simulator("ttvfast"),
        jitter_days=jitter_min / 1440.0,
        companion=companion,
    )

    if "families" in check:
        family = args.family or check["best_family"]
        start = next(f for f in check["families"] if f["name"] == family)["theta"]
    elif "three_planet_best" in check:  # examples/kepler396_three_planet.py
        family = "three_planet"
        start = check["three_planet_best"]["theta"]
    else:  # joint-fit report: a single best fit
        family = "joint"
        start = check["theta"]
    theta = np.clip(np.array([start[n] for n in names]), bounds.low + 1e-9, bounds.high - 1e-9)
    chi2_start = like.chi2(theta)
    chi2_fit = chi2_start
    for _ in range(3):
        theta, chi2_fit = refine(like, theta, bounds.low, bounds.high, max_evals=300)
    print(f"start chi2 {chi2_start:.1f} -> {chi2_fit:.1f} (refined)")

    with Pool(args.workers) as pool:
        res = run_mcmc(
            like,
            theta,
            bounds,
            n_walkers=args.walkers,
            n_steps=args.steps,
            seed=0,
            pool=pool,
            progress=False,
        )

    idx = {n: i for i, n in enumerate(names)}
    th = res.theta
    derived = {
        "mass_c_earth": 10 ** th[:, idx["log10_mass_c_earth"]],
        "mass_b_earth": 10 ** th[:, idx["log10_mass_b_earth"]],
        "period_ratio": th[:, idx["period_ratio"]],
        "ecc_c": th[:, idx["ecc_c"]],
        "ecc_b": th[:, idx["ecc_b"]],
        # Osculating Jacobi period at the reference time, as simulated (see
        # examples/research/kepler88_period_definitions.py for why not ratio * mean P_b).
        "period_c_days": companion_periods(like, th, n_workers=os.cpu_count() or 1),
    }
    if "log10_mass_d_earth" in idx:
        derived["mass_d_earth"] = 10 ** th[:, idx["log10_mass_d_earth"]]
        derived["ecc_d"] = th[:, idx["ecc_d"]]
        # Approximate: d's osculating period from P_d / P_b and b's mean period.
        derived["period_d_days"] = th[:, idx["period_ratio_d"]] * like.ephemeris.period_days

    def q(v: np.ndarray) -> list[float]:
        return [round(float(x), 5) for x in np.percentile(v, [50, 16, 84])]

    best = int(np.argmin(res.chi2))
    results = {
        "target": str(meta.get("target", args.transits.stem)),
        "family": family,
        "check_verdict": check.get("verdict", "fits" if check.get("fits") else "poor fit"),
        "n_transits": len(transits),
        "n_transits_companion": 0 if companion is None else len(companion),
        "jitter_minutes": jitter_min,
        "start_chi2": round(chi2_start, 1),
        "start_chi2_refined": round(chi2_fit, 1),
        "best_chi2": round(float(res.chi2[best]), 1),
        "median_chi2": round(float(np.median(res.chi2)), 1),
        "walkers": args.walkers,
        "steps": res.n_steps,
        "burn_in": res.burn_in,
        "thin": res.thin,
        "kept_samples": len(th),
        "acceptance": round(res.acceptance, 3),
        "autocorr_steps": [round(float(t), 1) for t in res.autocorr_steps],
        "converged_50_tau": res.converged,
        "median_16_84": {k: q(v) for k, v in derived.items()},
        "theta_median_16_84": {n: q(th[:, i]) for i, n in enumerate(names)},
        "best_theta": {n: float(v) for n, v in zip(names, th[best], strict=True)},
        "seconds": round(time.perf_counter() - t_start, 1),
    }
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))

    if args.plot is not None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        panels = [
            ("mass_c_earth", "companion mass [M⊕]"),
            ("period_c_days", "companion period [d]"),
            ("ecc_c", "companion eccentricity"),
            ("mass_b_earth", "transiting planet mass [M⊕]"),
        ]
        if "mass_d_earth" in derived:
            panels += [
                ("mass_d_earth", "third planet mass [M⊕]"),
                ("period_d_days", "third planet period [d]"),
            ]
        rows = len(panels) // 2
        fig, axes = plt.subplots(rows, 2, figsize=(9, 3.25 * rows))
        for ax, (key, label) in zip(axes.flat, panels, strict=True):
            v = derived[key]
            ax.hist(v, bins=60, color="#3b4fd8", alpha=0.8)
            med, lo, hi = np.percentile(v, [50, 16, 84])
            for x in (lo, med, hi):
                ax.axvline(x, color="k", lw=1, ls="-" if x == med else "--")
            ax.set_xlabel(label)
            ax.set_yticks([])
        fig.suptitle(
            f"{results['target']}: MCMC on {len(like.sigma_all)} transit times ({family}); "
            "median ± 68%"
        )
        fig.tight_layout()
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot, dpi=130)


if __name__ == "__main__":
    main()
