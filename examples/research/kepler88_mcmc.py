"""Error bars for Kepler-88 c from MCMC on the exact timing likelihood.

examples/kepler88_likelihood.py showed that only the 2:1 family fits the 122
measured transit times (chi2 ~100). This script turns that best fit into a
proper measurement:

  1. re-refine the 2:1 fit at full precision (the saved parameters are
     rounded, and rounding alone moves chi2 by tens),
  2. run an ensemble MCMC (`ttvcompanion.inference.mcmc`) around it,
  3. report medians and 68% intervals, convergence diagnostics, and the
     comparison with the published values.

Run (after examples/kepler88_likelihood.py):
    uv run python examples/research/kepler88_mcmc.py \\
        --fits examples/data/kepler88_likelihood_conv_online.json \\
        --results examples/data/kepler88_mcmc.json --plot docs/images/kepler88_mcmc.png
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

TRANSITS = Path("examples/data/kepler88b.ecsv")
# NASA Exoplanet Archive default solution for Kepler-88 c (as in kepler88_results.json).
PUBLISHED = {"mass_c_earth": 214.1, "period_c_days": 22.26492, "ecc_c": 0.05724}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, default=Path("configs/kepler88.yaml"))
    ap.add_argument("--fits", type=Path, required=True, help="kepler88_likelihood.py results")
    ap.add_argument("--mode", default="2:1")
    ap.add_argument("--walkers", type=int, default=32)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--plot", type=Path, default=None)
    args = ap.parse_args()
    t_start = time.perf_counter()

    cfg = load_config(args.config)
    transits = load_transit_times(TRANSITS)
    stellar_mass = float(Table.read(TRANSITS, format="ascii.ecsv").meta["stellar_mass_msun"])
    prior = CompanionPrior(cfg.prior)
    names = prior.names
    bounds = prior.theta_bounds
    observer = ObservationModel(cfg.observation)
    like = TimingLikelihood(
        transits, names, stellar_mass, observer.t_start, make_simulator("ttvfast")
    )

    saved = json.loads(args.fits.read_text())["modes"][args.mode]["refined_params"]
    theta = np.array([saved[n] for n in names])
    chi2_saved = like.chi2(theta)
    for _ in range(3):  # a few rounds: each is a bounded local least-squares fit
        theta, chi2_fit = refine(like, theta, bounds.low, bounds.high, max_evals=300)
    print(f"start chi2 {chi2_saved:.1f} (rounded) -> {chi2_fit:.1f} (refined)")

    with Pool(args.workers) as pool:
        res = run_mcmc(
            like,
            theta,
            bounds,
            n_walkers=args.walkers,
            n_steps=args.steps,
            seed=0,
            pool=pool,
            progress=True,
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

    def q(v: np.ndarray) -> list[float]:
        return [round(float(x), 5) for x in np.percentile(v, [50, 16, 84])]

    best = int(np.argmin(res.chi2))
    results = {
        "mode": args.mode,
        "n_transits": len(transits),
        "start_chi2_rounded": round(chi2_saved, 1),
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
        "published": PUBLISHED,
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
            ("mass_c_earth", "Kepler-88 c mass [M⊕]", PUBLISHED["mass_c_earth"]),
            ("period_c_days", "Kepler-88 c period [d]", PUBLISHED["period_c_days"]),
            ("ecc_c", "Kepler-88 c eccentricity", PUBLISHED["ecc_c"]),
            ("mass_b_earth", "Kepler-88 b mass [M⊕]", None),
        ]
        fig, axes = plt.subplots(2, 2, figsize=(9, 6.5))
        for ax, (key, label, ref) in zip(axes.flat, panels, strict=True):
            v = derived[key]
            ax.hist(v, bins=60, color="#3b4fd8", alpha=0.8)
            med, lo, hi = np.percentile(v, [50, 16, 84])
            for x in (lo, med, hi):
                ax.axvline(x, color="k", lw=1, ls="-" if x == med else "--")
            if ref is not None:
                ax.axvline(ref, color="#c8641e", lw=2, label="published")
                ax.legend(fontsize=8)
            ax.set_xlabel(label)
            ax.set_yticks([])
        fig.suptitle(
            f"MCMC on {len(transits)} Kepler transit times ({args.mode}); "
            f"median ± 68% (black), published (orange)"
        )
        fig.tight_layout()
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot, dpi=130)


if __name__ == "__main__":
    main()
