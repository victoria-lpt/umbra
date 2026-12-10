"""Check the neural posterior for Kepler-88 against the exact timing likelihood.

For each model: draw NPE samples, compute the exact chi2 of each draw against
the 122 measured Kepler transit times, importance-reweight, and refine the best
draws of every resonance mode (2:1, 5:2, 3:1) with a local optimiser. If no
configuration in a mode fits the data, that mode is an artefact of the
approximate posterior, not a physical degeneracy.

Run (after examples/kepler88.py has written examples/data/kepler88b.ecsv):
    uv run python examples/kepler88_likelihood.py --model models/kepler88_conv/posterior.pt \\
        --results examples/data/kepler88_likelihood_conv.json \\
        --plot docs/images/conv/kepler88_modes.png
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from astropy.table import Table

from ttvcompanion.config import load_config
from ttvcompanion.data.store import load_transit_times
from ttvcompanion.inference.apply import encode_observation
from ttvcompanion.inference.likelihood import (
    RESONANCES,
    TimingLikelihood,
    chi2_many,
    importance_weights,
    mode_of,
    refine,
)
from ttvcompanion.inference.npe import TrainedPosterior
from ttvcompanion.simulation.features import pad_batch
from ttvcompanion.simulation.nbody import make_simulator
from ttvcompanion.simulation.observe import ObservationModel
from ttvcompanion.simulation.prior import CompanionPrior

TRANSITS = Path("examples/data/kepler88b.ecsv")
PUBLISHED_RATIO = 2.033


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, default=Path("configs/kepler88.yaml"))
    ap.add_argument("--model", type=Path, default=Path("models/kepler88_conv/posterior.pt"))
    ap.add_argument("--samples", type=int, default=20000)
    ap.add_argument("--starts", type=int, default=12, help="refinements per mode")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--plot", type=Path, default=None)
    args = ap.parse_args()
    t_start = time.perf_counter()

    cfg = load_config(args.config)
    transits = load_transit_times(TRANSITS)
    stellar_mass = float(Table.read(TRANSITS, format="ascii.ecsv").meta["stellar_mass_msun"])
    post = TrainedPosterior.load(args.model)
    rows, context, _ = encode_observation(transits, cfg, stellar_mass)
    x = pad_batch([rows], context[None, :], post.width)[0]
    samples = post.sample_dense(x, args.samples, seed=0)
    log_q = post.log_prob(samples, x)

    observer = ObservationModel(cfg.observation)
    like = TimingLikelihood(
        transits, post.theta_names, stellar_mass, observer.t_start, make_simulator("ttvfast")
    )
    chi2 = chi2_many(like, samples, n_workers=args.workers)
    bounds = CompanionPrior(cfg.prior).theta_bounds
    inside = np.all((samples >= bounds.low) & (samples <= bounds.high), axis=1)
    imp = importance_weights(chi2, log_q, inside)

    ratio = samples[:, post.theta_names.index("period_ratio")]
    labels = mode_of(ratio)
    n = len(transits)
    modes: dict[str, dict[str, object]] = {}
    best_fits: dict[str, np.ndarray] = {}
    mode_names = [*RESONANCES, "other"]
    # Local refinements of each mode's best draws, all in parallel.
    starts = {
        m: (lambda sel: sel[np.argsort(chi2[sel])][: args.starts])(np.flatnonzero(labels == m))
        for m in mode_names
    }
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            m: [pool.submit(refine, like, samples[i], bounds.low, bounds.high) for i in idx]
            for m, idx in starts.items()
        }
        refined_by_mode = {m: [f.result() for f in fs] for m, fs in futures.items()}
    for mode in mode_names:
        sel = np.flatnonzero(labels == mode)
        entry: dict[str, object] = {
            "npe_fraction": round(len(sel) / len(samples), 4),
            "reweighted_fraction": round(float(imp.weights[sel].sum()), 4),
        }
        if len(sel):
            order = sel[np.argsort(chi2[sel])]
            entry["best_sample_chi2"] = round(float(chi2[order[0]]), 1)
            theta_best, chi2_best = min(refined_by_mode[mode], key=lambda r: r[1])
            entry["refined_chi2_all_starts"] = sorted(round(c, 1) for _, c in refined_by_mode[mode])
            best_fits[mode] = theta_best
            entry["refined_chi2"] = round(chi2_best, 1)
            entry["refined_chi2_per_transit"] = round(chi2_best / n, 2)
            entry["refined_params"] = {
                k: round(float(v), 4) for k, v in zip(post.theta_names, theta_best, strict=True)
            }
        modes[mode] = entry

    w = imp.weights
    q = {}
    for name in ("log10_mass_c_earth", "period_ratio", "ecc_c"):
        v = samples[:, post.theta_names.index(name)]
        order = np.argsort(v)
        cdf = np.cumsum(w[order])
        q[name] = [round(float(v[order][np.searchsorted(cdf, p)]), 4) for p in (0.5, 0.16, 0.84)]
    results = {
        "model": str(args.model),
        "n_transits": n,
        "n_samples": len(samples),
        "finite_chi2_fraction": round(float(np.mean(np.isfinite(chi2))), 4),
        "median_sample_chi2": round(float(np.median(chi2[np.isfinite(chi2)])), 1),
        "ess": round(imp.ess, 2),
        "reweighted_median_16_84": q,
        "modes": modes,
        "published_period_ratio": PUBLISHED_RATIO,
        "seconds": round(time.perf_counter() - t_start, 1),
    }
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))

    if args.plot is not None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        eph = like.ephemeris
        oc = (transits.times_bjd - (eph.t0_bjd + transits.epochs * eph.period_days)) * 24
        fig, (ax, ax_r) = plt.subplots(
            2, 1, figsize=(9, 7), sharex=True, gridspec_kw={"height_ratios": [3, 2]}
        )
        days = transits.times_bjd - 2454900
        ax_r.axhline(0, color="k", lw=0.8)
        ax_r.fill_between(
            days,
            -transits.sigma_days * 1440,
            transits.sigma_days * 1440,
            color="0.85",
            label="timing error",
        )
        ax.errorbar(
            transits.times_bjd - 2454900,
            oc,
            yerr=transits.sigma_days * 24,
            fmt="o",
            ms=3,
            color="k",
            label="Kepler-88 b (measured)",
            zorder=3,
        )
        for mode, theta in best_fits.items():
            model = like.model_times(theta)
            resid = transits.times_bjd - model
            # Apply the same linear correction the chi2 uses, then show model O-C.
            wts = 1 / transits.sigma_days**2
            design = np.column_stack([np.ones(n), transits.epochs.astype(float)])
            coef = np.linalg.solve(design.T @ (design * wts[:, None]), design.T @ (wts * resid))
            model_oc = (
                model + design @ coef - (eph.t0_bjd + transits.epochs * eph.period_days)
            ) * 24
            chi = modes[mode]["refined_chi2"]
            ax.plot(days, model_oc, lw=1.5, label=f"best {mode}: χ²={chi}")
            ax_r.plot(days, (oc - model_oc) * 60, lw=1.2, label=mode)
        ax_r.set_ylim(-120, 120)
        ax_r.set_ylabel("data - model [min]")
        ax_r.set_xlabel("BJD - 2454900")
        ax_r.legend(fontsize=8, ncol=5)
        ax.set_ylabel("O - C [hours]")
        ax.set_title(f"Best fit in each period-ratio mode ({n} transits)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot, dpi=130)


if __name__ == "__main__":
    main()
