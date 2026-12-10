"""Nested sampling (dynesty) of the Kepler-396 joint two-planet fit.

The joint MCMC is slow to mix along the mass-eccentricity degeneracy and may
miss separate modes; nested sampling explores the whole prior and gives the
evidence. 8 free parameters (period_b_offset is held at the start point's
value: period matching in the likelihood makes the fit independent of it).

Prior: uniform over configs/benchmarks_wide_ecc.yaml bounds, except
  - period_ratio uniform in a narrow window [2.055, 2.062] (both planets
    transit, so the ratio is known to ~1e-3);
  - the companion's phase is sampled as its mean longitude
    lambda_c = mean_anomaly_c + omega_c, uniform within +-0.15 rad of the start
    point's (c's own transits pin it), with omega_c uniform in [0, 2 pi) and
    mean_anomaly_c = lambda_c - omega_c (mod 2 pi). The map
    (omega_c, lambda_c) -> (omega_c, mean_anomaly_c) has unit Jacobian, so this
    is still a uniform prior on (omega_c, mean_anomaly_c), restricted to a band.
logL = -chi2 / 2 (jitter included in the error bars); unstable or misaligned
systems get -1e300.

Needs the `nested` extra (dynesty): add `--extra nested` to `uv sync`.

Run (long; checkpoints to logs/, resume with --resume):
    uv run python examples/nested_joint.py \\
        --plot docs/images/benchmarks/kepler396_nested.png

Third planet: with a config that has a `third_planet` block (branch
feature/third-planet), d's five parameters are sampled too, uniform over their
bounds (13 free parameters). --start may then be a three-planet search result
(examples/kepler396_three_planet.py); its best fit gives c's mean longitude.

Smoke test:
    uv run python examples/nested_joint.py --nlive 40 --maxiter 200 \\
        --results /tmp/n.json --checkpoint /tmp/n.save
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import dynesty  # type: ignore[import-untyped]
import numpy as np
from astropy.table import Table

from ttvcompanion.config import load_config
from ttvcompanion.data.store import load_transit_times
from ttvcompanion.inference.likelihood import TimingLikelihood, companion_periods
from ttvcompanion.simulation.nbody import make_simulator
from ttvcompanion.simulation.observe import ObservationModel
from ttvcompanion.simulation.prior import DERIVED_NAMES, CompanionPrior

TWO_PI = 2 * np.pi
RATIO_WINDOW = (2.055, 2.062)
LAMBDA_HALF_WIDTH = 0.15

_LIKE: TimingLikelihood | None = None
_SETUP: dict[str, Any] = {}


def _init(like: TimingLikelihood, setup: dict[str, Any]) -> None:
    global _LIKE, _SETUP
    _LIKE, _SETUP = like, setup


def prior_transform(u: np.ndarray) -> np.ndarray:
    """Unit cube -> the 8 free parameters, in the order of _SETUP['free']."""
    s = _SETUP
    x: np.ndarray = s["low"] + u * (s["high"] - s["low"])
    i = s["free_idx"]
    # The slot of mean_anomaly_c holds lambda_c until here.
    x[i["mean_anomaly_c"]] = (x[i["mean_anomaly_c"]] - x[i["omega_c"]]) % TWO_PI
    return x


def full_theta(x: np.ndarray) -> np.ndarray:
    th = np.array(_SETUP["theta0"], dtype=np.float64)
    th[_SETUP["free_mask"]] = x
    return th


def loglike(x: np.ndarray) -> float:
    assert _LIKE is not None
    chi2 = _LIKE.chi2(full_theta(x))
    return -0.5 * chi2 if np.isfinite(chi2) else -1e300


def count_modes(v: np.ndarray, bins: int = 40, frac: float = 0.1) -> int:
    """Peaks of a smoothed histogram higher than `frac` of the tallest."""
    h, _ = np.histogram(v, bins=bins)
    h = np.convolve(h, np.ones(3) / 3, mode="same")
    peaks = [
        k
        for k in range(len(h))
        if h[k] >= frac * h.max()
        and (k == 0 or h[k] > h[k - 1])
        and (k == len(h) - 1 or h[k] >= h[k + 1])
    ]
    return len(peaks)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, default=Path("configs/benchmarks_wide_ecc.yaml"))
    ap.add_argument("--transits", type=Path, default=Path("examples/data/kepler396b.ecsv"))
    ap.add_argument("--companion", type=Path, default=Path("examples/data/kepler396c.ecsv"))
    ap.add_argument("--start", type=Path, default=Path("examples/data/kepler396_joint_jitter.json"))
    ap.add_argument("--jitter-minutes", type=float, default=None, help="default: the start's")
    ap.add_argument("--nlive", type=int, default=500)
    ap.add_argument("--dlogz", type=float, default=0.5)
    ap.add_argument("--maxiter", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--checkpoint", type=Path, default=Path("logs/nested_joint_396.save"))
    ap.add_argument("--resume", action="store_true", help="continue from --checkpoint")
    ap.add_argument("--results", type=Path, default=Path("examples/data/kepler396_nested.json"))
    ap.add_argument("--plot", type=Path, default=None)
    args = ap.parse_args()
    t0 = time.perf_counter()

    cfg = load_config(args.config)
    transits = load_transit_times(args.transits)
    meta = Table.read(args.transits, format="ascii.ecsv").meta
    prior = CompanionPrior(cfg.prior)
    names = prior.names
    start = json.loads(args.start.read_text())
    jitter_min = (
        args.jitter_minutes
        if args.jitter_minutes is not None
        else float(start.get("jitter_minutes") or 0.0)
    )
    # A joint-fit report has "theta"; a three-planet search has "three_planet_best".
    start_theta = start["theta"] if "theta" in start else start["three_planet_best"]["theta"]
    like = TimingLikelihood(
        transits,
        names,
        float(meta["stellar_mass_msun"]),
        ObservationModel(cfg.observation).t_start,
        make_simulator("ttvfast"),
        jitter_days=jitter_min / 1440.0,
        companion=load_transit_times(args.companion),
    )
    bounds = prior.theta_bounds
    bounds_lh = (bounds.low, bounds.high)
    theta0 = np.clip(
        np.array(
            [
                start_theta.get(n, 0.5 * (lo + hi))
                for n, lo, hi in zip(names, *bounds_lh, strict=True)
            ]
        ),
        bounds.low + 1e-9,
        bounds.high - 1e-9,
    )
    free = [n for n in names if n not in DERIVED_NAMES]
    free_mask = np.array([n not in DERIVED_NAMES for n in names])
    fi = {n: k for k, n in enumerate(free)}
    low, high = bounds.low[free_mask].copy(), bounds.high[free_mask].copy()
    low[fi["period_ratio"]], high[fi["period_ratio"]] = RATIO_WINDOW
    lambda0 = float(start_theta["mean_anomaly_c"] + start_theta["omega_c"])
    low[fi["mean_anomaly_c"]] = lambda0 - LAMBDA_HALF_WIDTH
    high[fi["mean_anomaly_c"]] = lambda0 + LAMBDA_HALF_WIDTH
    setup = {
        "low": low,
        "high": high,
        "free_idx": fi,
        "free_mask": free_mask,
        "theta0": theta0,
    }
    _init(like, setup)
    chi2_start = like.chi2(theta0)
    print(f"start chi2 {chi2_start:.2f}, lambda_c {lambda0:.4f}, {len(free)} free", flush=True)

    with Pool(args.workers, initializer=_init, initargs=(like, setup)) as pool:
        if args.resume:
            sampler = dynesty.NestedSampler.restore(str(args.checkpoint), pool=pool)
            sampler.run_nested(resume=True, dlogz=args.dlogz, checkpoint_file=str(args.checkpoint))
        else:
            args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            sampler = dynesty.NestedSampler(
                loglike,
                prior_transform,
                len(free),
                nlive=args.nlive,
                bound="multi",
                sample="rslice",
                pool=pool,
                queue_size=args.workers,
                rstate=np.random.default_rng(args.seed),
            )
            sampler.run_nested(
                dlogz=args.dlogz,
                maxiter=args.maxiter,
                checkpoint_file=str(args.checkpoint),
                print_progress=False,
            )
        res = sampler.results
        samples = res.samples_equal(rstate=np.random.default_rng(args.seed + 1))
        th_all = np.tile(theta0, (len(samples), 1))
        th_all[:, free_mask] = samples
        n_pc = min(len(th_all), 2000)
        pick = np.random.default_rng(args.seed + 2).choice(len(th_all), n_pc, replace=False)
        period_c = companion_periods(like, th_all[pick], n_workers=args.workers)

    s = {n: samples[:, k] for n, k in fi.items()}
    derived = {
        "mass_b_earth": 10 ** s["log10_mass_b_earth"],
        "mass_c_earth": 10 ** s["log10_mass_c_earth"],
        "ecc_b": s["ecc_b"],
        "ecc_c": s["ecc_c"],
        "period_ratio": s["period_ratio"],
        "period_c_days": period_c,
    }
    if "log10_mass_d_earth" in s:
        derived["mass_d_earth"] = 10 ** s["log10_mass_d_earth"]
        derived["ecc_d"] = s["ecc_d"]
        # Approximate: d's osculating period from P_d / P_b and b's mean period.
        derived["period_d_days"] = s["period_ratio_d"] * like.ephemeris.period_days

    def q(v: np.ndarray) -> list[float]:
        return [round(float(x), 5) for x in np.percentile(v, [50, 16, 84, 2.5, 97.5])]

    best = int(np.argmax(res.logl))
    bound_last: Any = getattr(sampler, "bound", None)
    if isinstance(bound_last, list):
        bound_last = bound_last[-1] if bound_last else None
    results = {
        "target": "Kepler-396 (joint b + c)",
        "config": str(args.config),
        "jitter_minutes": jitter_min,
        "start_chi2": round(chi2_start, 3),
        "prior": {
            "period_ratio": list(RATIO_WINDOW),
            "lambda_c": [
                round(lambda0 - LAMBDA_HALF_WIDTH, 5),
                round(lambda0 + LAMBDA_HALF_WIDTH, 5),
            ],
            "other": "uniform over config bounds; omega_c uniform, "
            "mean_anomaly_c = lambda_c - omega_c",
        },
        "nlive": args.nlive,
        "dlogz": args.dlogz,
        "logz": round(float(res.logz[-1]), 3),
        "logz_err": round(float(res.logzerr[-1]), 3),
        "information_nats": round(float(res.information[-1]), 3),
        "iterations": int(res.niter),
        "likelihood_evals": int(np.sum(res.ncall)),
        "best_chi2": round(float(-2 * res.logl[best]), 3),
        "best_theta": {n: float(v) for n, v in zip(free, res.samples[best], strict=True)},
        "posterior_samples": len(samples),
        "median_16_84_2p5_97p5": {k: q(v) for k, v in derived.items()},
        "modes": {
            "final_bound_ellipsoids": int(getattr(bound_last, "nells", 1) or 1),
            "log10_mass_b_peaks": count_modes(s["log10_mass_b_earth"]),
            "log10_mass_c_peaks": count_modes(s["log10_mass_c_earth"]),
            "ecc_b_peaks": count_modes(s["ecc_b"]),
            **(
                {"period_ratio_d_peaks": count_modes(s["period_ratio_d"])}
                if "period_ratio_d" in s
                else {}
            ),
        },
        "published_xie2014": {"mass_b_earth": 75.5, "mass_c_earth": 17.9},
        "seconds": round(time.perf_counter() - t0, 1),
    }
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))

    if args.plot is not None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        keys = [
            ("log10_mass_b_earth", "log10 m_b [M⊕]", np.log10(75.5)),
            ("log10_mass_c_earth", "log10 m_c [M⊕]", np.log10(17.9)),
            ("ecc_b", "ecc_b", None),
            ("ecc_c", "ecc_c", None),
        ]
        if "log10_mass_d_earth" in s:
            keys += [
                ("log10_mass_d_earth", "log10 m_d [M⊕]", None),
                ("period_ratio_d", "P_d / P_b", None),
            ]
        k = len(keys)
        lims: dict[str, tuple[float, float]] = {}
        for key, _, pub in keys:
            vals = np.append(s[key], [] if pub is None else [pub])
            pad = 0.05 * (vals.max() - vals.min()) + 1e-3
            lims[key] = (float(vals.min() - pad), float(vals.max() + pad))
        fig, axes = plt.subplots(k, k, figsize=(2 * k + 1, 2 * k + 1))
        for r, (ky, ly, py) in enumerate(keys):
            for c, (kx, lx, px) in enumerate(keys):
                ax = axes[r, c]
                if c > r:
                    ax.axis("off")
                    continue
                if r == c:
                    ax.hist(s[kx], bins=50, range=lims[kx], color="#3b4fd8", alpha=0.8)
                    if px is not None:
                        ax.axvline(px, color="#d83b3b", lw=1.2)
                    ax.set_yticks([])
                else:
                    ax.hist2d(s[kx], s[ky], bins=50, range=[lims[kx], lims[ky]], cmap="Blues")
                    if px is not None and py is not None:
                        ax.plot(px, py, "*", color="#d83b3b", ms=10)
                ax.set_xlim(lims[kx])
                if r != c:
                    ax.set_ylim(lims[ky])
                if r == k - 1:
                    ax.set_xlabel(lx)
                else:
                    ax.set_xticklabels([])
                if c == 0 and r > 0:
                    ax.set_ylabel(ly)
                elif c > 0:
                    ax.set_yticklabels([])
        fig.suptitle(
            f"Kepler-396 joint fit, nested sampling: logZ {results['logz']:.1f}; "
            "red = Xie 2014 masses"
        )
        fig.tight_layout()
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot, dpi=130)


if __name__ == "__main__":
    main()
