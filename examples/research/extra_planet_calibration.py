"""Calibrate the "another planet is likely" warning of the physics check.

The check fits two planets. When a system has a third, the best two-planet fit
leaves a periodic pattern in the residuals that inflating the error bars cannot
remove; `ttvcompanion.inference.check.unmodelled_signal` measures it as a false-alarm
probability (FAP), and `judge_extra_planet` turns it into none / possible /
likely. This script picks and checks those thresholds:

  sims  the simulated catalog of section 18 (same templates, seeds and
        injections: two planets, so every warning is a false alarm), plus
        three-planet injections (a planet d exterior to c, never modelled by
        the check) to see how often a real third planet is caught;
  real  real systems: Kepler-88 (must not warn), Kepler-396 with Kepler and
        Kepler + TESS times (must warn), Kepler-51 and a few catalog KOIs;
  summary  false-alarm rate and detection rate per threshold and S/N bin.

The check runs as `ttvcompanion infer` does by default (no jitter); real systems are
also run with `--jitter`.
Each record also stores the best fit's residuals (`fit`), so the statistic can
be re-tuned without refitting; the committed results files leave them out.

Run (about 2-3 h on 16 cores for the simulations):
    uv run python examples/research/extra_planet_calibration.py sims --models models \\
        --results examples/data/catalog/extra_planet_sims.json
    uv run python examples/research/extra_planet_calibration.py real --models models \\
        --results examples/data/extra_planet_real.json
    uv run python examples/research/extra_planet_calibration.py summary \\
        --results examples/data/catalog/extra_planet_sims.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from astropy.table import Table

from ttvcompanion.config import load_config
from ttvcompanion.data.store import load_transit_times
from ttvcompanion.inference.apply import encode_observation
from ttvcompanion.inference.check import (
    EXTRA_FAP_LIKELY,
    EXTRA_FAP_POSSIBLE,
    best_family,
    joint_physics_check,
    physics_check,
)
from ttvcompanion.inference.likelihood import TimingLikelihood, linear_marginal_residuals
from ttvcompanion.inference.npe import TrainedPosterior
from ttvcompanion.simulation.nbody import UnstableSystemError, make_simulator
from ttvcompanion.simulation.observe import ObservationModel
from ttvcompanion.simulation.prior import D_NAMES, DERIVED_NAMES, CompanionPrior

CAT = Path("examples/data/catalog")
DATA = Path("examples/data")
SNR_BINS = ((0.0, 3.0), (3.0, 10.0), (10.0, 30.0), (30.0, np.inf))
TWO_PI = 2 * np.pi
# Planet d of the three-planet injections: exterior to c, up to ~100 M_earth.
D_LOG10_MASS = (-0.5, 2.0)
D_OVER_C = (1.3, 3.0)  # P_d / P_c
D_ECC = (0.0, 0.2)


def _snr(epochs: np.ndarray, dt: np.ndarray, sigma: np.ndarray) -> float:
    """sqrt(chi2) of a timing signal after removing a weighted line."""
    return float(np.sqrt(np.sum(linear_marginal_residuals(epochs, dt - dt[0], sigma) ** 2)))


def _inject2(
    like: TimingLikelihood, prior: CompanionPrior, names: tuple[str, ...], rng: np.random.Generator
) -> tuple[dict[str, float], np.ndarray]:
    """Same draw as examples/research/sim_catalog.py (so the null set matches section 18)."""
    for _ in range(100):
        sampled, _ = prior.sample(rng)
        truth = dict(zip(prior.sampled_names, map(float, sampled), strict=True))
        truth["period_b_offset"] = 0.0
        try:
            return truth, like.model_times(np.array([truth[n] for n in names]))
        except UnstableSystemError:
            continue
    raise RuntimeError("no stable draw in 100 tries")


def _inject3(
    like2: TimingLikelihood,
    like3: TimingLikelihood,
    prior: CompanionPrior,
    names: tuple[str, ...],
    names3: tuple[str, ...],
    rng: np.random.Generator,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Companion c from the prior plus a planet d exterior to it; also c-only times."""
    for _ in range(200):
        truth, clean2 = _inject2(like2, prior, names, rng)
        truth["log10_mass_d_earth"] = float(rng.uniform(*D_LOG10_MASS))
        truth["period_ratio_d"] = float(truth["period_ratio"] * rng.uniform(*D_OVER_C))
        truth["ecc_d"] = float(rng.uniform(*D_ECC))
        truth["omega_d"] = float(rng.uniform(0, TWO_PI))
        truth["mean_anomaly_d"] = float(rng.uniform(0, TWO_PI))
        try:
            clean3 = like3.model_times(np.array([truth[n] for n in names3]))
        except UnstableSystemError:
            continue
        if np.all(np.isfinite(clean3)):
            return truth, clean3, clean2
    raise RuntimeError("no stable three-planet draw in 200 tries")


def _resid(like: TimingLikelihood, theta: np.ndarray) -> dict[str, Any]:
    """Residuals of a fit, so the warning's statistic can be re-tuned without refitting."""
    r = like.residuals(theta) * like.sigma_all * 1440.0
    sig = like.quoted_sigma_all * 1440.0
    n_b = len(like.transits)
    out = {
        "period": like.ephemeris.period_days,
        "t": np.round(like.transits.times_bjd - 2454900.0, 4).tolist(),
        "resid_min": np.round(r[:n_b], 4).tolist(),
        "sigma_min": np.round(sig[:n_b], 4).tolist(),
    }
    if like.companion is not None and like.companion_ephemeris is not None:
        out["c"] = {
            "period": like.companion_ephemeris.period_days,
            "t": np.round(like.companion.times_bjd - 2454900.0, 4).tolist(),
            "resid_min": np.round(r[n_b:], 4).tolist(),
            "sigma_min": np.round(sig[n_b:], 4).tolist(),
        }
    return out


def _record(res: Any) -> dict[str, Any]:
    best = best_family(res)
    return {
        "verdict": res.verdict.value,
        "best_family": res.best,
        "chi2": round(float(best.chi2), 2),
        "dof": res.dof,
        "p_value": float(res.p_value),
        "residual_fap": res.residual_fap,
        "extra_planet": res.extra_planet.value,
        "extra_planet_fap": res.extra_planet_fap,
        "extra_jitter_minutes": round(res.extra_jitter_minutes, 3),
    }


def run_sims(args: argparse.Namespace) -> None:
    cfg = load_config(Path("configs/catalog_10_30.yaml"))
    post = TrainedPosterior.load(args.models / "catalog_10_30/posterior.pt")
    names = post.theta_names
    core = tuple(n for n in names if n not in DERIVED_NAMES)
    names3 = (*core, *D_NAMES, *DERIVED_NAMES)
    prior = CompanionPrior(cfg.prior)
    t_start = ObservationModel(cfg.observation).t_start
    sim = make_simulator("ttvfast")
    targets = Table.read(CAT / "targets.ecsv")
    out: dict[str, Any] = {"model": "models/catalog_10_30/posterior.pt", "injections": []}
    if args.results.exists():  # resume
        out = json.loads(args.results.read_text())
    done = {(r["kind"], r["koi"], r["k"]) for r in out["injections"]}
    workers = os.cpu_count() or 1
    plan = [("two", k) for k in range(args.per_koi)] + [("three", k) for k in range(args.per_koi_3)]
    for kind, k in plan:
        for row in targets:
            koi = str(row["koi"])
            if (kind, koi, k) in done:
                continue
            t0 = time.time()
            real = load_transit_times(CAT / f"koi{koi}.ecsv")
            m_star = float(row["stellar_mass_msun"])
            like = TimingLikelihood(real, names, m_star, t_start, sim)
            snr_d = None
            if kind == "two":
                rng = np.random.default_rng([args.seed, int(float(koi) * 100), k])
                truth, clean = _inject2(like, prior, names, rng)
            else:
                rng = np.random.default_rng([args.seed, int(float(koi) * 100), k, 3])
                like3 = TimingLikelihood(real, names3, m_star, t_start, sim)
                truth, clean, clean2 = _inject3(like, like3, prior, names, names3, rng)
                snr_d = round(_snr(real.epochs, clean - clean2, real.sigma_days), 2)
            snr = round(_snr(real.epochs, clean, real.sigma_days), 2)
            fake = replace(real, times_bjd=clean + rng.normal(0.0, real.sigma_days))
            rows, ctx, _ = encode_observation(fake, cfg, m_star)
            samples = post.sample(rows, ctx, n=args.n, seed=k)
            res = physics_check(fake, names, m_star, cfg, samples, workers=workers)
            rec = {"kind": kind, "koi": koi, "k": k, "truth": truth, "snr": snr, "snr_d": snr_d}
            rec |= _record(res)
            theta = best_family(res).theta
            assert theta is not None
            rec["fit"] = _resid(TimingLikelihood(fake, names, m_star, t_start, sim), theta)
            rec["seconds"] = round(time.time() - t0, 1)
            out["injections"].append(rec)
            args.results.write_text(json.dumps(out, indent=1) + "\n")
            fap = rec["extra_planet_fap"]
            print(
                f"{kind:5s} KOI {koi:8s} #{k}: S/N {snr:8.1f}"
                + (f" (d {snr_d:7.1f})" if snr_d is not None else " " * 12)
                + f" -> {rec['verdict']:9s} chi2 {rec['chi2']:9.1f}/{rec['dof']:3d}"
                f" extra FAP {fap:8.1e} {rec['extra_planet']:8s} ({rec['seconds']:.0f} s)",
                flush=True,
            )


# name, config, model dir, b times, companion times (joint fit) or None
REAL: tuple[tuple[str, str, str, str, str | None], ...] = (
    ("Kepler-88 b", "kepler88", "kepler88_conv_online", "kepler88b.ecsv", None),
    ("Kepler-396 b (Kepler)", "benchmarks", "benchmarks", "kepler396b.ecsv", None),
    (
        "Kepler-396 b (Kepler + TESS)",
        "benchmarks",
        "benchmarks",
        "kepler396b_kepler_tess.ecsv",
        None,
    ),
    ("Kepler-396 b + c (Kepler)", "benchmarks", "benchmarks", "kepler396b.ecsv", "kepler396c.ecsv"),
    (
        "Kepler-396 b + c (Kepler + TESS)",
        "benchmarks",
        "benchmarks",
        "kepler396b_kepler_tess.ecsv",
        "kepler396c_kepler_tess.ecsv",
    ),
    ("Kepler-51 b", "benchmarks", "benchmarks", "kepler51b.ecsv", None),
)
# Section 16 KOIs: confirmed or close-match ones, multi-planet systems and the one poor fit.
CATALOG_KOIS = {
    "142.01": "Kepler-88 b",
    "806.03": "Kepler-30 b",
    "377.01": "Kepler-9 b",
    "520.01": "Kepler-176 c",
    "1215.01": "Kepler-277 b",
    "152.02": "Kepler-79 c",
    "884.02": "Kepler-247 d",
    "157.01": "Kepler-11 c",
    "250.01": "Kepler-26 b",
    "1576.02": "Kepler-307 c",
}


def run_real(args: argparse.Namespace) -> None:
    targets = {str(r["koi"]): r for r in Table.read(CAT / "targets.ecsv")}
    systems = list(REAL) + [
        (f"KOI-{k} ({p})", "catalog_10_30", "catalog_10_30", f"catalog/koi{k}.ecsv", None)
        for k, p in CATALOG_KOIS.items()
    ]
    out: dict[str, Any] = {"systems": []}
    if args.results.exists():
        out = json.loads(args.results.read_text())
    done = {(r["name"], r["jitter"]) for r in out["systems"]}
    workers = os.cpu_count() or 1
    for name, conf, model, times, comp in systems:
        for jitter in (False, True):
            if (name, jitter) in done or (args.only and not any(o in name for o in args.only)):
                continue
            t0 = time.time()
            cfg = load_config(Path(f"configs/{conf}.yaml"))
            post = TrainedPosterior.load(args.models / model / "posterior.pt")
            tt = load_transit_times(DATA / times)
            koi = times.removeprefix("catalog/koi").removesuffix(".ecsv")
            m_star = (
                float(targets[koi]["stellar_mass_msun"])
                if koi in targets
                else float(Table.read(DATA / times, format="ascii.ecsv").meta["stellar_mass_msun"])
            )
            rows, ctx, _ = encode_observation(tt, cfg, m_star)
            samples = post.sample(rows, ctx, n=args.n, seed=0)
            rec: dict[str, Any] = {"name": name, "jitter": jitter, "n_transits": len(tt)}
            if comp is None:
                res = physics_check(
                    tt, post.theta_names, m_star, cfg, samples, workers=workers, jitter=jitter
                )
                rec |= _record(res)
                theta = best_family(res).theta
            else:
                c = load_transit_times(DATA / comp)
                j = joint_physics_check(
                    tt, c, post.theta_names, m_star, cfg, samples, workers=workers, jitter=jitter
                )
                rec |= {
                    "verdict": "fits" if j.fits else "poor fit",
                    "chi2": round(j.chi2, 2),
                    "dof": j.dof,
                    "p_value": j.p_value,
                    "n_transits_c": j.n_c,
                    "extra_planet": j.extra_planet.value,
                    "extra_planet_fap": j.extra_planet_fap,
                    "jitter_minutes": round(j.jitter_minutes, 3),
                }
                theta = j.theta
            like = TimingLikelihood(
                tt,
                post.theta_names,
                m_star,
                ObservationModel(cfg.observation).t_start,
                make_simulator(cfg.simulation.backend),
                companion=None if comp is None else load_transit_times(DATA / comp),
            )
            assert theta is not None
            rec["fit"] = _resid(like, np.asarray(theta))
            rec["seconds"] = round(time.time() - t0, 1)
            out["systems"].append(rec)
            args.results.write_text(json.dumps(out, indent=1) + "\n")
            print(
                f"{name:34s} jitter={jitter!s:5s} {rec['verdict']:9s} chi2 {rec['chi2']:9.1f}/"
                f"{rec['dof']:3d} extra FAP {rec['extra_planet_fap']:8.1e} "
                f"-> {rec['extra_planet']} ({rec['seconds']:.0f} s)",
                flush=True,
            )


def _level(fap: float | None, likely: float, possible: float) -> str:
    if fap is None:
        return "none"
    return "likely" if fap < likely else "possible" if fap < possible else "none"


def summary(path: Path, likely: float, possible: float) -> dict[str, Any]:
    inj = json.loads(path.read_text())["injections"]
    out: dict[str, Any] = {"thresholds": {"likely": likely, "possible": possible}}
    for kind, key in (("two", "snr"), ("three", "snr_d")):
        sel = [r for r in inj if r["kind"] == kind]
        if not sel:
            continue
        rows: dict[str, Any] = {}
        for lo, hi in SNR_BINS:
            b = [r for r in sel if lo <= r[key] < hi]
            levels = [_level(r["extra_planet_fap"], likely, possible) for r in b]
            rows[f"{key} {lo:g}-{hi:g}"] = {
                "n": len(b),
                "likely": levels.count("likely"),
                "possible": levels.count("possible"),
                "poor_fit_verdict": sum(r["verdict"] == "poor fit" for r in b),
            }
        levels = [_level(r["extra_planet_fap"], likely, possible) for r in sel]
        rows["all"] = {
            "n": len(sel),
            "likely": levels.count("likely"),
            "possible": levels.count("possible"),
            "poor_fit_verdict": sum(r["verdict"] == "poor fit" for r in sel),
        }
        out[kind] = rows
    null = np.array([r["extra_planet_fap"] for r in inj if r["kind"] == "two"])
    if len(null):
        out["null_fap_quantiles"] = {
            f"{q:g}": float(np.quantile(null, q)) for q in (0.005, 0.01, 0.02, 0.05, 0.1)
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("sims", "real", "summary"))
    ap.add_argument("--models", type=Path, default=Path("models"))
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--per-koi", type=int, default=2, help="two-planet injections per KOI")
    ap.add_argument("--per-koi-3", type=int, default=1, help="three-planet injections per KOI")
    ap.add_argument("--n", type=int, default=2000, help="network draws per injection")
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--only", nargs="*", default=[], help="real: only names containing these")
    ap.add_argument("--likely", type=float, default=EXTRA_FAP_LIKELY)
    ap.add_argument("--possible", type=float, default=EXTRA_FAP_POSSIBLE)
    args = ap.parse_args()
    if args.mode == "sims":
        run_sims(args)
    elif args.mode == "real":
        run_real(args)
    else:
        print(json.dumps(summary(args.results, args.likely, args.possible), indent=1))


if __name__ == "__main__":
    main()
