"""Simulated test catalog: the catalog pipeline on systems whose answer is known.

Section 16 could only score the finder against known neighbours, which may not be
the planets causing the TTVs. Here every answer is known. For each real KOI of
a band (its epochs, error bars, period and stellar mass as a template) the
script draws a companion from the band's prior, simulates b's transit times at
the real epochs, adds Gaussian noise with the real error bars, and runs the
same pipeline as examples/research/catalog_run.py (network draws, then the physics
check with jitter).

Each injection records the truth, the verdict, every family's status and the
injected signal's strength (S/N: sqrt of the clean TTV chi2 after removing a
linear ephemeris), so the summary can say how often the finder commits, how often it
is right when it commits, and whether it ever excludes the true family, as a
function of S/N.

Run (after training the band's model):
    uv run python examples/research/sim_catalog.py --model models/catalog_10_30/posterior.pt \\
        --config configs/catalog_10_30.yaml --results examples/data/catalog/sim_10_30.json
    uv run python examples/research/sim_catalog.py --summary examples/data/catalog/sim_10_30.json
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
from ttvcompanion.inference.check import physics_check
from ttvcompanion.inference.likelihood import TimingLikelihood, linear_marginal_residuals, mode_of
from ttvcompanion.inference.npe import TrainedPosterior
from ttvcompanion.simulation.nbody import UnstableSystemError, make_simulator
from ttvcompanion.simulation.observe import ObservationModel
from ttvcompanion.simulation.prior import CompanionPrior

DATA = Path("examples/data/catalog")
SNR_BINS = ((0.0, 3.0), (3.0, 10.0), (10.0, 30.0), (30.0, np.inf))


def inject(
    like: TimingLikelihood, prior: CompanionPrior, names: tuple[str, ...], rng: np.random.Generator
) -> tuple[dict[str, float], np.ndarray]:
    """Draw a stable companion from the prior; return (truth, clean times at the real epochs)."""
    for _ in range(100):
        sampled, _ = prior.sample(rng)
        truth = dict(zip(prior.sampled_names, map(float, sampled), strict=True))
        truth["period_b_offset"] = 0.0
        theta = np.array([truth[n] for n in names])
        try:
            return truth, like.model_times(theta)
        except UnstableSystemError:
            continue
    raise RuntimeError("no stable draw in 100 tries")


def run(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    post = TrainedPosterior.load(args.model)
    names = post.theta_names
    prior = CompanionPrior(cfg.prior)
    t_start = ObservationModel(cfg.observation).t_start
    sim = make_simulator("ttvfast")
    targets = Table.read(DATA / "targets.ecsv")
    out: dict[str, Any] = {
        "model": str(args.model),
        "injections": [],
    }
    if args.results.exists():  # resume
        out = json.loads(args.results.read_text())
    done = {(r["koi"], r["k"]) for r in out["injections"]}
    workers = os.cpu_count() or 1

    for row in targets:
        koi = str(row["koi"])
        real = load_transit_times(DATA / f"koi{koi}.ecsv")
        m_star = float(row["stellar_mass_msun"])
        like = TimingLikelihood(real, names, m_star, t_start, sim)
        for k in range(args.per_koi):
            if (koi, k) in done or (args.only and f"{koi}:{k}" not in args.only):
                continue
            t0 = time.time()
            rng = np.random.default_rng([args.seed, int(float(koi) * 100), k])
            truth, clean = inject(like, prior, names, rng)
            lin = linear_marginal_residuals(real.epochs, clean - clean[0], real.sigma_days)
            snr = float(np.sqrt(np.sum(lin**2)))
            fake = replace(real, times_bjd=clean + rng.normal(0.0, real.sigma_days))
            rows, ctx, _ = encode_observation(fake, cfg, m_star)
            samples = post.sample(rows, ctx, n=args.n, seed=k)
            res = physics_check(
                fake,
                names,
                m_star,
                cfg,
                samples,
                workers=workers,
                jitter=True,
            )
            true_family = str(mode_of(np.array([truth["period_ratio"]]))[0])
            families: list[dict[str, Any]] = res.to_dict()["families"]  # type: ignore[assignment]
            fams = {f["name"]: f for f in families}
            best_theta = fams[res.best]["theta"] or {}
            rec = {
                "koi": koi,
                "k": k,
                "truth": truth,
                "true_family": true_family,
                "snr": round(snr, 2),
                "verdict": res.verdict.value,
                "best_family": res.best,
                "best_ratio": best_theta.get("period_ratio"),
                "status": {n: f["status"] for n, f in fams.items()},
                "seconds": round(time.time() - t0, 1),
            }
            out["injections"].append(rec)
            args.results.write_text(json.dumps(out, indent=1) + "\n")
            print(
                f"KOI {koi} #{k}: truth {true_family:5s} ({truth['period_ratio']:.3f}) "
                f"S/N {snr:6.1f} -> {res.verdict.value:9s} best {res.best:5s} "
                f"truth {fams[true_family]['status']} ({rec['seconds']:.0f} s)"
            )


def summary(path: Path) -> dict[str, object]:
    inj = json.loads(path.read_text())["injections"]
    table: dict[str, object] = {}
    for lo, hi in SNR_BINS:
        sel = [r for r in inj if lo <= r["snr"] < hi]
        if not sel:
            continue
        conf = [r for r in sel if r["verdict"] == "confirmed"]
        resonant = [r for r in sel if r["true_family"] != "other"]
        table[f"S/N {lo:g}-{hi:g}"] = {
            "n": len(sel),
            "confirmed": len(conf),
            "confirmed_right": sum(r["best_family"] == r["true_family"] for r in conf),
            "best_family_right": sum(r["best_family"] == r["true_family"] for r in sel),
            "true_family_excluded": sum(r["status"][r["true_family"]] == "excluded" for r in sel),
            "poor_fit": sum(r["verdict"] == "poor fit" for r in sel),
            "always_2to1_right": sum(r["true_family"] == "2:1" for r in sel),
            "resonant_truths": len(resonant),
        }
    right = [r for r in inj if r["best_family"] == r["true_family"] and r["best_ratio"] is not None]
    rel = [abs(r["best_ratio"] / r["truth"]["period_ratio"] - 1) for r in right]
    table["median_ratio_error_when_family_right"] = round(float(np.median(rel)), 4) if rel else None
    table["total"] = len(inj)
    return table


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path)
    ap.add_argument("--config", type=Path)
    ap.add_argument("--results", type=Path)
    ap.add_argument("--per-koi", type=int, default=2, help="injections per real KOI template")
    ap.add_argument("--n", type=int, default=2000, help="network draws per injection")
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--only", nargs="*", default=[], help="only these injections, as KOI:k")
    ap.add_argument("--summary", type=Path, help="only summarise an existing results file")
    args = ap.parse_args()
    if args.summary:
        print(json.dumps(summary(args.summary), indent=1))
        return
    if not (args.model and args.config and args.results):
        ap.error("--model, --config and --results are required to run")
    run(args)
    print(json.dumps(summary(args.results), indent=1))


if __name__ == "__main__":
    main()
