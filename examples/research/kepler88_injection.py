"""Injection-recovery test: can the network tell 2:1 from 3:1 on Kepler-88-like data?

On the real Kepler-88 data the online-trained network prefers the 3:1 family,
while the exact likelihood clearly prefers 2:1 (chi2 100 vs 1,463). This
script separates two explanations:

  - the network cannot resolve the difference (it would also prefer 3:1 on
    simulated data whose truth is 2:1), or
  - the real data differ from the simulations in some way the network reacts
    to (it would recover 2:1 on simulated data but not on the real data).

For each truth (the best exact 2:1 and 3:1 fits from
examples/kepler88_likelihood.py) it simulates the transit times at exactly the
real epochs, adds Gaussian noise with the real per-transit error bars, and
asks the network for the posterior. Same cadence, same gaps, same error bars,
same encoding as the real data; only the truth is known.

Run (after examples/kepler88_likelihood.py):
    uv run python examples/research/kepler88_injection.py \\
        --model models/kepler88_conv_online/posterior.pt \\
        --fits examples/data/kepler88_likelihood_conv_online.json \\
        --results examples/data/kepler88_injection_conv_online.json
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from astropy.table import Table

from ttvcompanion.config import ExperimentConfig, load_config
from ttvcompanion.data.store import load_transit_times
from ttvcompanion.domain import TransitTimes
from ttvcompanion.inference.apply import encode_observation
from ttvcompanion.inference.likelihood import RESONANCES, TimingLikelihood, mode_of
from ttvcompanion.inference.npe import TrainedPosterior
from ttvcompanion.simulation.features import F32Array, pad_batch
from ttvcompanion.simulation.nbody import make_simulator
from ttvcompanion.simulation.observe import ObservationModel

TRANSITS = Path("examples/data/kepler88b.ecsv")
MODES = [*RESONANCES, "other"]


def mode_fractions(post: TrainedPosterior, x: F32Array, n: int, seed: int) -> dict[str, float]:
    samples = post.sample_dense(x, n, seed=seed)
    labels = mode_of(samples[:, post.theta_names.index("period_ratio")])
    return {m: float(np.mean(labels == m)) for m in MODES}


def encode(
    transits: TransitTimes, cfg: ExperimentConfig, stellar_mass: float, width: int
) -> F32Array:
    rows, context, _ = encode_observation(transits, cfg, stellar_mass)
    dense: F32Array = pad_batch([rows], context[None, :], width)[0]
    return dense


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, default=Path("configs/kepler88.yaml"))
    ap.add_argument("--model", type=Path, action="append", required=True)
    ap.add_argument("--fits", type=Path, required=True, help="kepler88_likelihood.py results")
    ap.add_argument("--realisations", type=int, default=100)
    ap.add_argument("--samples", type=int, default=4000)
    ap.add_argument("--results", type=Path, required=True)
    args = ap.parse_args()
    t_start = time.perf_counter()

    cfg = load_config(args.config)
    real = load_transit_times(TRANSITS)
    stellar_mass = float(Table.read(TRANSITS, format="ascii.ecsv").meta["stellar_mass_msun"])
    fits = json.loads(args.fits.read_text())["modes"]
    observer = ObservationModel(cfg.observation)
    rng = np.random.default_rng(88)

    out: dict[str, object] = {"realisations": args.realisations, "samples": args.samples}
    for model_path in args.model:
        post = TrainedPosterior.load(model_path)
        names = post.theta_names
        sim = make_simulator("ttvfast")
        like = TimingLikelihood(real, names, stellar_mass, observer.t_start, sim)
        x_real = encode(real, cfg, stellar_mass, post.width)
        entry: dict[str, object] = {"real_data": mode_fractions(post, x_real, args.samples, 0)}
        truths = {
            m: np.array([fits[m]["refined_params"][n] for n in names]) for m in ("2:1", "3:1")
        }
        for truth_name, theta in truths.items():
            clean = like.model_times(theta)
            x_clean = encode(replace(real, times_bjd=clean), cfg, stellar_mass, post.width)
            per_real: list[dict[str, float]] = []
            chi2_noise: list[float] = []
            for k in range(args.realisations):
                noise = rng.normal(0.0, real.sigma_days)
                fake = replace(real, times_bjd=clean + noise)
                x = encode(fake, cfg, stellar_mass, post.width)
                per_real.append(mode_fractions(post, x, args.samples, seed=k + 1))
                chi2_noise.append(float(np.sum((noise / real.sigma_days) ** 2)))
            frac = {m: np.array([r[m] for r in per_real]) for m in MODES}
            winner = np.array([max(MODES, key=r.__getitem__) for r in per_real])
            entry[f"truth_{truth_name}"] = {
                "noiseless": mode_fractions(post, x_clean, args.samples, 0),
                "median_fraction": {m: round(float(np.median(v)), 3) for m, v in frac.items()},
                "fraction_16_84": {
                    m: [round(float(q), 3) for q in np.percentile(v, [16, 84])]
                    for m, v in frac.items()
                },
                "winner_share": {m: round(float(np.mean(winner == m)), 3) for m in MODES},
                "median_noise_chi2": round(float(np.median(chi2_noise)), 1),
            }
        out[str(model_path)] = entry
        print(model_path, json.dumps(entry, indent=1))
    out["seconds"] = round(time.perf_counter() - t_start, 1)
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
