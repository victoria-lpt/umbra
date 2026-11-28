"""Command-line entry point: `umbra simulate | train | validate`."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import typer

from umbra.config import load_config

app = typer.Typer(help="Infer hidden exoplanets from transit timing variations.")
DEFAULT_CONFIG = Path("configs/default.yaml")


@app.callback()
def _setup(verbose: bool = typer.Option(False, "--verbose", "-v")) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


@app.command()
def simulate(
    config: Path = DEFAULT_CONFIG,
    n: int | None = typer.Option(None, help="Override simulation.n_simulations"),
    out: Path | None = None,
) -> None:
    """Run the forward model and save (theta, x) pairs."""
    from umbra.simulation.dataset import build_dataset
    from umbra.simulation.nbody import ReboundSimulator

    cfg = load_config(config)
    n_sims = n or cfg.simulation.n_simulations
    data = build_dataset(cfg, ReboundSimulator(), n_sims, np.random.default_rng(cfg.seed))
    path = out or cfg.simulation.output_dir / f"sims_{n_sims}_seed{cfg.seed}.npz"
    data.save(path)
    typer.echo(f"saved {n_sims} simulations ({data.n_rejected} rejected) to {path}")


@app.command()
def train(data: Path, config: Path = DEFAULT_CONFIG, out: Path | None = None) -> None:
    """Train the neural posterior estimator on saved simulations."""
    from umbra.inference.npe import train_npe
    from umbra.simulation.dataset import SimulatedDataset

    cfg = load_config(config)
    posterior = train_npe(cfg, SimulatedDataset.load(data))
    path = out or cfg.training.output_dir / "posterior.pt"
    posterior.save(path)
    typer.echo(f"saved posterior to {path}")


@app.command()
def validate(model: Path, data: Path, config: Path = DEFAULT_CONFIG) -> None:
    """Calibration report (SBC rank uniformity + interval coverage) on held-out sims."""
    from umbra.inference.npe import TrainedPosterior
    from umbra.simulation.dataset import SimulatedDataset
    from umbra.validation.calibration import (
        central_interval_coverage,
        rank_uniformity_pvalues,
        sbc_ranks,
    )

    cfg = load_config(config)
    post = TrainedPosterior.load(model)
    test = SimulatedDataset.load(data)
    k = min(cfg.validation.n_test, len(test.theta))
    n_s = cfg.validation.n_posterior_samples
    ranks = sbc_ranks(test.theta[:k], test.x[:k], lambda x, n: post.sample(x, n), n_s)
    levels = np.array([0.5, 0.68, 0.95])
    report = {
        "ks_pvalues": dict(
            zip(post.theta_names, rank_uniformity_pvalues(ranks, n_s).tolist(), strict=True)
        ),
        "coverage": {
            f"{lvl:.2f}": dict(zip(post.theta_names, row.tolist(), strict=True))
            for lvl, row in zip(levels, central_interval_coverage(ranks, n_s, levels), strict=True)
        },
    }
    typer.echo(json.dumps(report, indent=2))


if __name__ == "__main__":
    app()
