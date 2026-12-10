"""Command-line entry point: `ttvcompanion simulate | train | validate | measure | infer`."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import typer

from ttvcompanion.config import default_config_path, load_config

if TYPE_CHECKING:
    from ttvcompanion.config import ExperimentConfig
    from ttvcompanion.domain import FloatArray, TransitTimes
    from ttvcompanion.inference.check import ExtraPlanet

app = typer.Typer(
    help="TTV Companion Finder: infer hidden exoplanets from transit timing variations."
)
DEFAULT_CONFIG = default_config_path()


def _print_version(value: bool) -> None:
    if value:
        from ttvcompanion import __version__

        typer.echo(f"TTV Companion Finder {__version__}")
        raise typer.Exit()


@app.callback()
def _setup(
    verbose: bool = typer.Option(False, "--verbose", "-v"),
    version: bool = typer.Option(
        False, "--version", callback=_print_version, is_eager=True, help="Show the version and exit"
    ),
) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


@app.command()
def simulate(
    config: Path = DEFAULT_CONFIG,
    n: int | None = typer.Option(None, help="Override simulation.n_simulations"),
    workers: int | None = typer.Option(None, help="Worker processes (0 = all cores)"),
    seed: int | None = typer.Option(None, help="Override seed (use a new one for test sets)"),
    out: Path | None = None,
) -> None:
    """Run the forward model in parallel and save a ragged (theta, x) dataset."""
    import time

    from ttvcompanion.simulation.dataset import build_dataset
    from ttvcompanion.simulation.nbody import make_simulator

    cfg = load_config(config)
    n_sims = n or cfg.simulation.n_simulations
    n_workers = cfg.simulation.n_workers if workers is None else workers
    run_seed = cfg.seed if seed is None else seed
    start = time.perf_counter()
    simulator = make_simulator(cfg.simulation.backend)
    data = build_dataset(cfg, simulator, n_sims, seed=run_seed, n_workers=n_workers)
    elapsed = time.perf_counter() - start
    path = out or cfg.simulation.output_dir / f"sims_{n_sims}_seed{run_seed}.npz"
    data.save(path)
    typer.echo(
        f"saved {n_sims} simulations ({data.n_rejected} rejected, "
        f"{cfg.simulation.backend}) to {path}\n"
        f"  {elapsed:.0f} s, {data.nbytes / 1e6:.1f} MB in RAM, "
        f"{path.stat().st_size / 1e6:.1f} MB on disk, max {data.max_transits} transits/system"
    )


@app.command()
def train(
    data: Path,
    config: Path = DEFAULT_CONFIG,
    out: Path | None = None,
    resume: bool = typer.Option(
        False, help="Continue from the last checkpoint (<model>.ckpt) instead of starting over"
    ),
    checkpoint_every: int = typer.Option(5, help="Save a checkpoint every N epochs"),
    embedding: str | None = typer.Option(
        None, help="Override training.embedding: deepsets | conv | transformer"
    ),
    fresh_per_epoch: int | None = typer.Option(
        None,
        help="Override training.fresh_simulations_per_epoch: simulate this many new "
        "systems every epoch (DATA then only supplies the validation split)",
    ),
) -> None:
    """Train the neural posterior estimator; writes the model and its run record."""
    import time

    from ttvcompanion.inference.npe import train_npe
    from ttvcompanion.runrecord import environment, git_info, peak_rss_mb, sha256_file, write_record
    from ttvcompanion.simulation.dataset import SimulatedDataset

    cfg = load_config(config)
    overrides: dict[str, object] = {}
    if embedding is not None:
        overrides["embedding"] = embedding
    if fresh_per_epoch is not None:
        overrides["fresh_simulations_per_epoch"] = fresh_per_epoch
    if overrides:
        cfg = cfg.model_validate(
            cfg.model_dump() | {"training": cfg.training.model_dump() | overrides}
        )
    dataset = SimulatedDataset.load(data)
    path = out or cfg.training.output_dir / "posterior.pt"
    ckpt = path.with_suffix(".ckpt")
    path.parent.mkdir(parents=True, exist_ok=True)
    if ckpt.exists() and not resume:
        typer.echo(
            f"found an unfinished checkpoint {ckpt}. Pass --resume to continue it, "
            "or delete it to start over."
        )
        raise typer.Exit(code=2)
    start = time.perf_counter()
    posterior = train_npe(cfg, dataset, checkpoint=ckpt, checkpoint_every=checkpoint_every)
    seconds = time.perf_counter() - start
    ckpt.unlink(missing_ok=True)  # finished: the model file supersedes the checkpoint
    posterior.save(path)
    hist = posterior.history
    best = min(hist, key=lambda h: h["val_loss"])
    rec = write_record(
        path,
        {
            "config_file": str(config),
            "config": cfg.model_dump(mode="json"),
            "theta_names": list(posterior.theta_names),
            "git": git_info(),
            "data": {
                "path": str(data),
                "sha256": sha256_file(data),
                "n_systems": len(dataset),
                "n_rejected": dataset.n_rejected,
                "max_transits": dataset.max_transits,
            },
            "training": {
                "epochs": len(hist),
                "best_epoch": int(best["epoch"]),
                "best_val_loss": best["val_loss"],
                "stopped_early": len(hist) < cfg.training.max_epochs,
                "seconds": round(seconds, 1),
                "peak_rss_mb": round(peak_rss_mb(), 1),
            },
            "environment": environment(),
            "calibration": None,
        },
    )
    typer.echo(f"saved posterior to {path}\nrun record: {rec}  (next: ttvcompanion validate)")


@app.command()
def validate(
    model: Path,
    data: Path,
    config: Path = DEFAULT_CONFIG,
    out: Path | None = typer.Option(None, help="Write the report as JSON"),
    plot: Path | None = typer.Option(None, help="Write a coverage plot (needs [plots])"),
) -> None:
    """Calibration report (SBC rank uniformity + interval coverage) on held-out sims."""
    from ttvcompanion.inference.npe import TrainedPosterior
    from ttvcompanion.simulation.dataset import SimulatedDataset
    from ttvcompanion.validation.calibration import (
        central_interval_coverage,
        rank_uniformity_pvalues,
        sbc_ranks,
    )

    cfg = load_config(config)
    post = TrainedPosterior.load(model)
    test = SimulatedDataset.load(data)
    k = min(cfg.validation.n_test, len(test))
    n_s = cfg.validation.n_posterior_samples
    x = test.dense(np.arange(k), post.width)
    theta = test.theta[:k].astype(np.float64)
    ranks = sbc_ranks(theta, x, post.sample_dense, n_s)
    levels = np.array([0.5, 0.68, 0.95])
    grid = np.linspace(0.05, 0.95, 19)
    curve = central_interval_coverage(ranks, n_s, grid)
    if plot is not None:
        from ttvcompanion.plots import plot_coverage

        plot_coverage(grid, curve, post.theta_names, plot)
    report = {
        "ks_pvalues": dict(
            zip(post.theta_names, rank_uniformity_pvalues(ranks, n_s).tolist(), strict=True)
        ),
        "coverage": {
            f"{lvl:.2f}": dict(zip(post.theta_names, row.tolist(), strict=True))
            for lvl, row in zip(levels, central_interval_coverage(ranks, n_s, levels), strict=True)
        },
    }
    from ttvcompanion.runrecord import calibration_verdict, sha256_file, update_record

    cov = central_interval_coverage(ranks, n_s, levels)
    coverage = {name: cov[:, j].tolist() for j, name in enumerate(post.theta_names)}
    passed, problems = calibration_verdict(levels.tolist(), coverage)
    update_record(
        model,
        calibration={
            "passed": passed,
            "problems": problems,
            "test_data": str(data),
            "test_sha256": sha256_file(data),
            "n_test": k,
            "n_posterior_samples": n_s,
            "levels": levels.tolist(),
            "coverage": coverage,
            "ks_pvalues": report["ks_pvalues"],
            "curve": {
                "levels": grid.round(3).tolist(),
                "coverage": {n: curve[:, j].tolist() for j, n in enumerate(post.theta_names)},
            },
        },
    )
    text = json.dumps(report, indent=2)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text)
    typer.echo(text)
    verdict = "PASSED" if passed else "FAILED"
    typer.echo(f"calibration gate: {verdict}" + "".join(f"\n  - {p}" for p in problems))
    if not passed:
        raise typer.Exit(code=2)


@app.command()
def measure(
    planet: str = typer.Argument(..., help="NASA Exoplanet Archive name, e.g. 'KOI-142 b'"),
    koi: str | None = typer.Option(None, help="KOI for the Holczer mean ephemeris, e.g. 142.01"),
    mission: list[str] = typer.Option(["kepler"], help="kepler and/or tess"),
    out: Path = typer.Option(..., help="Output ECSV of transit times"),
    search_hours: float = typer.Option(24.0, help="Half-width of the TTV search window"),
    min_delta_chi2: float = typer.Option(25.0, help="Detection threshold (25 = 5 sigma)"),
    cache: Path = Path("data/raw"),
) -> None:
    """Measure real transit times from MAST light curves (downloads are cached)."""
    from ttvcompanion.data.archive import fetch_planet
    from ttvcompanion.data.catalogs import holczer_transit_times
    from ttvcompanion.data.lightcurves import measure_mission
    from ttvcompanion.data.store import merge, save_transit_times
    from ttvcompanion.domain import Mission
    from ttvcompanion.timing.ephemeris import fit_linear_ephemeris

    info = fetch_planet(planet, cache / "cache")
    if koi:
        eph = fit_linear_ephemeris(holczer_transit_times(koi, cache / "cache"))
    else:
        from ttvcompanion.domain import LinearEphemeris

        typer.echo("warning: archive periods can be osculating; pass --koi for TTV systems")
        eph = LinearEphemeris(info.t0_bjd, info.period_days, 0.0, 0.0)

    parts = []
    for name in mission:
        report = measure_mission(
            info.coord,
            Mission(name),
            eph,
            info.duration_days,
            info.depth,
            cache / "lightcurves",
            search_days=search_hours / 24,
            min_delta_chi2=min_delta_chi2,
        )
        tt = report.to_transit_times()
        typer.echo(
            f"{name}: {len(tt)} measured of {report.n_predicted} predicted "
            f"({report.n_weak} below threshold, {report.n_no_coverage} partial)"
        )
        if len(tt):
            parts.append(tt)
    if not parts:
        raise typer.Exit(code=1)
    save_transit_times(
        merge(*parts),
        out,
        meta={"planet": info.name, "stellar_mass_msun": str(info.stellar_mass_msun)},
    )
    typer.echo(f"saved to {out}")


@app.command()
def infer(
    model: Path,
    times: Path,
    config: Path = DEFAULT_CONFIG,
    stellar_mass: float | None = typer.Option(None, help="Defaults to the value stored in TIMES"),
    n: int = 5000,
    seed: int = 0,
    out: Path | None = None,
    allow_uncalibrated: bool = typer.Option(
        False, help="Run even if the model has not passed `ttvcompanion validate` (not recommended)"
    ),
    check: bool = typer.Option(
        True,
        help="Physics check: refit each period-ratio family with the exact likelihood "
        "and report which one the data support",
    ),
    workers: int = typer.Option(0, help="Processes for the physics check (0 = all cores)"),
    report: Path | None = typer.Option(None, help="Write the physics check as JSON"),
    jitter: bool = typer.Option(
        False,
        help="Also fit an extra timing error (added to every error bar) for each family, "
        "and judge the fit by whether the residuals still contain a periodic signal",
    ),
    companion_times: Path | None = typer.Option(
        None,
        help="Measured transit times of the companion too (ECSV): fit both planets "
        "jointly instead of comparing period-ratio families",
    ),
) -> None:
    """Posterior for a hidden companion given measured transit times.

    The network's draws are a fast first guess. By default every period-ratio
    family they contain is then refitted with the exact N-body likelihood, and
    the verdict comes from that fit (`--no-check` skips it).
    """
    from astropy.table import Table

    from ttvcompanion.data.store import load_transit_times
    from ttvcompanion.inference.apply import encode_observation, summarize
    from ttvcompanion.runrecord import read_record

    calib = read_record(model).get("calibration")
    if not (calib and calib.get("passed")) and not allow_uncalibrated:
        reason = "has not been validated" if not calib else "failed the calibration gate"
        typer.echo(
            f"refusing: model {reason}. Run `ttvcompanion validate` first "
            "(or pass --allow-uncalibrated to override)."
        )
        raise typer.Exit(code=2)
    from ttvcompanion.inference.npe import TrainedPosterior  # torch: only after the gate

    cfg = load_config(config)
    tt = load_transit_times(times)
    m_star = stellar_mass or float(Table.read(times, format="ascii.ecsv").meta["stellar_mass_msun"])
    rows, context, period = encode_observation(tt, cfg, m_star)
    post = TrainedPosterior.load(model)
    samples = post.sample(rows, context, n=n, seed=seed)
    typer.echo(f"{len(tt)} transits, mean period {period:.5f} d, M_star {m_star} Msun")
    typer.echo("network posterior (fast first guess):")
    for s in summarize(samples, post.theta_names):
        typer.echo(f"  {s.name:22s} {s.median:9.3f}  (68%: {s.lo68:8.3f} .. {s.hi68:8.3f})")
    if check and companion_times is not None:
        _joint_check(
            tt, companion_times, post.theta_names, m_star, cfg, samples, workers, report, jitter
        )
    elif check:
        _physics_check(tt, post.theta_names, m_star, cfg, samples, workers, report, jitter)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            samples=samples,
            names=np.array(post.theta_names),
            period_b=period,
            stellar_mass=m_star,
        )
        typer.echo(f"saved samples to {out}")


def _physics_check(
    transits: TransitTimes,
    names: tuple[str, ...],
    stellar_mass: float,
    cfg: ExperimentConfig,
    samples: FloatArray,
    workers: int,
    report: Path | None,
    jitter: bool = False,
) -> None:
    """Refit each family of network draws exactly and print the verdict."""
    import os

    from ttvcompanion.inference.check import best_family, explain_verdict, physics_check

    typer.echo("physics check (exact N-body fit of each period-ratio family)...")
    res = physics_check(
        transits,
        names,
        stellar_mass,
        cfg,
        samples,
        workers=workers or os.cpu_count() or 1,
        jitter=jitter,
    )
    idx = {n: i for i, n in enumerate(names)}
    head = f"  {'family':6s} {'network':>8s} {'chi2':>10s}"
    if res.jitter:
        head += f" {'jitter':>8s} {'-2logL':>10s}"
    typer.echo(head + "  status")
    for f in res.families:
        chi = f"{f.chi2:10.1f}" if np.isfinite(f.chi2) else f"{'-':>10s}"
        line = f"  {f.name:6s} {f.network_fraction:8.1%} {chi}"
        if res.jitter:
            ll = f"{f.neg2_log_like:10.1f}" if f.neg2_log_like is not None else f"{'-':>10s}"
            line += f" {f.jitter_minutes:6.2f} m {ll}"
        typer.echo(f"{line}  {f.status.value}")
    best = best_family(res)
    assert best.theta is not None
    th = best.theta
    typer.echo(
        f"best fit ({best.name}): companion {10 ** th[idx['log10_mass_c_earth']]:.1f} M_earth, "
        f"period ratio {th[idx['period_ratio']]:.4f}, e {th[idx['ecc_c']]:.3f}; "
        f"chi2 {best.chi2:.1f} for {res.n_transits} transits"
        + ("" if res.jitter else f" (p = {res.p_value:.2g})")
    )
    if res.residual_fap is not None:
        typer.echo(
            f"periodic signal left in the residuals: false-alarm probability "
            f"{res.residual_fap:.2g} (< 0.001 means a pattern the model misses)"
        )
    typer.echo(f"VERDICT: {explain_verdict(res)}")
    _echo_extra_planet(res.extra_planet, res.extra_planet_fap, res.ttv_snr)
    if report is not None:
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(res.to_dict(), indent=2) + "\n")
        typer.echo(f"saved physics check to {report}")


def _echo_extra_planet(level: ExtraPlanet, fap: float | None, snr: float | None = None) -> None:
    """Print the extra-planet warning, if any, on its own line."""
    from ttvcompanion.inference.check import extra_planet_note

    if note := extra_planet_note(level, fap, snr):
        typer.echo(f"WARNING: {note}")


def _joint_check(
    transits: TransitTimes,
    companion_path: Path,
    names: tuple[str, ...],
    stellar_mass: float,
    cfg: ExperimentConfig,
    samples: FloatArray,
    workers: int,
    report: Path | None,
    jitter: bool,
) -> None:
    """Fit both planets' transit times and print whether the two-planet model fits."""
    import os

    from ttvcompanion.data.store import load_transit_times
    from ttvcompanion.inference.check import joint_physics_check

    companion = load_transit_times(companion_path)
    typer.echo(f"joint fit of both planets' transit times ({len(transits)} + {len(companion)})...")
    res = joint_physics_check(
        transits,
        companion,
        names,
        stellar_mass,
        cfg,
        samples,
        workers=workers or os.cpu_count() or 1,
        jitter=jitter,
    )
    idx = {n: i for i, n in enumerate(names)}
    th = res.theta
    typer.echo(
        f"best fit: companion {10 ** th[idx['log10_mass_c_earth']]:.1f} M_earth, "
        f"period ratio {th[idx['period_ratio']]:.4f}, e {th[idx['ecc_c']]:.3f}, "
        f"planet b {10 ** th[idx['log10_mass_b_earth']]:.1f} M_earth"
    )
    typer.echo(
        f"chi2 {res.chi2:.1f} (b: {res.chi2_b:.1f} for {res.n_b} transits, "
        f"c: {res.chi2_c:.1f} for {res.n_c}); about {res.dof} expected"
        + (f"; jitter {res.jitter_minutes:.2f} min" if jitter else "")
    )
    what = "residuals' false-alarm probability" if jitter else "p-value"
    verdict = "fits" if res.fits else "poor fit"
    typer.echo(f"VERDICT: two-planet model {verdict} ({what} {res.p_value:.2g})")
    _echo_extra_planet(res.extra_planet, res.extra_planet_fap)
    if report is not None:
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(res.to_dict(), indent=2) + "\n")
        typer.echo(f"saved joint fit to {report}")


@app.command()
def sequential(
    model: Path = typer.Argument(..., help="Round-0 (amortized) model to start from"),
    data: Path = typer.Argument(..., help="Simulations the round-0 model was trained on"),
    times: Path = typer.Argument(..., help="Measured transit times (ECSV) to focus on"),
    config: Path = DEFAULT_CONFIG,
    rounds: int = 3,
    n_per_round: int = 20000,
    max_epochs: int = 40,
    patience: int = 8,
    n_test: int = 300,
    out: Path | None = typer.Option(None, help="Output directory (default <model dir>/tsnpe)"),
) -> None:
    """Truncated sequential NPE: sharpen the posterior for one observed system."""
    import time
    from dataclasses import asdict

    from astropy.table import Table

    from ttvcompanion.data.store import load_transit_times
    from ttvcompanion.inference.apply import encode_observation
    from ttvcompanion.inference.npe import TrainedPosterior
    from ttvcompanion.inference.sequential import run_sequential, truncated_dataset
    from ttvcompanion.runrecord import (
        calibration_verdict,
        environment,
        git_info,
        peak_rss_mb,
        sha256_file,
        write_record,
    )
    from ttvcompanion.simulation.dataset import SimulatedDataset
    from ttvcompanion.simulation.features import pad_batch
    from ttvcompanion.simulation.nbody import make_simulator
    from ttvcompanion.validation.calibration import central_interval_coverage, sbc_ranks

    cfg = load_config(config)
    out_dir = out or model.parent / "tsnpe"
    tt = load_transit_times(times)
    m_star = float(Table.read(times, format="ascii.ecsv").meta["stellar_mass_msun"])
    rows, ctx, _ = encode_observation(tt, cfg, m_star)
    init = TrainedPosterior.load(model)
    x_obs = pad_batch([rows], ctx[None, :], init.width)[0]
    simulator = make_simulator(cfg.simulation.backend)
    start = time.perf_counter()
    post, summaries, threshold = run_sequential(
        cfg,
        init,
        SimulatedDataset.load(data),
        x_obs,
        simulator,
        out_dir,
        rounds=rounds,
        n_per_round=n_per_round,
        max_epochs=max_epochs,
        patience=patience,
    )
    final = out_dir / "posterior.pt"
    post.save(final)

    # Local calibration: fresh simulations from the final truncation region.
    test, _ = truncated_dataset(cfg, simulator, post, x_obs, threshold, n_test, seed=cfg.seed + 999)
    k = len(test)
    n_s = cfg.validation.n_posterior_samples
    ranks = sbc_ranks(
        test.theta[:k].astype(np.float64),
        test.dense(np.arange(k), post.width),
        post.sample_dense,
        n_s,
    )
    levels = np.array([0.5, 0.68, 0.95])
    cov = central_interval_coverage(ranks, n_s, levels)
    coverage = {n: cov[:, j].tolist() for j, n in enumerate(post.theta_names)}
    grid = np.linspace(0.05, 0.95, 19)
    curve = central_interval_coverage(ranks, n_s, grid)
    passed, problems = calibration_verdict(levels.tolist(), coverage)
    write_record(
        final,
        {
            "config_file": str(config),
            "config": cfg.model_dump(mode="json"),
            "theta_names": list(post.theta_names),
            "git": git_info(),
            "method": "TSNPE (truncated sequential NPE), focused on one observation",
            "observation": {"file": str(times), "sha256": sha256_file(times), "transits": len(tt)},
            "init_model": str(model),
            "data": {
                "path": str(data),
                "sha256": sha256_file(data),
                "n_systems": sum(r.training_systems for r in summaries[-1:]) or None,
            },
            "rounds": [asdict(r) for r in summaries],
            "training": {
                "epochs": sum(r.epochs for r in summaries),
                "seconds": round(time.perf_counter() - start, 1),
                "peak_rss_mb": round(peak_rss_mb(), 1),
            },
            "environment": environment(),
            "calibration": {
                "passed": passed,
                "problems": problems,
                "scope": "local (final truncation region)",
                "n_test": k,
                "n_posterior_samples": n_s,
                "levels": levels.tolist(),
                "coverage": coverage,
                "curve": {
                    "levels": grid.round(3).tolist(),
                    "coverage": {n: curve[:, j].tolist() for j, n in enumerate(post.theta_names)},
                },
            },
        },
    )
    for r in summaries:
        typer.echo(
            f"round {r.round}: kept {r.accepted}/{r.simulated} ({r.acceptance:.1%}), "
            f"{r.epochs} epochs, {r.seconds:.0f} s, period_ratio 16/50/84 = "
            f"{r.quantiles_16_50_84['period_ratio']}"
        )
    typer.echo(
        f"saved {final}; local calibration gate: {'PASSED' if passed else 'FAILED'}"
        + "".join(f"\n  - {p}" for p in problems)
    )


@app.command()
def ui(
    port: int = 8501,
    headless: bool = False,
    address: str = typer.Option(
        "localhost", help="Bind address. Default: this machine only; 0.0.0.0 shares on the network"
    ),
) -> None:
    """Launch the web UI (needs the [ui] extra). Run from the project root."""
    import threading
    import webbrowser

    import uvicorn

    url = f"http://{'localhost' if address in ('0.0.0.0', '::') else address}:{port}"
    typer.echo(f"TTV Companion Finder: {url}  (Ctrl+C to stop)")
    if not headless:
        threading.Timer(1.5, webbrowser.open, args=(url,)).start()
    uvicorn.run("ttvcompanion.ui.server:app", host=address, port=port, log_level="warning")


if __name__ == "__main__":
    app()
