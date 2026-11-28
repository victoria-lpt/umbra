"""Figures for diagnostics and the README. Requires the [plots] extra.

Colour choice: Okabe-Ito palette (colour-blind safe), one hue per data
source, grey for reference/prior, vermillion only for published values.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless: never needs a display
import matplotlib.pyplot as plt
import numpy as np

from umbra.domain import FloatArray, LinearEphemeris, TransitTimes

KEPLER = "#0072B2"
TESS = "#E69F00"
REFERENCE = "#7f7f7f"
PUBLISHED = "#D55E00"
POSTERIOR = "#009E73"
MIN_PER_DAY = 1440.0

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "legend.frameon": False,
    }
)


def _save(fig: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_oc(
    series: Sequence[tuple[str, TransitTimes, str]],
    ephemeris: LinearEphemeris,
    path: Path,
    title: str,
) -> None:
    """O-C diagram: observed minus linear-ephemeris time, in hours."""
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for label, tt, color in series:
        oc_h = (tt.times_bjd - (ephemeris.t0_bjd + tt.epochs * ephemeris.period_days)) * 24
        year = 2000 + (tt.times_bjd - 2451544.5) / 365.25
        is_ref = color == REFERENCE  # reference: open rings, drawn larger, underneath
        ax.errorbar(
            year,
            oc_h,
            yerr=tt.sigma_days * 24,
            fmt="o",
            ms=6 if is_ref else 3,
            mfc="none" if is_ref else color,
            mew=1.0,
            color=color,
            ecolor=color,
            elinewidth=0.8,
            alpha=0.9,
            label=label,
            zorder=1 if is_ref else 2,
        )
    ax.axhline(0, color=REFERENCE, lw=0.8)
    ax.set_xlabel("Year")
    ax.set_ylabel("O − C  [hours]")
    ax.set_title(title, loc="left")
    ax.legend(loc="upper right")
    _save(fig, path)


def plot_transit_examples(examples: Sequence[Any], path: Path) -> None:
    """Up to 3 measured transits: data, fitted model, fitted mid-time."""
    from umbra.timing.measure import trapezoid

    n = len(examples)
    fig, axes = plt.subplots(1, n, figsize=(3.0 * n, 2.8), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], examples, strict=True):
        f = m.fit
        b0, b1 = f.baseline
        dt_h = (m.time - f.tc) * 24
        ax.errorbar(
            dt_h,
            m.flux / (b0 + b1 * (m.time - f.tc)),
            yerr=m.flux_err / b0,
            fmt=".",
            ms=3,
            color=KEPLER,
            alpha=0.6,
            elinewidth=0.5,
        )
        grid = np.linspace(m.time.min(), m.time.max(), 400)
        ax.plot(
            (grid - f.tc) * 24,
            trapezoid(grid, f.tc, f.depth, f.duration, f.ingress),
            color=PUBLISHED,
            lw=1.3,
        )
        ax.set_title(
            f"epoch {m.epoch} (Q{m.label}): ±{f.tc_err * MIN_PER_DAY:.1f} min",
            loc="left",
            fontsize=8,
        )
        ax.set_xlabel("hours from fitted mid-transit")
    axes[0][0].set_ylabel("relative flux")
    _save(fig, path)


def plot_posterior(
    samples: FloatArray,
    names: tuple[str, ...],
    show: dict[str, str],
    prior_bounds: tuple[FloatArray, FloatArray],
    truths: dict[str, float],
    path: Path,
) -> None:
    """1-D marginals for selected parameters + the mass vs period-ratio plane."""
    keys = list(show)
    idx = {n: i for i, n in enumerate(names)}
    fig, axes = plt.subplots(1, len(keys) + 1, figsize=(3.0 * (len(keys) + 1), 2.8))
    for ax, key in zip(axes[:-1], keys, strict=True):
        j = idx[key]
        lo, hi = prior_bounds[0][j], prior_bounds[1][j]
        ax.hist(
            samples[:, j],
            bins=60,
            range=(lo, hi),
            density=True,
            color=POSTERIOR,
            alpha=0.8,
            label="umbra posterior",
        )
        ax.axhline(1 / (hi - lo), color=REFERENCE, ls="--", lw=1, label="prior")
        if key in truths:
            ax.axvline(truths[key], color=PUBLISHED, lw=1.5, label="published")
        ax.set_xlabel(show[key])
        ax.set_yticks([])
    axes[0].legend(fontsize=7, loc="upper left")
    ax = axes[-1]
    jm, jp = idx["log10_mass_c_earth"], idx["period_ratio"]
    ax.scatter(samples[:, jp], samples[:, jm], s=2, alpha=0.15, color=POSTERIOR, rasterized=True)
    if "period_ratio" in truths and "log10_mass_c_earth" in truths:
        ax.plot(
            truths["period_ratio"],
            truths["log10_mass_c_earth"],
            marker="*",
            ms=12,
            color=PUBLISHED,
            mec="white",
        )
    ax.set_xlabel(show.get("period_ratio", "period ratio"))
    ax.set_ylabel(show.get("log10_mass_c_earth", "log10 mass"))
    _save(fig, path)


def plot_predictive(
    observed: TransitTimes,
    ephemeris: LinearEphemeris,
    draws: Sequence[tuple[FloatArray, FloatArray]],
    path: Path,
) -> None:
    """Observed O-C with O-C curves simulated from posterior draws."""
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for t, oc_days in draws:
        year = 2000 + (t - 2451544.5) / 365.25
        ax.plot(year, oc_days * 24, color=POSTERIOR, alpha=0.15, lw=1)
    oc = observed.times_bjd - (ephemeris.t0_bjd + observed.epochs * ephemeris.period_days)
    year = 2000 + (observed.times_bjd - 2451544.5) / 365.25
    ax.errorbar(
        year,
        oc * 24,
        yerr=observed.sigma_days * 24,
        fmt="o",
        ms=3,
        color=KEPLER,
        elinewidth=0.8,
        label="measured (Kepler)",
    )
    ax.plot([], [], color=POSTERIOR, label="simulated from posterior draws")
    ax.set_xlabel("Year")
    ax.set_ylabel("O − C  [hours]")
    ax.legend(loc="upper right")
    _save(fig, path)


def plot_coverage(
    levels: FloatArray, coverage: FloatArray, names: tuple[str, ...], path: Path
) -> None:
    """Calibration: empirical vs nominal credible-interval coverage."""
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.plot([0, 1], [0, 1], color=REFERENCE, ls="--", lw=1, label="perfectly calibrated")
    for j, name in enumerate(names):
        ax.plot(levels, coverage[:, j], marker="o", ms=3, lw=1, label=name)
    ax.set_xlabel("nominal credible level")
    ax.set_ylabel("empirical coverage")
    ax.legend(fontsize=6)
    _save(fig, path)


def plot_training(history: Sequence[dict[str, float]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    ep = [h["epoch"] for h in history]
    ax.plot(ep, [h["train_loss"] for h in history], color=KEPLER, label="train")
    ax.plot(ep, [h["val_loss"] for h in history], color=TESS, label="validation")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss (−log posterior)")
    ax.legend()
    _save(fig, path)


def plot_predictive_band(
    observed: TransitTimes,
    ephemeris: LinearEphemeris,
    pred_epochs: FloatArray,
    pred_times: FloatArray,
    path: Path,
    extra: Sequence[tuple[float, float, float, str]] = (),
    title: str = "",
) -> None:
    """Observed O-C with the posterior-predictive 68%/95% band.

    pred_times: (n_draws, n_epochs) simulated times for pred_epochs.
    extra: (time_bjd, oc_days, err_days, label) points, e.g. TESS seasons.
    """
    lin = ephemeris.t0_bjd + pred_epochs * ephemeris.period_days
    oc = (pred_times - lin[None, :]) * 24
    q = np.nanpercentile(oc, [2.5, 16, 50, 84, 97.5], axis=0)
    year = 2000 + (np.nanmedian(pred_times, axis=0) - 2451544.5) / 365.25
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.fill_between(year, q[0], q[4], color=POSTERIOR, alpha=0.15, lw=0, label="95% predicted")
    ax.fill_between(year, q[1], q[3], color=POSTERIOR, alpha=0.35, lw=0, label="68% predicted")
    obs_oc = observed.times_bjd - (ephemeris.t0_bjd + observed.epochs * ephemeris.period_days)
    obs_year = 2000 + (observed.times_bjd - 2451544.5) / 365.25
    ax.errorbar(
        obs_year,
        obs_oc * 24,
        yerr=observed.sigma_days * 24,
        fmt="o",
        ms=2.5,
        color=KEPLER,
        elinewidth=0.6,
        label="measured (Kepler)",
    )
    for i, (t, o, e, label) in enumerate(extra):
        ax.errorbar(
            2000 + (t - 2451544.5) / 365.25,
            o * 24,
            yerr=e * 24,
            fmt="D",
            ms=5,
            color=TESS,
            mec="black",
            mew=0.5,
            label=label if i == 0 else None,
        )
    ax.set_xlabel("Year")
    ax.set_ylabel("O − C  [hours]")
    if title:
        ax.set_title(title, loc="left")
    ax.legend(loc="upper left", fontsize=7, ncol=2)
    _save(fig, path)


def plot_guided_search(results: Sequence[tuple[str, Any]], path: Path) -> None:
    """Per TESS season: delta-chi2 vs offset from prediction, with the null level."""
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(2.6 * n, 2.6), sharey=True, squeeze=False)
    for ax, (label, r) in zip(axes[0], results, strict=True):
        ax.plot(r.offsets * 24, r.delta_chi2, color=TESS, lw=1.2)
        if len(r.null_best):
            ax.axhline(
                np.percentile(r.null_best, 95),
                color=REFERENCE,
                ls="--",
                lw=1,
                label="95% of off-transit",
            )
        ax.axvline(0, color=POSTERIOR, lw=0.8)
        ax.set_title(f"{label}: FAP {r.false_alarm_prob:.2f}", loc="left", fontsize=8)
        ax.set_xlabel("offset from prediction [h]")
    axes[0][0].set_ylabel("Δχ² (stacked)")
    axes[0][0].legend(fontsize=6, loc="upper left")
    _save(fig, path)
