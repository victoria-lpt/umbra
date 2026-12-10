"""Where does the published Kepler-396 solution miss? O-C of both planets.

The profile fits (examples/research/kepler396_profile.py) show the published masses
(Xie 2014: b 75.5, c 17.9 M_earth) fitting the 31 + 13 transit times much
worse (chi2 ~420) than low masses along the m_b ~ m_c valley (~56; 43 for the
full joint fit). This plots the observed O-C (transit time minus a linear
ephemeris) of both planets against the model of:
  - the best joint fit (examples/data/kepler396_joint_jitter.json),
  - the best fit along the valley at higher masses (profile cell 20 / 18),
  - the best fit with the published masses held fixed (profile cell 75 / 18),
with the normalised residuals underneath. A smooth, coherent residual pattern
means the model cannot produce the observed TTV shape; scattered residuals
mean it is only a noise-level difference.

Run (after the profile):
    uv run python examples/research/kepler396_oc_diagnostic.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from astropy.table import Table

from ttvcompanion.config import load_config
from ttvcompanion.data.store import load_transit_times
from ttvcompanion.inference.likelihood import TimingLikelihood
from ttvcompanion.simulation.nbody import make_simulator
from ttvcompanion.simulation.observe import ObservationModel
from ttvcompanion.simulation.prior import CompanionPrior

MIN = 1440.0


def linear_fit(epochs: np.ndarray, t: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Weighted straight line through (epoch, time); returns the fitted times."""
    w = 1.0 / sigma**2
    design = np.column_stack([np.ones(len(epochs)), epochs.astype(np.float64)])
    coef = np.linalg.solve(design.T @ (design * w[:, None]), design.T @ (w * t))
    out: np.ndarray = design @ coef
    return out


def model_oc(like: TimingLikelihood, theta: np.ndarray) -> dict[str, Any]:
    """Model O-C at the observed epochs, aligned the way the likelihood aligns them.

    b's residuals have a best linear trend removed, so the model for b is
    t_obs - resid * sigma (the model plus that trend). c's residuals are raw.
    """
    r = like.residuals(theta)
    tb, tc = like.transits, like.companion
    assert tc is not None
    nb = len(tb)
    sig_b = like.sigma
    sig_c = np.sqrt(tc.sigma_days**2 + like.jitter_days**2)
    return {
        "b": tb.times_bjd - r[:nb] * sig_b,
        "c": tc.times_bjd - r[nb:] * sig_c,
        "rb": r[:nb],
        "rc": r[nb:],
        "chi2_b": float(np.sum(r[:nb] ** 2)),
        "chi2_c": float(np.sum(r[nb:] ** 2)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, default=Path("configs/benchmarks_wide_ecc.yaml"))
    ap.add_argument("--transits", type=Path, default=Path("examples/data/kepler396b.ecsv"))
    ap.add_argument("--companion", type=Path, default=Path("examples/data/kepler396c.ecsv"))
    ap.add_argument("--start", type=Path, default=Path("examples/data/kepler396_joint_jitter.json"))
    ap.add_argument("--profile", type=Path, default=Path("examples/data/kepler396_profile.json"))
    ap.add_argument(
        "--results", type=Path, default=Path("examples/data/kepler396_oc_diagnostic.json")
    )
    ap.add_argument(
        "--plot", type=Path, default=Path("docs/images/benchmarks/kepler396_oc_diagnostic.png")
    )
    args = ap.parse_args()

    start = json.loads(args.start.read_text())
    jitter = float(start.get("jitter_minutes") or 0.0)
    cfg = load_config(args.config)
    names = CompanionPrior(cfg.prior).names
    like = TimingLikelihood(
        load_transit_times(args.transits),
        names,
        float(Table.read(args.transits, format="ascii.ecsv").meta["stellar_mass_msun"]),
        ObservationModel(cfg.observation).t_start,
        make_simulator("ttvfast"),
        jitter_days=jitter / MIN,
        companion=load_transit_times(args.companion),
    )
    grid = {
        (r["mass_b_earth"], r["mass_c_earth"]): r
        for r in json.loads(args.profile.read_text())["grid"]
    }

    def vec(d: dict[str, float]) -> np.ndarray:
        return np.array([d[n] for n in names])

    solutions = [
        ("best joint fit", vec(start["theta"]), "#3b4fd8"),
        ("valley, b 20 / c 18 M⊕", vec(grid[(20.0, 18.0)]["theta"]), "#2a9d4b"),
        ("published masses, b 75 / c 18 M⊕", vec(grid[(75.0, 18.0)]["theta"]), "#d83b3b"),
    ]
    tb, tc = like.transits, like.companion
    assert tc is not None
    sig_b = like.sigma
    sig_c = np.sqrt(tc.sigma_days**2 + like.jitter_days**2)
    lin_b = linear_fit(tb.epochs, tb.times_bjd, sig_b)
    lin_c = linear_fit(tc.epochs, tc.times_bjd, sig_c)

    summary: dict[str, Any] = {"jitter_minutes": jitter, "solutions": []}
    models = []
    for label, th, _ in solutions:
        m = model_oc(like, th)
        models.append(m)
        idx = {n: i for i, n in enumerate(names)}
        summary["solutions"].append(
            {
                "label": label,
                "mass_b_earth": round(float(10 ** th[idx["log10_mass_b_earth"]]), 2),
                "mass_c_earth": round(float(10 ** th[idx["log10_mass_c_earth"]]), 2),
                "ecc_b": round(float(th[idx["ecc_b"]]), 4),
                "ecc_c": round(float(th[idx["ecc_c"]]), 4),
                "chi2_b": round(m["chi2_b"], 1),
                "chi2_c": round(m["chi2_c"], 1),
                "model_oc_amplitude_b_min": round(float(np.ptp(m["b"] - lin_b) * MIN / 2), 2),
                "model_oc_amplitude_c_min": round(float(np.ptp(m["c"] - lin_c) * MIN / 2), 2),
                # Lag-1 autocorrelation of residuals: ~0 for noise, near 1 for a pattern.
                "resid_autocorr_b": round(float(np.corrcoef(m["rb"][:-1], m["rb"][1:])[0, 1]), 3),
                "resid_autocorr_c": round(float(np.corrcoef(m["rc"][:-1], m["rc"][1:])[0, 1]), 3),
            }
        )
    summary["observed_oc_amplitude_b_min"] = round(float(np.ptp(tb.times_bjd - lin_b) * MIN / 2), 2)
    summary["observed_oc_amplitude_c_min"] = round(float(np.ptp(tc.times_bjd - lin_c) * MIN / 2), 2)
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        2, 2, figsize=(12, 7), sharex="col", gridspec_kw={"height_ratios": [2.2, 1]}
    )
    for col, (key, tr, lin, sig, title) in enumerate(
        [
            ("b", tb, lin_b, sig_b, "Kepler-396 b (31 transits)"),
            ("c", tc, lin_c, sig_c, "Kepler-396 c (13 transits)"),
        ]
    ):
        ax, axr = axes[0, col], axes[1, col]
        ax.errorbar(
            tr.epochs,
            (tr.times_bjd - lin) * MIN,
            yerr=sig * MIN,
            fmt="o",
            color="k",
            ms=3,
            lw=0.8,
            label="observed (± error incl. jitter)",
        )
        for k, ((label, _, color), m) in enumerate(zip(solutions, models, strict=True)):
            chi2 = m[f"chi2_{key}"]
            ax.plot(
                tr.epochs,
                (m[key] - lin) * MIN,
                "-",
                color=color,
                lw=1.4,
                label=f"{label} (χ² {chi2:.0f})",
            )
            axr.plot(tr.epochs + 0.12 * (k - 1), m[f"r{key}"], "o", color=color, ms=3.5)
        axr.axhline(0, color="k", lw=0.8)
        for y in (-2, 2):
            axr.axhline(y, color="k", lw=0.5, ls=":")
        ax.set_title(title)
        ax.set_ylabel("O − C [min]")  # noqa: RUF001
        axr.set_ylabel("residual / σ")  # noqa: RUF001
        axr.set_xlabel("epoch")
        ax.legend(fontsize=8, loc="best")
    fig.suptitle(
        "Kepler-396 joint fit: where do the published masses miss? (coplanar two-planet model)"
    )
    fig.tight_layout()
    args.plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.plot, dpi=130)


if __name__ == "__main__":
    main()
