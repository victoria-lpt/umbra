"""Fit each benchmark star starting from its published companion.

`ttvcompanion infer` only explores what the network proposes. This script asks the
complementary question: if we start the exact fit at the published solution,
does it fit the transit times better than the families the check found?

Run:
    uv run python examples/research/benchmarks_published_start.py \\
        --results examples/data/benchmarks_published_start.json
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from astropy.table import Table

from ttvcompanion.config import load_config
from ttvcompanion.data.store import load_transit_times
from ttvcompanion.domain import FloatArray
from ttvcompanion.inference.likelihood import TimingLikelihood, refine
from ttvcompanion.simulation.nbody import make_simulator
from ttvcompanion.simulation.observe import ObservationModel
from ttvcompanion.simulation.prior import CompanionPrior

# Published (NASA Exoplanet Archive) masses [M_earth] and periods [d].
TARGETS = {
    "kepler396": {"P_b": 42.994, "m_b": 75.5, "P_c": 88.505, "m_c": 17.9},
    "kepler51": {"P_b": 45.154, "m_b": 2.1, "P_c": 85.312, "m_c": 4.0},
}
_LIKE: TimingLikelihood | None = None
_BOUNDS: tuple[FloatArray, FloatArray] | None = None


def _fit(theta: FloatArray) -> tuple[FloatArray, float]:
    assert _LIKE is not None and _BOUNDS is not None
    chi2 = float("inf")
    for _ in range(2):
        theta, chi2 = refine(_LIKE, theta, _BOUNDS[0], _BOUNDS[1], max_evals=300)
    return theta, chi2


def _linear_chi2(path: Path) -> float:
    t = Table.read(path, format="ascii.ecsv")
    e = np.asarray(t["epoch"], float)
    y = np.asarray(t["time_bjd_tdb"], float)
    w = 1440.0 / np.asarray(t["sigma"], float)
    a = np.vstack([np.ones_like(e), e]).T
    c, *_ = np.linalg.lstsq(a * w[:, None], y * w, rcond=None)
    return float(np.sum(((y - a @ c) * w) ** 2))


def main() -> None:
    global _LIKE, _BOUNDS
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, default=Path("configs/benchmarks.yaml"))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--results", type=Path, required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    prior = CompanionPrior(cfg.prior)
    names, b = prior.names, prior.theta_bounds
    out: dict[str, object] = {}
    for star, pub in TARGETS.items():
        path = Path(f"examples/data/{star}b.ecsv")
        mass = float(Table.read(path, format="ascii.ecsv").meta["stellar_mass_msun"])
        _LIKE = TimingLikelihood(
            load_transit_times(path),
            names,
            mass,
            ObservationModel(cfg.observation).t_start,
            make_simulator("ttvfast"),
        )
        _BOUNDS = (b.low, b.high)
        check = json.loads(Path(f"examples/data/{star}_infer_check.json").read_text())
        base = next(f["theta"] for f in check["families"] if f["theta"] is not None)
        starts = []
        for ma in np.linspace(0, 2 * np.pi, 12, endpoint=False):
            for om in (0.5, 3.5):
                d = dict(base)
                d.update(
                    log10_mass_c_earth=np.log10(pub["m_c"]),
                    period_ratio=pub["P_c"] / pub["P_b"],
                    log10_mass_b_earth=np.log10(pub["m_b"]),
                    ecc_c=0.02,
                    ecc_b=0.02,
                    omega_c=om,
                    omega_b=om,
                    mean_anomaly_c=ma,
                )
                starts.append(np.clip([d[n] for n in names], b.low + 1e-9, b.high - 1e-9))
        with Pool(args.workers) as pool:
            fits = pool.map(_fit, starts)
        theta, chi2 = min(fits, key=lambda r: r[1])
        out[star] = {
            "n_transits": len(_LIKE.transits),
            "linear_ephemeris_chi2": round(_linear_chi2(path), 1),
            "published_start_chi2": round(chi2, 1),
            "check_family_chi2": {f["name"]: f["chi2"] for f in check["families"]},
            "published": pub,
            "published_start_theta": {n: float(v) for n, v in zip(names, theta, strict=True)},
        }
        print(star, "published start chi2", round(chi2, 1))
    args.results.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
