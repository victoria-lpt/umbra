"""Trusting the simulator: N-body TTVs against the analytic formula of Lithwick, Xie & Wu (2012).

Near a first-order resonance j:(j-1), two planets' TTVs are sinusoids with the
"super-period" P_ttv = 1 / |j/P' - (j-1)/P| and complex amplitudes

    V  = P  mu' / (pi j^(2/3) (j-1)^(1/3) Delta) * (-f - 3 Z*_free / (2 Delta))
    V' = P' mu  / (pi j Delta)                   * (-g + 3 Z*_free / (2 Delta))

with Delta = (P'/P)(j-1)/j - 1, mu = planet / star mass, Z_free = f z + g z'
(z = e exp(i varpi), free eccentricities) and f, g order-unity coefficients
(LXW Table 3; g for 2:1 includes the indirect term). The formula holds for
|Delta| well above mu^(2/3) and small eccentricities.

Masses are kept small (1-3 Earth masses). Starting on circular orbits is not
zero *free* eccentricity: the forced eccentricity (~ mu/Delta) enters V through
the 3 Z_free / (2 Delta) term, about 1% here but 40% for 30 Earth masses at
Delta = 0.02. The f, g values are the Delta -> 0 limits; their Delta dependence
makes the formula drift by roughly 10-20% at |Delta| = 0.04-0.08.

For a grid of near-resonant systems this script simulates both planets' transit
times with REBOUND and TTVFast over several super-periods, fits each planet's
times with a line plus a sinusoid at P_ttv, and compares the fitted amplitudes
with |V| and |V'|. The finder's simulators are trustworthy where they agree to a few
percent (the formula itself drops terms of order e^2, mu/Delta and Delta).

Run:
    uv run python examples/research/lxw_check.py --results examples/data/lxw_check.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ttvcompanion.domain import PlanetarySystem, PlanetParams, StarParams
from ttvcompanion.simulation.nbody import make_simulator

EARTH_TO_SUN = 3.0034896e-6
# LXW 2012 Table 3: (f, g) for the j:(j-1) resonance, Delta -> 0.
COEFFS = {2: (-1.190, 0.4284), 3: (-2.025, 2.484), 4: (-2.840, 3.283)}


def lxw_amplitudes(
    p: float, p2: float, m: float, m2: float, m_star: float, j: int, z: complex, z2: complex
) -> tuple[float, float, float]:
    """(|V|, |V'|, P_ttv) for mean periods p < p2 and masses in Earth masses."""
    f, g = COEFFS[j]
    delta = p2 / p * (j - 1) / j - 1
    mu, mu2 = m * EARTH_TO_SUN / m_star, m2 * EARTH_TO_SUN / m_star
    zf = np.conj(f * z + g * z2)
    v = p * mu2 / (np.pi * j ** (2 / 3) * (j - 1) ** (1 / 3) * delta) * (-f - 1.5 * zf / delta)
    v2 = p2 * mu / (np.pi * j * delta) * (-g + 1.5 * zf / delta)
    p_ttv = 1.0 / abs(j / p2 - (j - 1) / p)
    return float(abs(v)), float(abs(v2)), p_ttv


def fit_sinusoid(times: np.ndarray, p_ttv: float) -> tuple[float, float]:
    """Line + sinusoid at p_ttv; returns (mean period, amplitude)."""
    n = np.arange(len(times), dtype=float)
    w = 2 * np.pi * times / p_ttv
    design = np.column_stack([np.ones_like(n), n, np.sin(w), np.cos(w)])
    coef, *_ = np.linalg.lstsq(design, times, rcond=None)
    return float(coef[1]), float(np.hypot(coef[2], coef[3]))


def one_case(
    j: int, delta_target: float, mass: float, ecc: float, backend: str, rng: np.random.Generator
) -> dict[str, float | int | str]:
    p, m_star = 10.0, 1.0
    p2 = p * j / (j - 1) * (1 + delta_target)
    varpi = rng.uniform(0, 2 * np.pi, 2)
    planets = (
        PlanetParams(mass, p, ecc, float(varpi[0]), 0.0),
        PlanetParams(mass, p2, ecc, float(varpi[1]), 1.0),
    )
    system = PlanetarySystem(star=StarParams(mass_msun=m_star), planets=planets)
    p_ttv_guess = 1.0 / abs(j / p2 - (j - 1) / p)
    span = float(min(max(4 * p_ttv_guess, 60 * p2), 6000.0))
    sim = make_simulator(backend)
    t1 = sim.transit_times(system, span, planet=0)
    t2 = sim.transit_times(system, span, planet=1)
    # Mean periods from a plain linear fit, then LXW's super-period from them.
    pm = float(np.polyfit(np.arange(len(t1)), t1, 1)[0])
    pm2 = float(np.polyfit(np.arange(len(t2)), t2, 1)[0])
    z = ecc * np.exp(1j * varpi[0])
    z2 = ecc * np.exp(1j * varpi[1])
    v, v2, p_ttv = lxw_amplitudes(pm, pm2, mass, mass, m_star, j, z, z2)
    pm, a1 = fit_sinusoid(t1, p_ttv)
    pm2, a2 = fit_sinusoid(t2, p_ttv)
    return {
        "backend": backend,
        "resonance": f"{j}:{j - 1}",
        "delta": round(pm2 / pm * (j - 1) / j - 1, 5),
        "mass_earth": mass,
        "ecc": ecc,
        "super_period_days": round(p_ttv, 1),
        "inner_sim_min": round(a1 * 1440, 3),
        "inner_lxw_min": round(v * 1440, 3),
        "inner_ratio": round(a1 / v, 3),
        "outer_sim_min": round(a2 * 1440, 3),
        "outer_lxw_min": round(v2 * 1440, 3),
        "outer_ratio": round(a2 / v2, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    args = ap.parse_args()
    rows = []
    for backend in ("rebound", "ttvfast"):
        for j in (2, 3):
            for delta in (0.01, 0.02, 0.04, 0.08, -0.02, -0.04):
                for mass, ecc in ((1.0, 0.0), (3.0, 0.0), (1.0, 0.01)):
                    # Same seed for both backends: identical systems, so they compare directly.
                    seed = [2012, j, round(delta * 1e4) + 10_000, int(mass), int(ecc * 1e4)]
                    r = one_case(j, delta, mass, ecc, backend, np.random.default_rng(seed))
                    rows.append(r)
                    print(
                        f"{backend:8s} {r['resonance']} Delta {r['delta']:+.4f} "
                        f"m {mass:4.0f} e {ecc:.2f}: inner {r['inner_sim_min']:8.3f} vs "
                        f"{r['inner_lxw_min']:8.3f} min ({r['inner_ratio']:.3f}), outer "
                        f"{r['outer_sim_min']:8.3f} vs {r['outer_lxw_min']:8.3f} "
                        f"({r['outer_ratio']:.3f})"
                    )

    def stats(sel: list[dict[str, float | int | str]], name: str) -> dict[str, object]:
        vals = [float(r[name]) for r in sel]
        return {
            "median": round(float(np.median(vals)), 3),
            "range": [round(min(vals), 3), round(max(vals), 3)],
        }

    near = [r for r in rows if abs(float(r["delta"])) <= 0.021]
    summary: dict[str, object] = {
        "near_resonance_abs_delta_le_0.02": {
            n: stats(near, n) for n in ("inner_ratio", "outer_ratio")
        },
        "all": {n: stats(rows, n) for n in ("inner_ratio", "outer_ratio")},
    }
    # REBOUND vs TTVFast on identical systems.
    by_key: dict[tuple[object, ...], dict[str, float]] = {}
    for r in rows:
        key = (r["resonance"], r["mass_earth"], r["ecc"], round(float(r["delta"]), 2))
        by_key.setdefault(key, {})[str(r["backend"])] = float(r["inner_sim_min"])
    diffs = [abs(v["rebound"] / v["ttvfast"] - 1) for v in by_key.values() if len(v) == 2]
    summary["rebound_vs_ttvfast_inner_amplitude"] = {
        "median_rel_diff": round(float(np.median(diffs)), 4),
        "max_rel_diff": round(float(np.max(diffs)), 4),
    }
    print(json.dumps(summary, indent=1))
    args.results.write_text(json.dumps({"summary": summary, "cases": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
