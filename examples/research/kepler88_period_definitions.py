"""Which "period" is the published Kepler-88 c period?

The finder's MCMC gives P_c = 22.2755 +- 0.0013 d; the published value is 22.2649 d,
8 standard deviations away. Near a resonance a planet's period is not one
number: the instantaneous (osculating) period wobbles with the TTV cycle, and
it also depends on the coordinates it is computed in. This script takes the
best MCMC solution and computes c's period several ways over the Kepler
baseline, to see which definition the published value matches:

  - osculating at the finder's reference time t_ref, Jacobi coordinates (what the finder reports);
  - osculating at t_ref, heliocentric (star-centred) coordinates;
  - the osculating period averaged over the baseline (both coordinate systems);
  - the mean-motion period: 2 pi / (average rate of the mean longitude), which
    is what a long run of transits would measure.

The same is done for planet b, whose mean period is known directly from its
transits: a check that the method recovers a measured number.

Run:
    uv run python examples/research/kepler88_period_definitions.py \\
        --results examples/data/kepler88_period_definitions.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from astropy.table import Table

from ttvcompanion.config import load_config
from ttvcompanion.data.store import load_transit_times
from ttvcompanion.inference.likelihood import TimingLikelihood
from ttvcompanion.simulation.nbody import ReboundSimulator
from ttvcompanion.simulation.observe import ObservationModel


def period_series(like: TimingLikelihood, theta: np.ndarray, step: float = 0.25) -> dict:
    system = like.matched_system(theta)
    sim = ReboundSimulator()._build(system)
    star = sim.particles[0]
    span = float(np.max(like.transits.times_bjd) - like.t_ref)
    t = np.arange(0.0, span, step)
    jac = np.zeros((len(t), 2))
    helio = np.zeros((len(t), 2))
    lam = np.zeros((len(t), 2))
    for k, tk in enumerate(t):
        sim.integrate(tk)
        orbits = sim.orbits()  # Jacobi
        for i in range(2):
            jac[k, i] = orbits[i].P
            lam[k, i] = orbits[i].l
            helio[k, i] = sim.particles[i + 1].orbit(primary=star).P
    lam = np.unwrap(lam, axis=0)
    out = {}
    for i, name in enumerate(("b", "c")):
        rate = np.polyfit(t, lam[:, i], 1)[0]
        out[name] = {
            "osculating_jacobi_at_t_ref": float(system.planets[i].period_days),
            "osculating_heliocentric_at_t_ref": float(helio[0, i]),
            "osculating_jacobi_mean": float(np.mean(jac[:, i])),
            "osculating_jacobi_range": [float(np.min(jac[:, i])), float(np.max(jac[:, i]))],
            "osculating_heliocentric_mean": float(np.mean(helio[:, i])),
            "mean_motion": float(2 * np.pi / rate),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mcmc", type=Path, default=Path("examples/data/kepler88_mcmc.json"))
    ap.add_argument("--transits", type=Path, default=Path("examples/data/kepler88b.ecsv"))
    ap.add_argument("--config", type=Path, default=Path("configs/kepler88.yaml"))
    ap.add_argument("--results", type=Path, required=True)
    args = ap.parse_args()

    mcmc = json.loads(args.mcmc.read_text())
    best = mcmc["best_theta"]
    names = tuple(best)
    theta = np.array([best[n] for n in names])
    cfg = load_config(args.config)
    tt = load_transit_times(args.transits)
    m_star = float(Table.read(args.transits, format="ascii.ecsv").meta["stellar_mass_msun"])
    like = TimingLikelihood(
        tt, names, m_star, ObservationModel(cfg.observation).t_start, ReboundSimulator()
    )
    res = period_series(like, theta)
    res["b"]["measured_mean_transit_period"] = float(like.ephemeris.period_days)
    res["c"]["published"] = float(mcmc["published"]["period_c_days"])
    res["chi2_of_solution"] = like.chi2(theta)
    for planet in ("b", "c"):
        print(f"planet {planet}:")
        for k, v in res[planet].items():
            print(f"  {k:36s} {v}")
    args.results.write_text(json.dumps(res, indent=2) + "\n")
    print(f"saved {args.results}")


if __name__ == "__main__":
    main()
