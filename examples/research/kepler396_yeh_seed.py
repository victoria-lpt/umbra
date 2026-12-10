"""Yeh et al.'s 3pA2 (d at 144 d) as a start for the d-period profile.

PR #24 (kepler396_tess_predictions.py) reproduced 3pA2 as the finder's parameters at
Yeh's own epoch, BJD 2454994.5075. The profile (kepler396_period_d_profile.py)
uses the config's t_ref, BJD 2454953.5, so the same initial state is
integrated back to that epoch (REBOUND IAS15) and its osculating Jacobi
elements are written as a seed. b's phase and the period scale are matched by
the likelihood, so they do not need converting.

3pA2 fails the finder's default Hill pre-filter (c-d gap 2.8 mutual Hill radii), so
the check here and the profile seeded with it need --hill-factor below 2.8 or
none (research log section 23).

Run (a few seconds):
    uv run python examples/research/kepler396_yeh_seed.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))  # sibling research scripts
sys.path.insert(0, str(Path(__file__).parent.parent))  # kepler396_tess_predictions
import kepler396_tess_predictions as k396

from ttvcompanion.simulation.nbody import ReboundSimulator

DATA = Path("examples/data")
TWO_PI = 2 * np.pi


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", type=Path, default=DATA / "kepler396_yeh_3pa2_seed.json")
    args = ap.parse_args()
    k396._hill(True)

    preds = json.loads((DATA / "kepler396_tess_predictions.json").read_text())
    t_yeh = preds["yeh_3pA2"]["t0_bjd"]
    like_yeh, _ = k396.make_like(k396.YEH, t_yeh)
    theta_yeh = preds["solutions"]["d144_yeh3pA2"]["theta"]
    x_yeh = np.array([theta_yeh[n] for n in like_yeh.names])
    system = like_yeh.matched_system(x_yeh)

    out: dict[str, object] = {
        "source": "Yeh et al. 2026 model 3pA2 as reproduced in PR #24 (c, d mean anomalies refit)",
        "t_ref_from": t_yeh,
        "seeds": {},
    }
    for data in (k396.YEH, k396.HOLCZER_TESS):
        like, _ = k396.make_like(data)
        sim = ReboundSimulator()._build(system)
        sim.integrator = "ias15"
        sim.integrate(like.t_ref - t_yeh, exact_finish_time=1)
        ob, oc, od = sim.orbits()
        theta = {
            "log10_mass_b_earth": theta_yeh["log10_mass_b_earth"],
            "ecc_b": ob.e,
            "omega_b": ob.omega % TWO_PI,
            "log10_mass_c_earth": theta_yeh["log10_mass_c_earth"],
            "period_ratio": oc.P / ob.P,
            "ecc_c": oc.e,
            "omega_c": oc.omega % TWO_PI,
            "mean_anomaly_c": oc.M % TWO_PI,
            "log10_mass_d_earth": theta_yeh["log10_mass_d_earth"],
            "period_ratio_d": od.P / ob.P,
            "ecc_d": od.e,
            "omega_d": od.omega % TWO_PI,
            "mean_anomaly_d": od.M % TWO_PI,
            "period_b_offset": ob.P / like.ephemeris.period_days - 1.0,
        }
        x = np.array([theta[n] for n in like.names])
        chi2 = like.chi2(x)
        print(f"{data.label}: t_ref {like.t_ref}, chi2 {chi2:.1f} ({len(like.sigma_all)} times)")
        out["seeds"][data.label] = {  # type: ignore[index]
            "t_ref": like.t_ref,
            "chi2": round(float(chi2), 2),
            "theta": {n: float(v) for n, v in theta.items()},
        }
    out["chi2_at_yeh_epoch"] = round(float(like_yeh.chi2(x_yeh)), 2)
    args.results.write_text(json.dumps(out, indent=1) + "\n")
    print(f"chi2 at Yeh's epoch (Yeh times): {out['chi2_at_yeh_epoch']}")


if __name__ == "__main__":
    main()
