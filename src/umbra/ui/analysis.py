"""Pure helpers that turn library results into JSON-ready payloads for the web UI.

No web framework here, so everything is unit-testable without a server.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from umbra.domain import FloatArray, PlanetarySystem, TransitTimes
from umbra.timing.ephemeris import fit_linear_ephemeris

CORNER_KEYS = ("log10_mass_c_earth", "period_ratio", "ecc_c")


def transits_payload(tt: TransitTimes) -> dict[str, Any]:
    """O−C in minutes against the data's own linear ephemeris."""
    eph = fit_linear_ephemeris(tt)
    lin = eph.t0_bjd + tt.epochs * eph.period_days
    return {
        "epochs": tt.epochs.tolist(),
        "times": tt.times_bjd.tolist(),
        "year": (2000.0 + (tt.times_bjd - 2451544.5) / 365.25).tolist(),
        "oc_min": ((tt.times_bjd - lin) * 1440).tolist(),
        "sigma_min": (tt.sigma_days * 1440).tolist(),
        "period": eph.period_days,
        "t0": eph.t0_bjd,
        "n": len(tt),
    }


def oc_against(tt: TransitTimes, ref: TransitTimes) -> dict[str, Any]:
    """O−C of `tt` (e.g. published times) on the ephemeris of `ref`."""
    eph = fit_linear_ephemeris(ref)
    lin = eph.t0_bjd + tt.epochs * eph.period_days
    return {"epochs": tt.epochs.tolist(), "oc_min": ((tt.times_bjd - lin) * 1440).tolist()}


def best_fit(tt: TransitTimes, res: Any, stellar_mass: float, cfg: Any) -> dict[str, Any] | None:
    """Re-simulate the physics check's best family: model O−C, χ² and orrery elements."""
    from umbra.inference.check import best_family
    from umbra.inference.likelihood import TimingLikelihood
    from umbra.simulation.nbody import UnstableSystemError, make_simulator
    from umbra.simulation.observe import ObservationModel

    best = best_family(res)
    if best.theta is None:
        return None
    like = TimingLikelihood(
        tt,
        tuple(res.names),
        stellar_mass,
        ObservationModel(cfg.observation).t_start,
        make_simulator(cfg.simulation.backend),
    )
    theta = np.asarray(best.theta, dtype=float)
    try:
        times = like.model_times(theta)
        system = like.matched_system(theta)
        chi2 = float(like.chi2(theta))
    except UnstableSystemError:
        return None
    eph = like.ephemeris
    lin = eph.t0_bjd + tt.epochs * eph.period_days
    return {
        "oc_min": ((times - lin) * 1440).tolist(),
        "resid_min": ((tt.times_bjd - times) * 1440).tolist(),
        "t_rel": (times - like.t_ref).tolist(),
        "chi2": chi2,
        "reported_chi2": float(best.chi2),
        "mismatch": abs(chi2 - best.chi2) > 0.05 * best.chi2 + 2,
        "system": system_payload(system),
    }


def system_payload(system: PlanetarySystem) -> dict[str, Any]:
    return {
        "mstar": system.star.mass_msun,
        "planets": [
            {
                "m": p.mass_earth,
                "P": p.period_days,
                "e": p.eccentricity,
                "w": p.omega,
                "M": p.mean_anomaly,
            }
            for p in system.planets
        ],
    }


def periodogram(
    times: FloatArray, resid_min: FloatArray, sigma_min: FloatArray, period_b: float
) -> dict[str, Any]:
    """Lomb–Scargle of timing residuals, false-alarm levels and the strongest period."""
    from astropy.timeseries import LombScargle

    ok = np.isfinite(resid_min)
    t, y, dy = times[ok], resid_min[ok], sigma_min[ok]
    span = float(np.ptp(t))
    freq = np.linspace(1 / span, 1 / (2.05 * period_b), 3000)
    ls = LombScargle(t, y, dy)
    power = ls.power(freq)
    levels = {
        str(fap): float(
            ls.false_alarm_level(fap, minimum_frequency=freq[0], maximum_frequency=freq[-1])
        )
        for fap in (0.01, 0.001)
    }
    k = int(np.argmax(power))
    return {
        "period": (1 / freq).tolist(),
        "power": power.tolist(),
        "fap_levels": levels,
        "peak_period": float(1 / freq[k]),
        "peak_fap": float(
            ls.false_alarm_probability(
                power[k], minimum_frequency=freq[0], maximum_frequency=freq[-1]
            )
        ),
    }


def super_period(p_b: float, ratio: float) -> float:
    j = max(2, round(ratio / (ratio - 1)))
    return float(1 / abs(j / (p_b * ratio) - (j - 1) / p_b))


def check_payload(res: Any, period_b: float) -> dict[str, Any]:
    from umbra.inference.check import (
        best_family,
        explain,
        extra_planet_note,
        extra_planet_reason,
    )

    best = best_family(res)
    idx = {n: i for i, n in enumerate(res.names)}
    th = best.theta
    out: dict[str, Any] = {
        "verdict": res.verdict.value,
        "explain": explain(res),
        "best": res.best,
        "n_transits": res.n_transits,
        "dof": res.dof,
        "delta_chi2": res.delta_chi2,
        "jitter": res.jitter,
        "residual_fap": res.residual_fap,
        "extra_planet": {
            "level": res.extra_planet.value,
            "fap": res.extra_planet_fap,
            "note": extra_planet_note(res.extra_planet, res.extra_planet_fap, res.ttv_snr),
            "reason": extra_planet_reason(res.extra_planet, res.extra_planet_fap, res.ttv_snr),
        },
        "families": [
            {
                "name": f.name,
                "share": f.network_fraction,
                "chi2": float(f.chi2) if np.isfinite(f.chi2) else None,
                "status": f.status.value,
                "jitter_min": f.jitter_minutes,
            }
            for f in res.families
        ],
        "latex": latex_table(res, period_b),
    }
    if th is not None:
        ratio = float(th[idx["period_ratio"]])
        out["companion"] = {
            "mass_earth": float(10 ** th[idx["log10_mass_c_earth"]]),
            "period_days": ratio * period_b,
            "ratio": ratio,
            "ecc": float(th[idx["ecc_c"]]),
            "chi2": float(best.chi2),
            "super_period": super_period(period_b, ratio),
        }
    return out


def latex_table(res: Any, period_b: float) -> str:
    lines = [
        r"\begin{tabular}{lrrl}",
        r"\hline",
        r"Family & Network share & $\chi^2$ & Status \\",
        r"\hline",
    ]
    for f in res.families:
        chi = f"{f.chi2:.1f}" if np.isfinite(f.chi2) else "--"
        lines.append(
            f"{f.name} & {100 * f.network_fraction:.1f}\\% & {chi} & {f.status.value} \\\\"
        )
    lines += [r"\hline", r"\end{tabular}"]
    return "\n".join(lines)


def corner_payload(
    samples: FloatArray,
    names: list[str],
    bounds: tuple[FloatArray, FloatArray],
    max_draws: int = 2000,
) -> dict[str, Any]:
    rng = np.random.default_rng(0)
    pick = rng.choice(len(samples), size=min(max_draws, len(samples)), replace=False)
    keys = [k for k in CORNER_KEYS if k in names]
    return {
        "keys": keys,
        "samples": {k: samples[pick, names.index(k)].tolist() for k in keys},
        "bounds": {
            k: [float(bounds[0][names.index(k)]), float(bounds[1][names.index(k)])] for k in keys
        },
    }


def posterior_summary(
    samples: FloatArray, names: list[str], period_b: float
) -> dict[str, list[float]]:
    """16/50/84% of the companion's mass [M⊕], period [d] and eccentricity (network posterior)."""
    cols = {
        "mass_earth": 10 ** samples[:, names.index("log10_mass_c_earth")],
        "period_days": samples[:, names.index("period_ratio")] * period_b,
        "ecc": samples[:, names.index("ecc_c")],
    }
    return {k: [float(q) for q in np.percentile(v, [16, 50, 84])] for k, v in cols.items()}
