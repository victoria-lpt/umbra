"""Pure helpers that turn library results into JSON-ready payloads for the web UI.

No web framework here, so everything is unit-testable without a server.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ttvcompanion.domain import FloatArray, PlanetarySystem, TransitTimes
from ttvcompanion.timing.ephemeris import fit_linear_ephemeris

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
    from ttvcompanion.inference.check import best_family
    from ttvcompanion.inference.likelihood import TimingLikelihood
    from ttvcompanion.simulation.nbody import UnstableSystemError, make_simulator
    from ttvcompanion.simulation.observe import ObservationModel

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
    from ttvcompanion.inference.check import (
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
            "note": extra_planet_note(
                res.extra_planet, res.extra_planet_fap, res.ttv_snr, res.offset_test
            ),
            "reason": extra_planet_reason(
                res.extra_planet, res.extra_planet_fap, res.ttv_snr, res.offset_test
            ),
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


# --- joint fit (both planets transit) -----------------------------------------


def joint_best_fit(
    tt: TransitTimes, companion: TransitTimes, fit: Any, stellar_mass: float, cfg: Any
) -> dict[str, Any] | None:
    """Re-simulate a joint fit: b's model O−C (as `best_fit`) plus the companion's.

    The companion's O−C is against its own linear ephemeris; its model curve is given
    at every simulated transit over the data's span, so gaps (Kepler to TESS) show
    the model between the measurements.
    """
    from ttvcompanion.inference.likelihood import TimingLikelihood
    from ttvcompanion.simulation.nbody import UnstableSystemError, make_simulator
    from ttvcompanion.simulation.observe import ObservationModel

    like = TimingLikelihood(
        tt,
        tuple(fit.names),
        stellar_mass,
        ObservationModel(cfg.observation).t_start,
        make_simulator(cfg.simulation.backend),
        companion=companion,
    )
    theta = np.asarray(fit.theta, dtype=float)
    try:
        times = like.model_times(theta)
        system = like.matched_system(theta)
        chi2 = float(like.with_jitter(fit.jitter_minutes / 1440.0).chi2(theta))
        sim_c = like.simulator.transit_times(system, like.span, planet=1) + like.t_ref
    except UnstableSystemError:
        return None
    eph = like.ephemeris
    lin = eph.t0_bjd + tt.epochs * eph.period_days
    eph_c = fit_linear_ephemeris(companion)
    lin_c = eph_c.t0_bjd + companion.epochs * eph_c.period_days
    ep_sim = np.rint((sim_c - eph_c.t0_bjd) / eph_c.period_days).astype(int)
    keep = (ep_sim >= np.min(companion.epochs)) & (ep_sim <= np.max(companion.epochs))
    t_sim, ep_sim = sim_c[keep], ep_sim[keep]
    at_obs = {int(e): t for e, t in zip(ep_sim, t_sim, strict=True)}
    model_obs = np.array([at_obs.get(int(e), np.nan) for e in companion.epochs])
    sig_c = np.sqrt(companion.sigma_days**2 + (fit.jitter_minutes / 1440.0) ** 2) * 1440

    def year(t: FloatArray) -> list[float]:
        return [float(y) for y in 2000.0 + (t - 2451544.5) / 365.25]

    return {
        "oc_min": ((times - lin) * 1440).tolist(),
        "resid_min": ((tt.times_bjd - times) * 1440).tolist(),
        "t_rel": (times - like.t_ref).tolist(),
        "chi2": chi2,
        "reported_chi2": float(fit.chi2),
        "mismatch": abs(chi2 - fit.chi2) > 0.05 * fit.chi2 + 2,
        "system": system_payload(system),
        "companion": {
            "epochs": companion.epochs.tolist(),
            "year": year(companion.times_bjd),
            "oc_min": ((companion.times_bjd - lin_c) * 1440).tolist(),
            "sigma_min": (companion.sigma_days * 1440).tolist(),
            "model_oc_min": ((model_obs - lin_c) * 1440).tolist(),
            "resid_sigma": ((companion.times_bjd - model_obs) * 1440 / sig_c).tolist(),
            "curve_year": year(t_sim),
            "curve_oc_min": ((t_sim - (eph_c.t0_bjd + ep_sim * eph_c.period_days)) * 1440).tolist(),
            "period": eph_c.period_days,
        },
    }


def joint_explain(fit: Any) -> str:
    what = "residuals' false-alarm probability" if fit.jitter_minutes > 0 else "p-value"
    if fit.fits:
        return f"The two-planet model fits both planets' transit times ({what} {fit.p_value:.2g})."
    return (
        "The two-planet model cannot fit both planets' transit times within their error bars "
        f"({what} {fit.p_value:.2g})."
    )


def joint_payload(fit: Any, period_b: float, jitter: bool = False) -> dict[str, Any]:
    """The joint fit in the shape of `check_payload` (no period-ratio families)."""
    from ttvcompanion.inference.check import extra_planet_note, extra_planet_reason

    th = {n: float(v) for n, v in zip(fit.names, fit.theta, strict=True)}
    ratio = th["period_ratio"]
    verdict = "fits" if fit.fits else "poor fit"
    return {
        "kind": "joint",
        "verdict": verdict,
        "fits": bool(fit.fits),
        "explain": joint_explain(fit),
        "n_transits": fit.n_b,
        "n_b": fit.n_b,
        "n_c": fit.n_c,
        "dof": fit.dof,
        "chi2": fit.chi2,
        "chi2_b": fit.chi2_b,
        "chi2_c": fit.chi2_c,
        "p_value": fit.p_value,
        "jitter": jitter or fit.jitter_minutes > 0,
        "jitter_min": fit.jitter_minutes,
        "extra_planet": {
            "level": fit.extra_planet.value,
            "fap": fit.extra_planet_fap,
            "note": extra_planet_note(
                fit.extra_planet, fit.extra_planet_fap, offsets=fit.offset_test
            ),
            "reason": extra_planet_reason(
                fit.extra_planet, fit.extra_planet_fap, offsets=fit.offset_test
            ),
        },
        "families": [],
        "latex": joint_latex(fit),
        "companion": {
            "mass_earth": 10 ** th["log10_mass_c_earth"],
            "period_days": ratio * period_b,
            "ratio": ratio,
            "ecc": th["ecc_c"],
            "chi2": fit.chi2,
            "super_period": super_period(period_b, ratio),
        },
        "planet_b": {"mass_earth": 10 ** th["log10_mass_b_earth"], "ecc": th["ecc_b"]},
    }


def joint_latex(fit: Any) -> str:
    return "\n".join(
        [
            r"\begin{tabular}{lrr}",
            r"\hline",
            r"Planet & Transits & $\chi^2$ \\",
            r"\hline",
            f"b & {fit.n_b} & {fit.chi2_b:.1f} \\\\",
            f"c & {fit.n_c} & {fit.chi2_c:.1f} \\\\",
            f"total ({fit.dof} dof) & {fit.n_b + fit.n_c} & {fit.chi2:.1f} \\\\",
            r"\hline",
            r"\end{tabular}",
        ]
    )


def result_payload(res: Any, period_b: float, jitter: bool = False) -> dict[str, Any]:
    """`check_payload` for a family check, `joint_payload` for a joint fit."""
    from ttvcompanion.inference.check import JointFit

    if isinstance(res, JointFit):
        return joint_payload(res, period_b, jitter)
    return check_payload(res, period_b)


def candidate_orbits(raw: Any) -> dict[str, Any] | None:
    """Known candidate orbits for a possible extra planet, cleaned for the orbit view.

    A saved analysis (`meta.json`) or an opened report may carry `candidate_orbits`:
    ``{"planet": "d", "label": "...", "link": "https://...", "orbits": [{"period_days":
    196, "source": "...", "note": "...", "preferred": true}, ...]}``. They come from
    research outside the physics check, which only says *that* something is missing.
    Anything malformed is dropped; ``None`` when no usable orbit is left.
    """
    if not isinstance(raw, dict) or not isinstance(raw.get("orbits"), list):
        return None
    orbits = []
    for o in raw["orbits"]:
        try:
            p = float(o["period_days"])
        except (KeyError, TypeError, ValueError):
            continue
        if not np.isfinite(p) or p <= 0:
            continue
        orbits.append(
            {
                "period_days": p,
                "source": str(o.get("source") or ""),
                "note": str(o.get("note") or ""),
                "preferred": bool(o.get("preferred")),
            }
        )
    if not orbits:
        return None
    link = str(raw.get("link") or "")
    return {
        "planet": str(raw.get("planet") or ""),
        "label": str(raw.get("label") or ""),
        "link": link if link.startswith(("https://", "http://")) else "",
        "orbits": sorted(orbits, key=lambda o: o["period_days"]),
    }
