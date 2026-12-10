"""Sizing check for transit duration variations (TDVs): is there enough signal?

PR 0 of the TDV design (docs/design/tdv.md). Two parts, no training:

1. **Observed TDVs** (Holczer et al. 2016, table3). Per KOI: how many rows
   carry a TDV, how many are flagged (`f_TDV = *`, `Out != 0`, `Over = 1`),
   chi2 of the usable TDVs about their weighted mean, and the amplitude of a
   sinusoid at the TTV super-period (with a constant and a linear trend).

2. **Predicted TDVs** from short REBOUND runs over the Kepler baseline, for
   several mass / eccentricity solutions. Only the sky-velocity part is
   computed (impact parameter b = 0): D_n is proportional to 1 / v_n, so
   TDV_n = (1/v_n) / mean(1/v) - 1. The same sinusoid fit gives the predicted
   amplitude. For b > 0 the amplitude is multiplied by about
   1 - b^2 / ((1+p)^2 - b^2) (design, section 2).

The forced eccentricity, and with it the TDV, should scale with the
perturber's mass and hardly depend on the free eccentricity. Runs with
eccentric orbits at several pericentres check that.

Run (light: a few seconds of one core):
    uv run python examples/tdv_sizing.py --results examples/data/tdv_sizing.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.table import Table
from scipy.stats import chi2 as chi2_dist

from ttvcompanion.data.catalogs import HOLCZER_2016_TIMES, HOLCZER_OFFSET, fetch_vizier
from ttvcompanion.data.store import load_transit_times
from ttvcompanion.domain import FloatArray, PlanetarySystem
from ttvcompanion.simulation.nbody import ReboundSimulator, UnstableSystemError, is_hill_stable
from ttvcompanion.simulation.prior import to_system
from ttvcompanion.timing.ephemeris import fit_linear_ephemeris

KEPLER_START, KEPLER_END = 2454953.5, 2456424.0  # Q0-Q17, as in configs/kepler88.yaml
EXAMPLES = Path("examples/data")


# --------------------------------------------------------------------------
# Part 1: Holczer TDVs
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ObservedTDV:
    t_bjd: FloatArray
    tdv: FloatArray
    sigma: FloatArray
    counts: dict[str, int]


def holczer_tdv(koi: str, cache: Path) -> ObservedTDV:
    """Usable Holczer TDVs of one KOI: f_TDV != '*', Out == 0, Over == 0."""
    t: Table = fetch_vizier(HOLCZER_2016_TIMES, {"KOI": koi}, cache)
    tdv = np.asarray(t["TDV"], dtype=np.float64)
    err = np.asarray(t["e_TDV"], dtype=np.float64)
    flag = np.array([str(f).strip() == "*" for f in t["f_TDV"]])
    out = np.nan_to_num(np.asarray(t["Out"], dtype=np.float64)) != 0
    over = np.nan_to_num(np.asarray(t["Over"], dtype=np.float64)) != 0
    has = np.isfinite(tdv) & np.isfinite(err) & (err > 0)
    ok = has & ~flag & ~out & ~over
    t_bjd = np.asarray(t["tn"], dtype=np.float64) + HOLCZER_OFFSET
    counts = {
        "rows": len(t),
        "with_tdv": int(has.sum()),
        "f_tdv": int((has & flag).sum()),
        "out": int((has & out).sum()),
        "over": int((has & over).sum()),
        "used": int(ok.sum()),
    }
    return ObservedTDV(t_bjd[ok], tdv[ok], err[ok], counts)


def scatter_stats(obs: ObservedTDV) -> dict[str, float]:
    w = 1.0 / obs.sigma**2
    mean = float(np.sum(w * obs.tdv) / np.sum(w))
    chi2 = float(np.sum(((obs.tdv - mean) / obs.sigma) ** 2))
    dof = len(obs.tdv) - 1
    rms = float(np.sqrt(np.mean((obs.tdv - mean) ** 2)))
    med = float(np.median(obs.sigma))
    return {
        "weighted_mean": mean,
        "chi2": chi2,
        "dof": dof,
        "p_value": float(chi2_dist.sf(chi2, dof)),
        "rms": rms,
        "median_sigma": med,
        "excess_rms": float(np.sqrt(max(rms**2 - float(np.mean(obs.sigma**2)), 0.0))),
    }


def fit_amplitude(
    t: FloatArray, y: FloatArray, sigma: FloatArray, p_ttv: float
) -> tuple[float, float]:
    """Amplitude (and 1-sigma) of a sinusoid at p_ttv, fitted with a constant and a line."""
    x = 2 * np.pi * (t - t.mean()) / p_ttv
    design = np.column_stack([np.ones_like(t), (t - t.mean()) / np.ptp(t), np.sin(x), np.cos(x)])
    w = 1.0 / sigma**2
    cov = np.linalg.inv(design.T @ (design * w[:, None]))
    coef = cov @ (design.T @ (w * y))
    a, b = coef[2], coef[3]
    amp = float(np.hypot(a, b))
    # Error of the amplitude, propagated (falls back to the mean variance near zero).
    if amp > 0:
        g = np.array([a, b]) / amp
        var = float(g @ cov[2:, 2:] @ g)
    else:
        var = float(np.trace(cov[2:, 2:]) / 2)
    return amp, float(np.sqrt(var))


# --------------------------------------------------------------------------
# Part 2: REBOUND sky velocities at transit
# --------------------------------------------------------------------------


def transit_speeds(
    system: PlanetarySystem, span_days: float, planet: int
) -> tuple[FloatArray, FloatArray]:
    """Mid-transit times and sky-plane speeds of one planet (edge-on, observer along +x).

    Same crossing search as `ReboundSimulator.transit_times`, also recording
    sqrt(vy^2 + vz^2) of the planet relative to the star at each transit.
    """
    if not is_hill_stable(system):
        raise UnstableSystemError("fails Hill stability criterion")
    sim = ReboundSimulator()._build(system)
    star, body = sim.particles[0], sim.particles[1 + planet]
    dt = system.planets[planet].period_days / 20
    times: list[float] = []
    speeds: list[float] = []
    while sim.t < span_days:
        y_old = body.y - star.y
        sim.integrate(sim.t + dt)
        if y_old < 0.0 <= body.y - star.y and body.x - star.x > 0.0:
            for _ in range(10):
                step = -(body.y - star.y) / (body.vy - star.vy)
                sim.integrate(sim.t + step)
                if abs(step) < 1e-7:
                    break
            if 0.0 <= sim.t <= span_days:
                times.append(float(sim.t))
                speeds.append(float(np.hypot(body.vy - star.vy, body.vz - star.vz)))
            sim.integrate(sim.t + dt / 2)
    return np.asarray(times), np.asarray(speeds)


def predicted_amplitude(system: PlanetarySystem, planet: int, p_ttv: float) -> float:
    span = KEPLER_END - KEPLER_START
    t, v = transit_speeds(system, span, planet)
    d = 1.0 / v
    tdv = d / d.mean() - 1.0
    amp, _ = fit_amplitude(t, tdv, np.ones_like(t), p_ttv)
    return amp


@dataclass(frozen=True)
class Solution:
    label: str
    m_b: float  # Earth masses
    m_c: float
    e_b: float
    e_c: float
    source: str


def system_for(
    sol: Solution,
    p_b: float,
    ratio: float,
    m_star: float,
    omega_b: float,
    omega_c: float,
    mean_c: float,
) -> PlanetarySystem:
    theta = np.array(
        [np.log10(sol.m_c), ratio, sol.e_c, omega_c, mean_c, np.log10(sol.m_b), sol.e_b, omega_b]
    )
    return to_system(theta, np.array([p_b, m_star]))


def amplitudes_for(
    sol: Solution, p_b: float, ratio: float, m_star: float, p_ttv: float, n_omega: int
) -> dict[str, dict[str, float]]:
    """Predicted TDV amplitude of b and c: median and range over pericentre angles."""
    out: dict[str, dict[str, float]] = {}
    omegas = np.linspace(0.0, 2 * np.pi, n_omega, endpoint=False)
    for planet, name in ((0, "b"), (1, "c")):
        amps = []
        for k, om in enumerate(omegas):
            system = system_for(sol, p_b, ratio, m_star, om, om + 2.0, 1.0 + k)
            try:
                amps.append(predicted_amplitude(system, planet, p_ttv))
            except UnstableSystemError:
                continue
        a = np.asarray(amps, dtype=np.float64)
        out[name] = (
            {"median": float(np.median(a)), "min": float(np.min(a)), "max": float(np.max(a))}
            if len(a)
            else {"median": float("nan"), "min": float("nan"), "max": float("nan")}
        )
    return out


# --------------------------------------------------------------------------
# Targets
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Target:
    name: str
    kois: dict[str, str]  # planet -> KOI
    times_b: Path
    times_c: Path | None
    p_c: float | None  # companion period when it does not transit (days)
    solutions: tuple[Solution, ...]


KEPLER88 = Target(
    name="Kepler-88",
    kois={"b": "142.01"},
    times_b=EXAMPLES / "kepler88b.ecsv",
    times_c=None,
    p_c=22.2755,  # the finder's MCMC (research log, section 10)
    solutions=(
        Solution("finder MCMC", 11.3, 211.9, 0.0555, 0.0581, "research log, section 10"),
        Solution("MCMC masses, circular", 11.3, 211.9, 0.0, 0.0, "free e removed"),
        Solution("half the mass of c", 11.3, 106.0, 0.0555, 0.0581, "scaling check"),
    ),
)

KEPLER396 = Target(
    name="Kepler-396",
    kois={"b": "2672.02", "c": "2672.01"},
    times_b=EXAMPLES / "kepler396b.ecsv",
    times_c=EXAMPLES / "kepler396c.ecsv",
    p_c=None,
    solutions=(
        Solution("valley, low end", 3.0, 2.4, 0.15, 0.08, "nested sampling, section 19"),
        Solution("valley, low end, circular", 3.0, 2.4, 0.0, 0.0, "free e removed"),
        Solution("valley, 10 / 10", 10.0, 10.0, 0.04, 0.02, "mass profile, section 19"),
        Solution("Yeh et al. 2026 (3pA2)", 9.2, 4.2, 0.02, 0.02, "b and c only"),
        Solution("three-planet best, + TESS", 6.1, 4.1, 0.02, 0.02, "section 20, b and c only"),
        Solution("published (Xie 2014)", 75.5, 17.9, 0.0, 0.0, "zero free e"),
    ),
)


def mean_period(path: Path) -> tuple[float, float]:
    tt = load_transit_times(path)
    meta = Table.read(path, format="ascii.ecsv").meta
    return fit_linear_ephemeris(tt).period_days, float(meta["stellar_mass_msun"])


def size_target(target: Target, cache: Path, n_omega: int) -> dict[str, object]:
    p_b, m_star = mean_period(target.times_b)
    p_c = mean_period(target.times_c)[0] if target.times_c is not None else target.p_c
    assert p_c is not None
    ratio = p_c / p_b
    j = round(1.0 / (ratio - 1.0)) + 1  # first-order j:(j-1)
    p_ttv = 1.0 / abs(j / p_c - (j - 1) / p_b)

    observed: dict[str, object] = {}
    for planet, koi in target.kois.items():
        obs = holczer_tdv(koi, cache)
        amp, amp_err = fit_amplitude(obs.t_bjd, obs.tdv, obs.sigma, p_ttv)
        observed[planet] = {
            "koi": koi,
            **obs.counts,
            **scatter_stats(obs),
            "amplitude": amp,
            "amplitude_sigma": amp_err,
        }

    predicted = []
    for sol in target.solutions:
        amps = amplitudes_for(sol, p_b, ratio, m_star, p_ttv, n_omega)
        row: dict[str, object] = {"label": sol.label, "source": sol.source, **sol.__dict__}
        for planet, a in amps.items():
            row[f"amp_{planet}"] = a
            if planet in observed:
                o = observed[planet]
                assert isinstance(o, dict)
                row[f"snr_{planet}"] = a["median"] / float(o["amplitude_sigma"])
        predicted.append(row)

    return {
        "target": target.name,
        "period_b_days": p_b,
        "period_c_days": p_c,
        "stellar_mass_msun": m_star,
        "resonance": f"{j}:{j - 1}",
        "super_period_days": p_ttv,
        "observed": observed,
        "predicted": predicted,
    }


def print_report(res: dict[str, object]) -> None:
    print(
        f"\n=== {res['target']}  ({res['resonance']}, "
        f"super-period {res['super_period_days']:.0f} d)"
    )
    observed = res["observed"]
    assert isinstance(observed, dict)
    for planet, o in observed.items():
        print(
            f"  {planet} (KOI-{o['koi']}): {o['used']}/{o['with_tdv']} TDVs used "
            f"(f_TDV {o['f_tdv']}, Out {o['out']}, Over {o['over']}); "
            f"chi2 {o['chi2']:.1f}/{o['dof']} (p {o['p_value']:.1e}); "
            f"median sigma {o['median_sigma']:.4f}; "
            f"amplitude at super-period {o['amplitude']:.4f} +/- {o['amplitude_sigma']:.4f}"
        )
    predicted = res["predicted"]
    assert isinstance(predicted, list)
    print(
        "  predicted TDV amplitude (b = 0), median [range over pericentres]; S/N vs observed sigma:"
    )
    for row in predicted:
        parts = []
        for planet in ("b", "c"):
            a = row[f"amp_{planet}"]
            snr = row.get(f"snr_{planet}")
            s = f"{planet} {a['median']:.5f} [{a['min']:.5f}-{a['max']:.5f}]"
            if snr is not None:
                s += f" S/N {snr:.1f}"
            parts.append(s)
        print(
            f"    {row['label']:<28} m_b {row['m_b']:>5} m_c {row['m_c']:>6}: " + "; ".join(parts)
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", type=Path, default=Path("data/raw/cache"))
    ap.add_argument("--n-omega", type=int, default=4, help="pericentre angles per solution")
    ap.add_argument("--results", type=Path, default=None)
    args = ap.parse_args()

    results = [size_target(t, args.cache, args.n_omega) for t in (KEPLER88, KEPLER396)]
    for res in results:
        print_report(res)
    if args.results:
        args.results.parent.mkdir(parents=True, exist_ok=True)
        args.results.write_text(json.dumps(results, indent=2) + "\n")
        print(f"\nsaved to {args.results}")


if __name__ == "__main__":
    main()
