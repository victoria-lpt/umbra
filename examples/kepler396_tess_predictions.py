"""Predicted transit times of Kepler-396 b and c to 2031 for each candidate d.

Section 20 of the research log leaves two candidate periods for the
non-transiting planet d: ~196 d (best fit and MCMC on Holczer + TESS times) and
~158 d (best profile point on Holczer + TESS times, and on Yeh et al.'s own
times). Yeh et al. (2026) publish 144 d (model 3pA2). This script integrates
each solution forward with the same TTVFast setup `TimingLikelihood` uses,
predicts b's and c's transits through 2030, and finds the future transits where
the solutions differ by more than their spread plus a TESS timing error.

Solutions:
- "196 d": the MCMC best point (kepler396_three_planet_tess_mcmc.json).
- "158 d, Holczer + TESS": the best profile point in 155-160 d
  (kepler396_period_d_profile_tess.json).
- "158 d, Yeh times": the best profile point in 155-160 d
  (kepler396_period_d_profile_yeh.json), with Yeh's times and stellar mass.
- "144 d, Yeh 3pA2": Yeh et al.'s Table 5 elements. They are astrocentric
  TTVFast elements, so they are converted to the Jacobi elements the finder's
  simulators take; omega_finder = omega_Yeh - 90 deg (the finder's observer is along
  +x, TTVFast's along +z), and the epoch of their mean anomalies (not stated in
  the paper) is found by scanning t0 for the lowest chi2 on their times. Only
  the mean anomalies of c and d are then refit. This solution fails the finder's
  conservative Hill pre-filter (c's apocentre and d's pericentre are 2.8 mutual
  Hill radii apart, below the 2 sqrt(3) = 3.46 required), so it is switched off here.

Every other profile point within --neighbour-dchi2 of a mode's best is also
predicted (no spread), to show how much the dips inside one mode disagree.

Spread (not for 3pA2): a Laplace approximation at each solution (after a short refit with all
parameters free): covariance from the residual Jacobian, inflated by chi2/dof
when that exceeds 1. The linearisation overshoots along the narrow, curved
ridges of this surface (importance weights against it leave an effective
sample size of ~2), so the covariance is shrunk by the largest factor on a grid
for which the draws' median delta-chi2 is at most the chi2_k median (k = 13
free parameters), as it would be for draws from the posterior. --draws draws
from that are propagated through the integrator. For the 196 d mode the
resulting widths are compared with the long MCMC's 68% intervals.
For the 196 d mode the Laplace widths are compared with the MCMC's 68%
intervals in the results.

Run (~1.5 min on 8 cores):
    uv run python examples/kepler396_tess_predictions.py
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field, replace
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import rebound
from astropy.table import Table
from astropy.time import Time
from scipy.stats import chi2 as chi2_dist

import ttvcompanion.simulation.nbody as nbody
from ttvcompanion.config import load_config
from ttvcompanion.data.store import load_transit_times
from ttvcompanion.domain import PlanetarySystem
from ttvcompanion.inference.likelihood import TimingLikelihood, refine
from ttvcompanion.simulation.nbody import EARTH_TO_SUN, UnstableSystemError, make_simulator
from ttvcompanion.simulation.observe import ObservationModel
from ttvcompanion.simulation.prior import CompanionPrior
from ttvcompanion.timing.ephemeris import fit_linear_ephemeris

MIN = 1440.0
TWO_PI = 2 * np.pi
DATA = Path("examples/data")
END = Time("2031-01-01").jd  # predict through 2030 (BJD ~ JD here; minutes don't matter)
START_PRED = Time("2019-01-01").jd
NOW = Time("2026-12-09").jd  # comparisons start here (date of this analysis)
TESS_SIGMA_MIN = 20.0  # typical single-transit TESS error for b and c (data: 10-40 min)

# TESS sectors with Kepler-396 (RA 296.133, Dec +48.977) on silicon, from the
# published pointings (tess.mit.edu Year 2, 4, 6 and 9 tables) and a gnomonic
# check of the camera boresights (target within the 24 x 24 deg field of view).
# The check finds every sector with a measured transit (14, 15, 41, 54, 74, 76).
# Year 9 (sectors 108-121) runs to 2027-09-19; later pointings are not published.
TESS_SECTORS = {
    14: ("2019-07-18", "2019-08-15"),
    15: ("2019-08-15", "2019-09-11"),
    40: ("2021-06-24", "2021-07-23"),  # edge of camera 2
    41: ("2021-07-23", "2021-08-20"),
    54: ("2022-07-09", "2022-08-05"),
    55: ("2022-08-05", "2022-09-01"),
    74: ("2024-01-03", "2024-01-30"),
    75: ("2024-01-30", "2024-02-26"),
    76: ("2024-02-26", "2024-03-26"),
    81: ("2024-07-15", "2024-08-10"),
    82: ("2024-08-10", "2024-09-05"),
    119: ("2027-07-03", "2027-07-29"),
    120: ("2027-07-29", "2027-08-23"),
    121: ("2027-08-23", "2027-09-19"),
}
SCHEDULE_END = Time("2027-09-19").jd

# Yeh et al. 2026 (arXiv 2611.17667), Table 5, model 3pA2:
# mass [M_earth], period [d], e cos w, e sin w, mean anomaly [deg].
YEH_3PA2 = {
    "b": (9.22, 42.9944, -0.1269, -0.0349, 261.17),
    "c": (4.18, 88.5097, -0.0725, -0.0840, 143.57),
    "d": (4.25, 144.0372, -0.147, 0.008, 146.50),
}
YEH_3PA2_CHI2 = 95.96


@dataclass
class Data:
    """One data set: config, transit files and jitter."""

    config: str
    transits: str
    companion: str
    jitter_minutes: float
    label: str


HOLCZER_TESS = Data(
    "configs/kepler396_three_planet_wide.yaml",
    "kepler396b_kepler_tess.ecsv",
    "kepler396c_kepler_tess.ecsv",
    2.75,
    "Holczer + TESS times",
)
YEH = Data(
    "configs/kepler396_three_planet_yeh.yaml",
    "kepler396b_yeh2026.ecsv",
    "kepler396c_yeh2026.ecsv",
    0.0,
    "Yeh et al. times",
)


@dataclass
class Solution:
    key: str
    label: str
    data: Data
    theta: dict[str, float]
    color: str
    t_ref: float | None = None
    skip_hill: bool = False
    spread: bool = True
    neighbours: list[dict[str, float]] = field(default_factory=list)
    note: str = ""


def make_like(data: Data, t_ref: float | None = None) -> tuple[TimingLikelihood, CompanionPrior]:
    cfg = load_config(Path(data.config))
    prior = CompanionPrior(cfg.prior)
    path = DATA / data.transits
    like = TimingLikelihood(
        load_transit_times(path),
        prior.names,
        float(Table.read(path, format="ascii.ecsv").meta["stellar_mass_msun"]),
        ObservationModel(cfg.observation).t_start if t_ref is None else t_ref,
        make_simulator("ttvfast"),
        jitter_days=data.jitter_minutes / MIN,
        companion=load_transit_times(DATA / data.companion),
    )
    return like, prior


def _hill(skip: bool) -> None:
    """Switch the finder's Hill pre-filter off (skip=True) or back on, in this process."""
    nbody.is_hill_stable = (lambda s, factor=None: True) if skip else _HILL


_HILL = nbody.is_hill_stable


def _jacobi_from_astrocentric(system: PlanetarySystem) -> PlanetarySystem:
    """The same initial state, with astrocentric elements re-expressed as Jacobi."""
    sim = rebound.Simulation()
    sim.units = ("day", "AU", "Msun")
    sim.add(m=system.star.mass_msun)
    for p in system.planets:
        sim.add(
            m=p.mass_earth * EARTH_TO_SUN,
            P=p.period_days,
            e=p.eccentricity,
            omega=p.omega,
            M=p.mean_anomaly,
            primary=sim.particles[0],
        )
    orbits = sim.orbits()  # Jacobi by default
    planets = tuple(
        replace(
            p, period_days=o.P, eccentricity=o.e, omega=o.omega % TWO_PI, mean_anomaly=o.M % TWO_PI
        )
        for p, o in zip(system.planets, orbits, strict=True)
    )
    return replace(system, planets=planets)


def yeh_3pa2_theta(like: TimingLikelihood) -> dict[str, float]:
    """The finder's theta for Yeh's 3pA2 elements at like.t_ref (see the module docstring)."""
    from ttvcompanion.domain import PlanetParams, StarParams

    planets = []
    for p in "bcd":
        m, period, ecw, esw, ma = YEH_3PA2[p]
        planets.append(
            PlanetParams(
                mass_earth=m,
                period_days=period,
                eccentricity=float(np.hypot(ecw, esw)),
                omega=float((np.arctan2(esw, ecw) - np.pi / 2) % TWO_PI),
                mean_anomaly=float(np.radians(ma)),
            )
        )
    astro = PlanetarySystem(star=StarParams(mass_msun=like.stellar_mass), planets=tuple(planets))
    jb, jc, jd = _jacobi_from_astrocentric(astro).planets
    return {
        "log10_mass_b_earth": float(np.log10(jb.mass_earth)),
        "ecc_b": jb.eccentricity,
        "omega_b": jb.omega,
        "log10_mass_c_earth": float(np.log10(jc.mass_earth)),
        "period_ratio": jc.period_days / jb.period_days,
        "ecc_c": jc.eccentricity,
        "omega_c": jc.omega,
        "mean_anomaly_c": jc.mean_anomaly,
        "log10_mass_d_earth": float(np.log10(jd.mass_earth)),
        "period_ratio_d": jd.period_days / jb.period_days,
        "ecc_d": jd.eccentricity,
        "omega_d": jd.omega,
        "mean_anomaly_d": jd.mean_anomaly,
        "period_b_offset": jb.period_days / like.ephemeris.period_days - 1.0,
    }


def fit_yeh_3pa2() -> tuple[float, dict[str, float], dict[str, Any]]:
    """Epoch scan, then a refit of c's and d's mean anomalies only."""
    _hill(True)
    scan = {}
    for t0 in np.arange(2454994.45, 2454994.5601, 0.0025):
        like, _ = make_like(YEH, float(t0))
        th = yeh_3pa2_theta(like)
        scan[float(t0)] = like.chi2(np.array([th[n] for n in like.names]))
    t0 = min(scan, key=scan.__getitem__)
    like, _ = make_like(YEH, t0)
    th = yeh_3pa2_theta(like)
    x0 = np.array([th[n] for n in like.names])
    chi2_published = like.chi2(x0)
    free = {"mean_anomaly_c", "mean_anomaly_d"}
    low = np.array(
        [v - 0.2 if n in free else v - 1e-9 for n, v in zip(like.names, x0, strict=True)]
    )
    high = np.array(
        [v + 0.2 if n in free else v + 1e-9 for n, v in zip(like.names, x0, strict=True)]
    )
    x, chi2 = refine(like, x0, low, high, max_evals=200)
    _hill(False)
    info = {
        "t0_bjd": round(t0, 4),
        "chi2_as_published": round(chi2_published, 1),
        "chi2_mean_anomalies_refit": round(float(chi2), 1),
        "chi2_published_by_yeh": YEH_3PA2_CHI2,
        "shift_mean_anomaly_c_deg": round(
            float(
                np.degrees(
                    x[like.names.index("mean_anomaly_c")] - x0[like.names.index("mean_anomaly_c")]
                )
            ),
            3,
        ),
        "shift_mean_anomaly_d_deg": round(
            float(
                np.degrees(
                    x[like.names.index("mean_anomaly_d")] - x0[like.names.index("mean_anomaly_d")]
                )
            ),
            3,
        ),
    }
    return t0, dict(zip(like.names, (float(v) for v in x), strict=True)), info


# ---------------------------------------------------------------- workers

_W: dict[str, Any] = {}


def _init(data: Data, t_ref: float | None, skip_hill: bool) -> None:
    _hill(skip_hill)
    _W["like"], _ = make_like(data, t_ref)


def predict(like: TimingLikelihood, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """All of b's and c's transit times [BJD] from t_ref to END, or None if unstable."""
    try:
        system = like.matched_system(theta)
        span = END - like.t_ref
        tb = like.simulator.transit_times(system, span, planet=0) + like.t_ref
        tc = like.simulator.transit_times(system, span, planet=1) + like.t_ref
    except UnstableSystemError:
        return None
    return tb, tc


def _predict_worker(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    return predict(_W["like"], theta)


def _eval_worker(theta: np.ndarray) -> tuple[float, tuple[np.ndarray, np.ndarray]] | None:
    """chi2 on the fitted data and the predicted times, or None if unstable."""
    like = _W["like"]
    chi2 = like.chi2(theta)
    if not np.isfinite(chi2):
        return None
    pred = predict(like, theta)
    return None if pred is None else (chi2, pred)


def _resid_worker(theta: np.ndarray) -> np.ndarray | None:
    try:
        return _W["like"].residuals(theta)
    except UnstableSystemError:
        return None


# ---------------------------------------------------------------- analysis


def laplace_cov(
    pool: Any, like: TimingLikelihood, theta: np.ndarray, low: np.ndarray, high: np.ndarray
) -> tuple[np.ndarray, float]:
    """Covariance from the residual Jacobian (central differences), and chi2/dof.

    period_b_offset is held fixed, as in the MCMC. The columns are scaled to unit
    norm before inverting: the parameters span ~6 decades in scale.
    """
    free = [i for i, name in enumerate(like.names) if name != "period_b_offset"]
    n = len(free)
    steps = 2e-5 * (high - low)
    pts = []
    for i in free:
        for sgn in (1, -1):
            x = theta.copy()
            x[i] += sgn * steps[i]
            pts.append(x)
    res = pool.map(_resid_worker, pts)
    if any(r is None for r in res):
        raise RuntimeError("unstable point in the Jacobian; try smaller steps")
    jac = np.column_stack(
        [(res[2 * k] - res[2 * k + 1]) / (2 * steps[i]) for k, i in enumerate(free)]
    )
    r0 = like.residuals(theta)
    dof = len(r0) - n
    scale = max(1.0, float(r0 @ r0) / dof)
    cov = np.zeros((len(theta), len(theta)))
    norm = np.linalg.norm(jac, axis=0)
    js = jac / norm
    cov[np.ix_(free, free)] = np.linalg.inv(js.T @ js) / np.outer(norm, norm) * scale
    return cov, scale


def evaluate(pool: Any, draws: np.ndarray, low: np.ndarray, high: np.ndarray) -> list[Any]:
    """_eval_worker over the draws; draws outside the prior box give None."""
    in_box = np.all((draws >= low) & (draws <= high), axis=1)
    ev_in = iter(pool.map(_eval_worker, list(draws[in_box])))
    return [next(ev_in) if f else None for f in in_box]


def calibrate_shrink(
    pool: Any,
    rng: np.random.Generator,
    x: np.ndarray,
    cov: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    chi2_best: float,
    scale: float,
    n: int = 48,
) -> float:
    """Largest factor s (on a grid) for which draws from N(x, s^2 cov) have a
    median delta-chi2 (tempered by `scale`) no larger than chi2_k's median, k the
    number of free parameters. Unstable or out-of-box draws count as infinite.
    """
    k = int(np.count_nonzero(np.diag(cov)))
    target = float(chi2_dist.median(k))
    for s in (1.0, 0.7, 0.5, 0.35, 0.25, 0.18, 0.12, 0.08, 0.05):
        d = rng.multivariate_normal(x, cov * s**2, size=n, method="eigh")
        ev = evaluate(pool, d, low, high)
        dchi2 = np.array([np.inf if e is None else e[0] / scale - chi2_best for e in ev])
        if np.median(dchi2) <= target:
            return s
    return 0.05


def by_epoch(times: np.ndarray, eph: Any) -> dict[int, float]:
    return {
        int(e): float(t)
        for e, t in zip(np.rint((times - eph.t0_bjd) / eph.period_days), times, strict=True)
    }


def summarise(
    preds: list[tuple[np.ndarray, np.ndarray]],
    weights: np.ndarray,
    best: tuple[np.ndarray, np.ndarray],
    ephs: tuple[Any, Any],
) -> dict[str, dict[int, tuple[float, float]]]:
    """Per planet and epoch: best-fit time and the draws' weighted standard deviation [min]."""
    out: dict[str, dict[int, tuple[float, float]]] = {}
    for k, planet in enumerate("bc"):
        b = by_epoch(best[k], ephs[k])
        draws = [by_epoch(p[k], ephs[k]) for p in preds]
        rows = {}
        for e, t in b.items():
            has = np.array([e in d for d in draws], dtype=bool)
            if has.sum() < 10 or weights[has].sum() <= 0:
                rows[e] = (t, 0.0)
                continue
            vals = np.array([d[e] for d, h in zip(draws, has, strict=True) if h])
            w = weights[has] / weights[has].sum()
            mean = float(w @ vals)
            rows[e] = (t, float(np.sqrt(w @ (vals - mean) ** 2)) * MIN)
        out[planet] = rows
    return out


def in_tess(t: float) -> int | None:
    for s, (a, b) in TESS_SECTORS.items():
        if Time(a).jd <= t <= Time(b).jd:
            return s
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--draws", type=int, default=300)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--neighbour-dchi2", type=float, default=25.0)
    ap.add_argument("--refine-evals", type=int, default=300)
    ap.add_argument("--results", type=Path, default=DATA / "kepler396_tess_predictions.json")
    ap.add_argument(
        "--plot", type=Path, default=Path("docs/images/benchmarks/kepler396_tess_predictions.png")
    )
    args = ap.parse_args()
    t0_clock = time.perf_counter()
    rng = np.random.default_rng(396)

    mcmc = json.loads((DATA / "kepler396_three_planet_tess_mcmc.json").read_text())
    prof_tess = json.loads((DATA / "kepler396_period_d_profile_tess.json").read_text())["profile"]
    prof_yeh = json.loads((DATA / "kepler396_period_d_profile_yeh.json").read_text())["profile"]

    def best_in(rows: list[dict[str, Any]], lo: float, hi: float) -> dict[str, Any]:
        ok = [r for r in rows if r["chi2"] is not None and lo <= r["period_d_days"] <= hi]
        return min(ok, key=lambda r: r["chi2"])

    def neighbours(
        rows: list[dict[str, Any]], lo: float, hi: float, best: dict[str, Any]
    ) -> list[dict[str, float]]:
        return [
            r["theta"]
            for r in rows
            if r["chi2"] is not None
            and lo <= r["period_d_days"] <= hi
            and r is not best
            and r["chi2"] <= best["chi2"] + args.neighbour_dchi2
        ]

    b158t = best_in(prof_tess, 155, 160)
    b158y = best_in(prof_yeh, 155, 160)
    b196 = best_in(prof_tess, 190, 200)
    print("fitting Yeh 3pA2 phases ...", flush=True)
    t0_yeh, th_yeh, yeh_info = fit_yeh_3pa2()
    print(json.dumps(yeh_info), flush=True)
    solutions = [
        Solution(
            "d196",
            "d at ~196 d (Holczer + TESS, MCMC best)",
            HOLCZER_TESS,
            mcmc["best_theta"],
            "#3b4fd8",
            neighbours=[b196["theta"], *neighbours(prof_tess, 190, 200, b196)],
        ),
        Solution(
            "d158_tess",
            f"d at ~158 d (Holczer + TESS, profile {b158t['period_d_days']} d)",
            HOLCZER_TESS,
            b158t["theta"],
            "#d8873b",
            neighbours=neighbours(prof_tess, 150, 160, b158t),
        ),
        Solution(
            "d158_yeh",
            f"d at ~158 d (Yeh times, profile {b158y['period_d_days']} d)",
            YEH,
            b158y["theta"],
            "#2a9d4b",
            neighbours=neighbours(prof_yeh, 150, 160, b158y),
        ),
        Solution(
            "d144_yeh3pA2",
            "d at 144 d (Yeh et al. 3pA2)",
            YEH,
            th_yeh,
            "#d83b3b",
            t_ref=t0_yeh,
            skip_hill=True,
            spread=False,
            note="Table 5 elements, astrocentric -> Jacobi; only c's and d's mean anomalies refit; "
            "no spread (not a minimum of chi2 here, and its Laplace covariance is degenerate)",
        ),
    ]

    obs = {
        "b": load_transit_times(DATA / HOLCZER_TESS.transits),
        "c": load_transit_times(DATA / HOLCZER_TESS.companion),
    }
    ephs = (fit_linear_ephemeris(obs["b"]), fit_linear_ephemeris(obs["c"]))
    obs_yeh = {
        "b": load_transit_times(DATA / YEH.transits),
        "c": load_transit_times(DATA / YEH.companion),
    }

    results: dict[str, Any] = {
        "target": "Kepler-396: predicted transit times of b and c to 2030, per candidate d",
        "reference_ephemeris": {
            p: {"t0_bjd": e.t0_bjd, "period_days": e.period_days}
            for p, e in zip("bc", ephs, strict=True)
        },
        "tess_sectors_on_silicon": {str(k): v for k, v in TESS_SECTORS.items()},
        "tess_schedule_published_to": "2027-09-19 (end of sector 121, Year 9)",
        "tess_sigma_minutes_assumed": TESS_SIGMA_MIN,
        "yeh_3pA2": yeh_info,
        "solutions": {},
    }
    summaries: dict[str, Any] = {}
    neighbour_preds: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for sol in solutions:
        _hill(sol.skip_hill)
        like, prior = make_like(sol.data, sol.t_ref)
        names = like.names
        low, high = prior.theta_bounds.low.copy(), prior.theta_bounds.high.copy()
        x0 = np.array([sol.theta[n] for n in names])
        low, high = np.minimum(low, x0 - 1e-6), np.maximum(high, x0 + 1e-6)
        chi2_0 = like.chi2(x0)
        if sol.key == "d144_yeh3pA2":
            x, chi2 = x0, chi2_0  # keep Yeh's elements; only the phases were refit
        else:
            x, chi2 = refine(like, x0, low, high, max_evals=args.refine_evals)
            x, chi2 = (x, chi2) if chi2 < chi2_0 else (x0, chi2_0)
        print(
            f"{sol.key}: chi2 {chi2_0:.1f} -> {chi2:.1f} ({len(like.sigma_all)} times)", flush=True
        )
        with Pool(
            args.workers, initializer=_init, initargs=(sol.data, sol.t_ref, sol.skip_hill)
        ) as pool:
            shrink = float("nan")
            if sol.spread:
                cov, scale = laplace_cov(pool, like, x, low, high)
                shrink = calibrate_shrink(pool, rng, x, cov, low, high, chi2 / scale, scale)
                cov = cov * shrink**2
                draws = rng.multivariate_normal(x, cov, size=args.draws, method="eigh")
            else:
                cov, scale, draws = np.zeros((len(x), len(x))), float("nan"), np.empty((0, len(x)))
            evals = evaluate(pool, draws, low, high)
            nb_raw = pool.map(
                _predict_worker, [np.array([t[n] for n in names]) for t in sol.neighbours]
            )
        best = predict(like, x)
        assert best is not None
        ok = [k for k, ev in enumerate(evals) if ev is not None]
        preds = [evals[k][1] for k in ok]
        weights = np.full(len(ok), 1.0 / max(len(ok), 1))
        dchi2 = np.array([evals[k][0] for k in ok]) / (1.0 if np.isnan(scale) else scale) - chi2 / (
            1.0 if np.isnan(scale) else scale
        )
        neighbour_preds[sol.key] = [p for p in nb_raw if p is not None]
        summ = summarise(preds, weights, best, ephs)
        summaries[sol.key] = summ
        sd = np.sqrt(np.diag(cov))
        t = dict(zip(names, x, strict=True))
        entry: dict[str, Any] = {
            "label": sol.label,
            "data": sol.data.label,
            "jitter_minutes": sol.data.jitter_minutes,
            "chi2": round(float(chi2), 2),
            "n_times": len(like.sigma_all),
            "laplace_scale_chi2_per_dof": None if np.isnan(scale) else round(scale, 3),
            "draws_stable": f"{len(preds)}/{args.draws}",
            "laplace_shrink": None if np.isnan(shrink) else round(shrink, 3),
            "draws_median_dchi2": round(float(np.median(dchi2)), 1) if len(dchi2) else None,
            "masses_earth": {p: round(10 ** t[f"log10_mass_{p}_earth"], 2) for p in "bcd"},
            "period_d_days": round(
                t["period_ratio_d"] * like.ephemeris.period_days * (1 + t["period_b_offset"]), 3
            ),
            "ecc": {p: round(t[f"ecc_{p}"], 3) for p in "bcd"},
            "calibrated_laplace_sd": {n: float(f"{s:.3g}") for n, s in zip(names, sd, strict=True)},
            "n_neighbours": len(neighbour_preds[sol.key]),
            "theta": {n: float(v) for n, v in t.items()},
            "predicted": {
                planet: [
                    {
                        "epoch": e,
                        "bjd": round(tt, 5),
                        "utc": Time(tt, format="jd").iso[:16],
                        "sigma_min": round(s, 1),
                        "tess_sector": in_tess(tt),
                    }
                    for e, (tt, s) in sorted(summ[planet].items())
                    if tt >= START_PRED
                ]
                for planet in "bc"
            },
        }
        if sol.note:
            entry["note"] = sol.note
        if sol.key == "d196" and ok:
            dk = draws[ok]
            wsd = np.sqrt(weights @ (dk - weights @ dk) ** 2)
            entry["mcmc_68_halfwidth_vs_calibrated_laplace_sd_vs_draws_sd"] = {
                n: [
                    round((v[2] - v[1]) / 2, 5),
                    float(f"{sd[names.index(n)]:.3g}"),
                    float(f"{wsd[names.index(n)]:.3g}"),
                ]
                for n, v in mcmc["theta_median_16_84"].items()
                if n in names
            }
        results["solutions"][sol.key] = entry
    _hill(False)

    # Where do the solutions differ? Pairwise, per future transit.
    keys = [s.key for s in solutions]
    comparisons = []
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            for planet in "bc":
                rows = []
                for e, (ta, sa) in summaries[a][planet].items():
                    if e not in summaries[b][planet] or ta < NOW:
                        continue
                    tb, sb = summaries[b][planet][e]
                    diff = (ta - tb) * MIN
                    sig = float(np.sqrt(sa**2 + sb**2 + TESS_SIGMA_MIN**2))
                    rows.append((e, ta, diff, sig))
                sep = [r for r in rows if abs(r[2]) > 3 * r[3]]
                tess = [r for r in rows if in_tess(r[1]) is not None]
                comparisons.append(
                    {
                        "pair": f"{a} vs {b}",
                        "planet": planet,
                        "first_3sigma_epoch": None if not sep else sep[0][0],
                        "first_3sigma_utc": None
                        if not sep
                        else Time(sep[0][1], format="jd").iso[:10],
                        "n_3sigma_to_2030": len(sep),
                        "tess_sector_transits": [
                            {
                                "sector": in_tess(r[1]),
                                "epoch": r[0],
                                "utc": Time(r[1], format="jd").iso[:16],
                                "diff_min": round(r[2], 1),
                                "sigma_min": round(r[3], 1),
                            }
                            for r in tess
                        ],
                        "max_abs_diff_min_to_2030": round(max(abs(r[2]) for r in rows), 1)
                        if rows
                        else None,
                    }
                )
    results["comparisons"] = comparisons
    results["seconds"] = round(time.perf_counter() - t0_clock, 1)
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(results, indent=1) + "\n")
    for c in comparisons:
        late = [
            (r["sector"], r["diff_min"], r["sigma_min"])
            for r in c["tess_sector_transits"]
            if r["sector"] >= 119
        ]
        print(
            f"{c['pair']:28s} {c['planet']}: first 3-sigma {c['first_3sigma_utc']}, "
            f"max |diff| {c['max_abs_diff_min_to_2030']} min, TESS S119-121: {late}"
        )

    plot(args.plot, solutions, summaries, neighbour_preds, ephs, obs, obs_yeh)


def plot(
    path: Path,
    solutions: list[Solution],
    summaries: dict[str, Any],
    neighbour_preds: dict[str, list[tuple[np.ndarray, np.ndarray]]],
    ephs: tuple[Any, Any],
    obs: dict[str, Any],
    obs_yeh: dict[str, Any],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def year(t: np.ndarray | float) -> Any:
        return 2000.0 + (np.asarray(t) - 2451544.5) / 365.25

    def oc(t: float, e: int, eph: Any) -> float:
        return float((t - eph.t0_bjd - e * eph.period_days) * 24.0)

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for ax, (k, planet) in zip(axes, enumerate("bc"), strict=True):
        eph = ephs[k]
        for s, (a, b) in TESS_SECTORS.items():
            ax.axvspan(year(Time(a).jd), year(Time(b).jd), color="0.85", lw=0, zorder=0)
            if s >= 119:
                ax.axvspan(year(Time(a).jd), year(Time(b).jd), color="#f2d16b", lw=0, zorder=0)
        ax.axvline(year(SCHEDULE_END), color="0.5", ls=":", lw=1)
        for sol in solutions:
            rows = sorted(summaries[sol.key][planet].items())
            e = np.array([r[0] for r in rows])
            t = np.array([r[1][0] for r in rows])
            s = np.array([r[1][1] for r in rows]) / 60.0
            y = np.array([oc(tt, ee, eph) for tt, ee in zip(t, e, strict=True)])
            ax.plot(year(t), y, "-", color=sol.color, lw=1.4, label=sol.label)
            ax.fill_between(year(t), y - 2 * s, y + 2 * s, color=sol.color, alpha=0.2, lw=0)
            for p in neighbour_preds[sol.key]:
                tn = p[k]
                en = np.rint((tn - eph.t0_bjd) / eph.period_days)
                ax.plot(
                    year(tn),
                    [oc(a, b, eph) for a, b in zip(tn, en, strict=True)],
                    "-",
                    color=sol.color,
                    lw=0.5,
                    alpha=0.5,
                )
        for data, mk, lab in ((obs, "o", "Holczer + TESS"), (obs_yeh, "s", "Yeh et al.")):
            d = data[planet]
            ax.errorbar(
                year(d.times_bjd),
                [oc(a, b, eph) for a, b in zip(d.times_bjd, d.epochs, strict=True)],
                yerr=d.sigma_days * 24,
                fmt=mk,
                ms=3,
                color="k" if mk == "o" else "0.5",
                mfc="none" if mk == "s" else "k",
                lw=0.8,
                label=f"observed ({lab})",
                zorder=5,
            )
        ax.set_ylabel(f"O-C of {planet} [h]")
        ax.set_title(f"Kepler-396 {planet}", fontsize=10, loc="left")
    axes[0].legend(fontsize=7, ncol=2, loc="lower left")
    axes[1].set_xlabel("year (grey: TESS sectors with Kepler-396; yellow: sectors 119-121, 2027)")
    fig.suptitle(
        "Kepler-396: predicted O-C per candidate d\n(bands: 2-sigma calibrated Laplace "
        "spread, a lower bound; thin lines: other profile dips)",
        fontsize=11,
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)


if __name__ == "__main__":
    main()
