"""Physics check: let the exact likelihood decide between the network's modes.

The network posterior is calibrated but coarse: on Kepler-88 it cannot tell
the 2:1 solution from 3:1 (README sections 6 and 9). The exact timing
likelihood can. This module turns the network's draws into a verdict:

  1. compute the exact chi2 of every draw,
  2. group draws by period-ratio family (2:1, 5:2, 3:1, other),
  3. refine the best few draws of each family with a local fit,
  4. compare families by their best chi2.

Verdict rules (N = number of transits, k = free parameters):
  - a family *fits* when its chi2 is consistent with noise, i.e. the chance of
    a chi2 at least this large is above `p_min` for N - k degrees of freedom;
  - another family is *excluded* when its best chi2 is worse than the best
    family's by more than `delta_chi2` (default 25, roughly "5 sigma" for one
    parameter);
  - "confirmed": the best family fits and every other family is excluded;
  - "ambiguous": some other family is within `delta_chi2`;
  - "poor fit": even the best family does not fit; something the simulator
    does not model (e.g. another planet) is likely in the data.

Jitter mode (`jitter=True`): quoted error bars are often too small. Each
family's best fit then also fits an extra error s added in quadrature to every
sigma, and families are compared by -2 log L (which, unlike chi2, charges for
inflating the errors). Whether the best family "fits" is then decided by the
residuals' shape instead of chi2: if they still contain a periodic signal
(Lomb-Scargle false-alarm probability < `p_min`), something is unmodelled;
if they look like white noise, the error bars were simply optimistic.

No torch here: callers pass posterior samples as plain arrays.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import Executor, ProcessPoolExecutor
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np
from scipy.stats import chi2 as chi2_dist

from umbra.config import ExperimentConfig
from umbra.domain import FloatArray, TransitTimes
from umbra.inference.likelihood import (
    RESONANCES,
    TimingLikelihood,
    chi2_many,
    fit_jitter,
    mode_of,
    refine,
    residual_fap,
)
from umbra.simulation.nbody import make_simulator
from umbra.simulation.observe import ObservationModel
from umbra.simulation.prior import DERIVED_NAMES, CompanionPrior, PriorBounds

FAMILIES: tuple[str, ...] = (*RESONANCES, "other")


class Verdict(StrEnum):
    CONFIRMED = "confirmed"
    AMBIGUOUS = "ambiguous"
    POOR_FIT = "poor fit"


class FamilyStatus(StrEnum):
    BEST = "best"
    ALLOWED = "allowed"  # within delta_chi2 of the best
    EXCLUDED = "excluded"
    EMPTY = "no draws"


@dataclass(frozen=True, slots=True)
class FamilyFit:
    name: str
    network_fraction: float  # share of network draws in this family
    best_draw_chi2: float  # best chi2 among the raw draws (inf if none)
    chi2: float  # after local refinement (inf if no draws)
    theta: FloatArray | None  # refined parameters
    status: FamilyStatus
    jitter_minutes: float = 0.0  # fitted extra error (jitter mode only)
    neg2_log_like: float | None = None  # what families are compared by in jitter mode


@dataclass(frozen=True, slots=True)
class CheckResult:
    families: list[FamilyFit]
    verdict: Verdict
    best: str
    n_transits: int
    dof: int
    p_value: float  # chance of a chi2 >= the best family's under pure noise
    delta_chi2: float
    names: tuple[str, ...] = field(default=())
    jitter: bool = False
    residual_fap: float | None = None  # periodic signal left in the best fit's residuals

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CheckResult:
        """Inverse of `to_dict` (reads an `umbra infer --report` file)."""
        rows = d["families"]
        names = tuple(next(r["theta"] for r in rows if r["theta"] is not None))

        def num(x: float | None) -> float:
            return float("inf") if x is None else float(x)

        return cls(
            families=[
                FamilyFit(
                    name=r["name"],
                    network_fraction=float(r["network_fraction"]),
                    best_draw_chi2=num(r["best_draw_chi2"]),
                    chi2=num(r["chi2"]),
                    theta=None
                    if r["theta"] is None
                    else np.array([r["theta"][n] for n in names], dtype=float),
                    status=FamilyStatus(r["status"]),
                    jitter_minutes=float(r.get("jitter_minutes", 0.0)),
                    neg2_log_like=r.get("neg2_log_like"),
                )
                for r in rows
            ],
            verdict=Verdict(d["verdict"]),
            best=d["best_family"],
            n_transits=int(d["n_transits"]),
            dof=int(d["dof"]),
            p_value=float(d["best_p_value"]),
            delta_chi2=float(d["delta_chi2_threshold"]),
            names=names,
            jitter=bool(d.get("jitter", False)),
            residual_fap=d.get("residual_fap"),
        )

    def to_dict(self) -> dict[str, object]:
        def num(x: float | None) -> float | None:
            return round(float(x), 2) if x is not None and np.isfinite(x) else None

        rows: list[dict[str, object]] = []
        for f in self.families:
            row: dict[str, object] = {
                "name": f.name,
                "network_fraction": round(f.network_fraction, 4),
                "best_draw_chi2": num(f.best_draw_chi2),
                "chi2": num(f.chi2),
                "status": f.status.value,
                "theta": None
                if f.theta is None
                else {n: float(v) for n, v in zip(self.names, f.theta, strict=True)},
            }
            if self.jitter:
                row["jitter_minutes"] = round(f.jitter_minutes, 3)
                row["neg2_log_like"] = num(f.neg2_log_like)
            rows.append(row)
        out: dict[str, object] = {
            "verdict": self.verdict.value,
            "best_family": self.best,
            "n_transits": self.n_transits,
            "dof": self.dof,
            "best_p_value": float(self.p_value),
            "delta_chi2_threshold": self.delta_chi2,
            "families": rows,
        }
        if self.residual_fap is not None:
            out["residual_fap"] = float(self.residual_fap)
        if self.jitter:
            out["jitter"] = True
        return out


def judge(
    chi2_by_family: dict[str, float],
    n_transits: int,
    n_free: int,
    delta_chi2: float = 25.0,
    p_min: float = 1e-3,
    fap: float | None = None,
) -> tuple[Verdict, str, dict[str, FamilyStatus], float, int]:
    """Verdict, best family, per-family status, best p-value and dof (pure function).

    `chi2_by_family` may hold -2 log L instead (jitter mode); then pass the
    residuals' false-alarm probability as `fap`, which replaces the chi2 p-value.
    """
    finite = {k: v for k, v in chi2_by_family.items() if np.isfinite(v)}
    if not finite:
        raise ValueError("no family has a finite chi2")
    best = min(finite, key=finite.__getitem__)
    dof = max(1, n_transits - n_free)
    p = float(chi2_dist.sf(finite[best], dof)) if fap is None else fap
    status: dict[str, FamilyStatus] = {}
    for name, c in chi2_by_family.items():
        if not np.isfinite(c):
            status[name] = FamilyStatus.EMPTY
        elif name == best:
            status[name] = FamilyStatus.BEST
        elif c - finite[best] <= delta_chi2:
            status[name] = FamilyStatus.ALLOWED
        else:
            status[name] = FamilyStatus.EXCLUDED
    if p < p_min:
        verdict = Verdict.POOR_FIT
    elif any(s is FamilyStatus.ALLOWED for s in status.values()):
        verdict = Verdict.AMBIGUOUS
    else:
        verdict = Verdict.CONFIRMED
    return verdict, best, status, p, dof


def check_families(
    like: TimingLikelihood,
    samples: FloatArray,
    bounds: PriorBounds,
    *,
    starts: int = 8,
    max_draws: int = 5000,
    workers: int = 1,
    delta_chi2: float = 25.0,
    p_min: float = 1e-3,
    seed: int = 0,
    jitter: bool = False,
) -> CheckResult:
    """Run the physics check on network draws (see module docstring)."""
    if like.companion is not None:
        raise ValueError("with the companion's transit times, use joint_fit")
    rng = np.random.default_rng(seed)
    if len(samples) > max_draws:
        samples = samples[rng.choice(len(samples), max_draws, replace=False)]
    names = like.names
    chi2 = chi2_many(like, samples, n_workers=workers)
    labels = mode_of(samples[:, names.index("period_ratio")])
    picks: dict[str, Sequence[int]] = {}
    for fam in FAMILIES:
        sel = np.flatnonzero((labels == fam) & np.isfinite(chi2))
        picks[fam] = sel[np.argsort(chi2[sel])][:starts].tolist()

    refined: dict[str, list[tuple[FloatArray, float]]]
    if workers > 1:
        pool: Executor = ProcessPoolExecutor(max_workers=workers)
        with pool:
            futures = {
                f: [pool.submit(refine, like, samples[i], bounds.low, bounds.high) for i in idx]
                for f, idx in picks.items()
            }
            refined = {f: [fu.result() for fu in fs] for f, fs in futures.items()}
    else:
        refined = {
            f: [refine(like, samples[i], bounds.low, bounds.high) for i in idx]
            for f, idx in picks.items()
        }

    best_fit: dict[str, tuple[FloatArray | None, float]] = {}
    for fam in FAMILIES:
        if refined[fam]:
            theta, c = min(refined[fam], key=lambda r: r[1])
            best_fit[fam] = (theta, c)
        else:
            best_fit[fam] = (None, float("inf"))
    n_free = sum(n not in DERIVED_NAMES for n in names)

    jit: dict[str, tuple[FloatArray, float, float]] = {}  # family -> theta, s [d], -2 log L
    if jitter:
        todo = {f: th for f, (th, c) in best_fit.items() if th is not None and np.isfinite(c)}
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as jpool:
                jf = {f: jpool.submit(_jitter_fit, like, th, bounds) for f, th in todo.items()}
                jit = {f: fu.result() for f, fu in jf.items()}
        else:
            jit = {f: _jitter_fit(like, th, bounds) for f, th in todo.items()}
        scores = {f: jit[f][2] if f in jit else float("inf") for f in FAMILIES}
    else:
        scores = {f: c for f, (_, c) in best_fit.items()}

    top = min(scores, key=scores.__getitem__)
    top_theta: FloatArray | None
    if jitter:
        top_like, top_theta = like.with_jitter(jit[top][1]), jit[top][0]
    else:
        top_like, top_theta = like, best_fit[top][0]
    assert top_theta is not None
    fap = residual_fap(
        like.transits.times_bjd, top_like.residuals(top_theta), like.ephemeris.period_days
    )
    verdict, best, status, p, dof = judge(
        scores,
        len(like.transits),
        n_free,
        delta_chi2=delta_chi2,
        p_min=p_min,
        fap=fap if jitter else None,
    )
    families = []
    for fam in FAMILIES:
        sel = labels == fam
        raw = chi2[sel & np.isfinite(chi2)]
        theta_f, chi2_f = best_fit[fam]
        if fam in jit:
            theta_f = jit[fam][0]
        families.append(
            FamilyFit(
                name=fam,
                network_fraction=float(np.mean(sel)),
                best_draw_chi2=float(raw.min()) if len(raw) else float("inf"),
                chi2=chi2_f,
                theta=theta_f,
                status=status[fam],
                jitter_minutes=jit[fam][1] * 1440.0 if fam in jit else 0.0,
                neg2_log_like=jit[fam][2] if fam in jit else None,
            )
        )
    return CheckResult(
        families=families,
        verdict=verdict,
        best=best,
        n_transits=len(like.transits),
        dof=dof,
        p_value=p,
        delta_chi2=delta_chi2,
        names=names,
        jitter=jitter,
        residual_fap=fap,
    )


def _jitter_fit(
    like: TimingLikelihood, theta: FloatArray, bounds: PriorBounds, rounds: int = 2
) -> tuple[FloatArray, float, float]:
    """Alternately fit the jitter and the orbit; returns theta, jitter [d], -2 log L."""
    lj, th, s = like, theta, 0.0
    for _ in range(rounds):
        s = fit_jitter(lj.residuals(th) * lj.sigma_all, like.quoted_sigma_all)
        lj = like.with_jitter(s)
        th, _ = refine(lj, th, bounds.low, bounds.high)
    return th, s, lj.neg2_log_like(th)


def physics_check(
    transits: TransitTimes,
    names: Sequence[str],
    stellar_mass: float,
    cfg: ExperimentConfig,
    samples: FloatArray,
    *,
    workers: int = 1,
    jitter: bool = False,
) -> CheckResult:
    """`check_families` set up from an experiment config (used by the CLI and the UI)."""
    like = TimingLikelihood(
        transits,
        tuple(names),
        stellar_mass,
        ObservationModel(cfg.observation).t_start,
        make_simulator(cfg.simulation.backend),
    )
    bounds = CompanionPrior(cfg.prior).theta_bounds
    return check_families(like, samples, bounds, workers=workers, jitter=jitter)


def best_family(res: CheckResult) -> FamilyFit:
    """The family the verdict is based on."""
    return next(f for f in res.families if f.status is FamilyStatus.BEST)


def explain(res: CheckResult) -> str:
    """One plain-language sentence for the verdict."""
    extra = ""
    if res.jitter:
        j = best_family(res).jitter_minutes
        extra = (
            f" (with {j:.1f} min added to every error bar)" if j > 0 else " (no extra error needed)"
        )
    if res.verdict is Verdict.CONFIRMED:
        return (
            f"{res.best} confirmed{extra}: it fits within the error bars and every other "
            f"family is worse by more than {res.delta_chi2:g}."
        )
    if res.verdict is Verdict.AMBIGUOUS:
        return f"ambiguous{extra}: more than one family fits about equally well."
    if res.jitter:
        return (
            "poor fit: even with inflated error bars the residuals keep a periodic "
            "pattern, so something the simulator does not model (e.g. another planet) "
            "is likely."
        )
    return (
        "poor fit: no family matches the data within the error bars. Something the "
        "simulator does not model (e.g. another planet) is likely, or the error bars "
        "are too small (try the jitter option)."
    )


# --- joint fit: the companion transits too ---------------------------------


@dataclass(frozen=True, slots=True)
class JointFit:
    """Best two-planet fit to both planets' transit times."""

    theta: FloatArray
    names: tuple[str, ...]
    chi2: float
    chi2_b: float
    chi2_c: float
    n_b: int
    n_c: int
    dof: int
    p_value: float  # chi2 p-value, or the residuals' false-alarm probability with jitter
    fits: bool
    jitter_minutes: float = 0.0

    def to_dict(self) -> dict[str, object]:
        return {
            "fits": self.fits,
            "chi2": round(self.chi2, 2),
            "chi2_b": round(self.chi2_b, 2),
            "chi2_c": round(self.chi2_c, 2),
            "n_transits_b": self.n_b,
            "n_transits_c": self.n_c,
            "dof": self.dof,
            "p_value": float(self.p_value),
            "jitter_minutes": round(self.jitter_minutes, 3),
            "theta": {n: float(v) for n, v in zip(self.names, self.theta, strict=True)},
        }


def _joint_start(
    like: TimingLikelihood, theta0: FloatArray, bounds: PriorBounds, phases: int
) -> tuple[FloatArray, float]:
    """Scan the companion's mean anomaly (its transits pin the phase), then refine."""
    i_m = like.names.index("mean_anomaly_c")
    trials = []
    for m in np.linspace(0.0, 2 * np.pi, phases, endpoint=False):
        th = theta0.copy()
        th[i_m] = m
        trials.append((like.chi2(th), th))
    _, best = min(trials, key=lambda r: r[0])
    return refine(like, best, bounds.low, bounds.high, max_evals=200)


def joint_fit(
    like: TimingLikelihood,
    samples: FloatArray,
    bounds: PriorBounds,
    *,
    starts: int = 8,
    phases: int = 24,
    workers: int = 1,
    jitter: bool = False,
    p_min: float = 1e-3,
    seed: int = 0,
) -> JointFit:
    """Fit both planets' transit times, starting from network draws.

    The network only saw planet b, so its period ratio is not trusted here: the
    companion's own transits give the mean period ratio directly, and every
    start uses it. Starts are `starts` network draws plus a 3 x 3 grid of the two
    masses on near-circular orbits; for each, the companion's phase is scanned,
    then the fit is refined, and the best fit wins.
    """
    if like.companion is None or like.companion_ephemeris is None:
        raise ValueError("joint_fit needs the companion's transit times")
    names = like.names
    i_r = names.index("period_ratio")
    ratio = like.companion_ephemeris.period_days / like.ephemeris.period_days
    lo, hi = bounds.low[i_r], bounds.high[i_r]
    if not lo <= ratio <= hi:
        raise ValueError(f"observed period ratio {ratio:.3f} is outside the prior [{lo}, {hi}]")
    rng = np.random.default_rng(seed)
    picks = samples[rng.choice(len(samples), min(starts, len(samples)), replace=False)].copy()
    # Near-circular starts on a mass grid as well: TTVs trade mass against
    # eccentricity, and network draws rarely start in the low-e corner.
    i_mc, i_mb = names.index("log10_mass_c_earth"), names.index("log10_mass_b_earth")
    grid = []
    for mb in np.linspace(bounds.low[i_mb], bounds.high[i_mb], 5)[1:-1]:
        for mc in np.linspace(bounds.low[i_mc], bounds.high[i_mc], 5)[1:-1]:
            g = picks[0].copy()
            g[i_mb], g[i_mc] = mb, mc
            for e in ("ecc_b", "ecc_c"):
                g[names.index(e)] = 0.02
            grid.append(g)
    picks = np.vstack([picks, *grid])
    picks[:, i_r] = ratio
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_joint_start, like, p, bounds, phases) for p in picks]
            fits = [f.result() for f in futures]
    else:
        fits = [_joint_start(like, p, bounds, phases) for p in picks]
    theta, chi2 = min(fits, key=lambda r: r[1])
    jit = 0.0
    fit_like = like
    if jitter:
        theta, jit, _ = _jitter_fit(like, theta, bounds)
        fit_like = like.with_jitter(jit)
        chi2 = fit_like.chi2(theta)
    r = fit_like.residuals(theta)
    n_b, n_c = len(like.transits), len(like.companion)
    n_free = sum(n not in DERIVED_NAMES for n in names)
    dof = max(1, n_b + n_c - n_free)
    if jitter:
        p = min(
            residual_fap(like.transits.times_bjd, r[:n_b], like.ephemeris.period_days),
            residual_fap(like.companion.times_bjd, r[n_b:], like.companion_ephemeris.period_days),
        )
    else:
        p = float(chi2_dist.sf(chi2, dof))
    return JointFit(
        theta=theta,
        names=names,
        chi2=float(chi2),
        chi2_b=float(np.sum(r[:n_b] ** 2)),
        chi2_c=float(np.sum(r[n_b:] ** 2)),
        n_b=n_b,
        n_c=n_c,
        dof=dof,
        p_value=p,
        fits=p >= p_min,
        jitter_minutes=jit * 1440.0,
    )


def joint_physics_check(
    transits: TransitTimes,
    companion: TransitTimes,
    names: Sequence[str],
    stellar_mass: float,
    cfg: ExperimentConfig,
    samples: FloatArray,
    *,
    workers: int = 1,
    jitter: bool = False,
) -> JointFit:
    """`joint_fit` set up from an experiment config (used by the CLI)."""
    like = TimingLikelihood(
        transits,
        tuple(names),
        stellar_mass,
        ObservationModel(cfg.observation).t_start,
        make_simulator(cfg.simulation.backend),
        companion=companion,
    )
    bounds = CompanionPrior(cfg.prior).theta_bounds
    return joint_fit(like, samples, bounds, workers=workers, jitter=jitter)
