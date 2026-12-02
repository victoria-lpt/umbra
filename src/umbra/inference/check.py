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
from umbra.inference.likelihood import RESONANCES, TimingLikelihood, chi2_many, mode_of, refine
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
        )

    def to_dict(self) -> dict[str, object]:
        def num(x: float) -> float | None:
            return round(float(x), 2) if np.isfinite(x) else None

        return {
            "verdict": self.verdict.value,
            "best_family": self.best,
            "n_transits": self.n_transits,
            "dof": self.dof,
            "best_p_value": float(self.p_value),
            "delta_chi2_threshold": self.delta_chi2,
            "families": [
                {
                    "name": f.name,
                    "network_fraction": round(f.network_fraction, 4),
                    "best_draw_chi2": num(f.best_draw_chi2),
                    "chi2": num(f.chi2),
                    "status": f.status.value,
                    "theta": None
                    if f.theta is None
                    else {n: float(v) for n, v in zip(self.names, f.theta, strict=True)},
                }
                for f in self.families
            ],
        }


def judge(
    chi2_by_family: dict[str, float],
    n_transits: int,
    n_free: int,
    delta_chi2: float = 25.0,
    p_min: float = 1e-3,
) -> tuple[Verdict, str, dict[str, FamilyStatus], float, int]:
    """Verdict, best family, per-family status, best p-value and dof (pure function)."""
    finite = {k: v for k, v in chi2_by_family.items() if np.isfinite(v)}
    if not finite:
        raise ValueError("no family has a finite chi2")
    best = min(finite, key=finite.__getitem__)
    dof = max(1, n_transits - n_free)
    p = float(chi2_dist.sf(finite[best], dof))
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
) -> CheckResult:
    """Run the physics check on network draws (see module docstring)."""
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
    verdict, best, status, p, dof = judge(
        {f: c for f, (_, c) in best_fit.items()},
        len(like.transits),
        n_free,
        delta_chi2=delta_chi2,
        p_min=p_min,
    )
    families = []
    for fam in FAMILIES:
        sel = labels == fam
        raw = chi2[sel & np.isfinite(chi2)]
        families.append(
            FamilyFit(
                name=fam,
                network_fraction=float(np.mean(sel)),
                best_draw_chi2=float(raw.min()) if len(raw) else float("inf"),
                chi2=best_fit[fam][1],
                theta=best_fit[fam][0],
                status=status[fam],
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
    )


def physics_check(
    transits: TransitTimes,
    names: Sequence[str],
    stellar_mass: float,
    cfg: ExperimentConfig,
    samples: FloatArray,
    *,
    workers: int = 1,
) -> CheckResult:
    """`check_families` set up from an experiment config (used by the CLI and the UI)."""
    like = TimingLikelihood(
        transits,
        tuple(names),
        stellar_mass,
        ObservationModel(cfg.observation).t_start,
        make_simulator(cfg.simulation.backend),
    )
    return check_families(like, samples, CompanionPrior(cfg.prior).theta_bounds, workers=workers)


def best_family(res: CheckResult) -> FamilyFit:
    """The family the verdict is based on."""
    return next(f for f in res.families if f.status is FamilyStatus.BEST)


def explain(res: CheckResult) -> str:
    """One plain-language sentence for the verdict."""
    if res.verdict is Verdict.CONFIRMED:
        return (
            f"{res.best} confirmed: it fits within the error bars and every other family "
            f"is worse by more than delta chi2 = {res.delta_chi2:g}."
        )
    if res.verdict is Verdict.AMBIGUOUS:
        return "ambiguous: more than one family fits about equally well."
    return (
        "poor fit: no family matches the data within the error bars. Something the "
        "simulator does not model (e.g. another planet) is likely."
    )
