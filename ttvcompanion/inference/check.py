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
from numpy.typing import NDArray
from scipy.stats import chi2 as chi2_dist

from ttvcompanion.config import ExperimentConfig
from ttvcompanion.domain import FloatArray, Mission, TransitTimes
from ttvcompanion.inference.likelihood import (
    RESONANCES,
    TimingLikelihood,
    chi2_many,
    fit_jitter,
    linear_marginal_chi2,
    mode_of,
    refine,
    residual_fap,
)
from ttvcompanion.simulation.nbody import make_simulator
from ttvcompanion.simulation.observe import ObservationModel
from ttvcompanion.simulation.prior import DERIVED_NAMES, CompanionPrior, PriorBounds

FAMILIES: tuple[str, ...] = (*RESONANCES, "other")
IntArray = NDArray[np.intp]


class Verdict(StrEnum):
    CONFIRMED = "confirmed"
    AMBIGUOUS = "ambiguous"
    POOR_FIT = "poor fit"


class ExtraPlanet(StrEnum):
    """Does the best two-planet fit leave a signal that another planet would explain?"""

    NONE = "none"
    POSSIBLE = "possible"
    LIKELY = "likely"


# Thresholds on the false-alarm probability of the periodic signal left after the
# best two-planet fit, with the error bars inflated as much as the data ask for
# (`unmodelled_signal`). Calibrated on simulated two-planet systems, where every
# warning is a false alarm.
EXTRA_FAP_LIKELY = 1e-6
EXTRA_FAP_POSSIBLE = 1e-3
# Above this TTV signal-to-noise the search can miss the right two-planet orbit
# (section 18), which the test cannot tell from another planet.
STRONG_SIGNAL_SNR = 30.0
# A mission gets its own error scale from this many transits on; with fewer, "noisy"
# and "all late" cannot be told apart, so it shares the scale of all transits.
MIN_MISSION_TRANSITS = 8
# Kepler and TESS clocks and light-curve fits agree to seconds or a few minutes.
LARGE_OFFSET_MINUTES = 10.0
SEGMENT_GAP_PERIODS = 10.0  # a gap this long (in periods) separates observing campaigns


def time_chunks(times: FloatArray, period: float, n_chunks: int = 8) -> list[IntArray]:
    """Indices of consecutive transits, grouped into about `n_chunks` chunks.

    A gap of more than `SEGMENT_GAP_PERIODS` periods (e.g. Kepler to TESS) always
    starts a new chunk; a short leftover at the end of a segment joins the chunk
    before it.
    """
    order = np.argsort(times)
    size = max(3, int(np.ceil(len(times) / n_chunks)))
    breaks = np.flatnonzero(np.diff(times[order]) > SEGMENT_GAP_PERIODS * period) + 1
    chunks: list[IntArray] = []
    for seg in np.split(order, breaks):
        parts = [seg[i : i + size] for i in range(0, len(seg), size)]
        if len(parts) > 1 and len(parts[-1]) < (size + 1) // 2:
            last = parts.pop()
            parts[-1] = np.concatenate([parts[-1], last])
        chunks += parts
    return chunks


def clustered_fap(times: FloatArray, z: FloatArray, period: float) -> float:
    """Chance that white noise gives residuals / sigma this clustered in time.

    Sums z over chunks of consecutive transits (`time_chunks`): for white noise
    each chunk's sum^2 / size is chi2 with one degree of freedom. A slow drift or
    a block of late transits (e.g. TESS times a two-planet fit to Kepler cannot
    predict) adds up within a chunk instead of averaging out.
    """
    chunks = time_chunks(times, period)
    stat = sum(float(np.sum(z[c])) ** 2 / len(c) for c in chunks)
    return float(chi2_dist.sf(stat, len(chunks)))


def robust_jitter(resid_days: FloatArray, sigma_days: FloatArray) -> float:
    """Extra error [d] that makes the *median* transit fit: median(z^2) = median of chi2(1).

    Unlike the maximum-likelihood jitter, a handful of badly missed transits
    (the very signal being tested for) cannot inflate it.
    """
    target = float(chi2_dist.median(1))
    r2, s2 = resid_days**2, sigma_days**2

    def excess(s: float) -> float:
        return float(np.median(r2 / (s2 + s * s))) - target

    if excess(0.0) <= 0:
        return 0.0
    lo, hi = 0.0, float(np.sqrt(np.max(r2))) + 1e-12
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if excess(mid) > 0 else (lo, mid)
    return 0.5 * (lo + hi)


def mission_jitter(
    resid_days: FloatArray, sigma_days: FloatArray, missions: Sequence[Mission] = ()
) -> FloatArray:
    """`robust_jitter` [d] of every transit, fitted per mission where there are enough.

    A mission's scatter is measured around its own median residual, so a block that
    is late as a whole does not pass for a noisy one. Missions with fewer than
    `MIN_MISSION_TRANSITS` transits use the value of all transits together.
    """
    out: FloatArray = np.full(len(resid_days), robust_jitter(resid_days, sigma_days))
    if len(set(missions)) < 2:
        return out
    for m in set(missions):
        sel = np.array([x is m for x in missions])
        if sel.sum() >= MIN_MISSION_TRANSITS:
            r = resid_days[sel]
            out[sel] = robust_jitter(r - np.median(r), sigma_days[sel])
    return out


def unmodelled_signal(
    times: FloatArray,
    resid_days: FloatArray,
    sigma_days: FloatArray,
    period: float,
    missions: Sequence[Mission] = (),
) -> tuple[float, float]:
    """Typical extra error [d] the residuals ask for, and the false-alarm probability of the
    structure left once every error bar is inflated by it.

    The inflation is set by the typical transit, separately for each mission
    (`mission_jitter`); the value returned is the median one. Inflating the
    errors removes white excess (optimistic error bars) but not structure in
    time, so a small probability points to something the two-planet model
    misses, such as another planet. Two tests, combined: the strongest periodic
    signal (Lomb-Scargle) and clustering of residuals in time (`clustered_fap`).
    """
    s = mission_jitter(resid_days, sigma_days, missions)
    z = resid_days / np.sqrt(sigma_days**2 + s**2)
    return float(np.median(s)), combined_fap(
        residual_fap(times, z, period), clustered_fap(times, z, period)
    )


def judge_extra_planet(
    fap: float | None,
    likely: float = EXTRA_FAP_LIKELY,
    possible: float = EXTRA_FAP_POSSIBLE,
) -> ExtraPlanet:
    """Warning level from `unmodelled_signal`'s false-alarm probability (pure function)."""
    if fap is None or not np.isfinite(fap):
        return ExtraPlanet.NONE
    if fap < likely:
        return ExtraPlanet.LIKELY
    if fap < possible:
        return ExtraPlanet.POSSIBLE
    return ExtraPlanet.NONE


def combined_fap(*faps: float) -> float:
    """Chance that at least one of several independent tests is this extreme by chance."""
    return float(1.0 - (1.0 - min(faps)) ** len(faps))


@dataclass(frozen=True, slots=True)
class OffsetTest:
    """The extra-planet test repeated with a free timing offset for each mission."""

    level: ExtraPlanet
    fap: float
    # planet -> mission -> fitted offset [min]; positive = that mission's transits are late
    offsets_minutes: dict[str, dict[str, float]]

    @property
    def largest_minutes(self) -> float:
        return max((abs(v) for d in self.offsets_minutes.values() for v in d.values()), default=0.0)

    def to_dict(self) -> dict[str, object]:
        return {
            "extra_planet": self.level.value,
            "extra_planet_fap": self.fap,
            "offsets_minutes": {
                p: {m: round(v, 3) for m, v in d.items()} for p, d in self.offsets_minutes.items()
            },
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> OffsetTest | None:
        if d is None:
            return None
        return cls(
            ExtraPlanet(d["extra_planet"]), float(d["extra_planet_fap"]), d["offsets_minutes"]
        )


def extra_planet_fap(like: TimingLikelihood, theta: FloatArray) -> tuple[float, float]:
    """`unmodelled_signal` of a fit: b's extra error [d] and the false-alarm probability.

    With the companion's times, both planets' tests are combined.
    """
    r = (like.residuals(theta) * like.sigma_all)[: like.n_time]
    sig, n_b = like.quoted_sigma_all, len(like.transits)
    t, c = like.transits, like.companion
    s, fap = unmodelled_signal(
        t.times_bjd, r[:n_b], sig[:n_b], like.ephemeris.period_days, t.missions
    )
    if c is None or like.companion_ephemeris is None:
        return s, fap
    _, fap_c = unmodelled_signal(
        c.times_bjd, r[n_b:], sig[n_b:], like.companion_ephemeris.period_days, c.missions
    )
    return s, combined_fap(fap, fap_c)


def offset_test(
    like: TimingLikelihood, starts: Sequence[FloatArray], bounds: PriorBounds, workers: int = 1
) -> OffsetTest | None:
    """Would a constant timing offset between missions explain the warning instead?

    Refits the orbit from `starts` with the offsets free (each planet has its own)
    and repeats the test. None when b was observed by a single mission.
    """
    if len(set(like.transits.missions)) < 2:
        return None
    free = like.with_mission_offsets()
    if workers > 1 and len(starts) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(starts))) as pool:
            futures = [pool.submit(refine, free, th, bounds.low, bounds.high) for th in starts]
            fits = [f.result() for f in futures]
    else:
        fits = [refine(free, th, bounds.low, bounds.high) for th in starts]
    theta, chi2 = min(fits, key=lambda f: f[1])
    if not np.isfinite(chi2):
        return None
    _, fap = extra_planet_fap(free, theta)
    offsets = {
        p: {m: v * 1440.0 for m, v in d.items()} for p, d in free.mission_offsets(theta).items()
    }
    return OffsetTest(judge_extra_planet(fap), fap, offsets)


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
    extra_planet: ExtraPlanet = ExtraPlanet.NONE  # "another planet is likely" warning
    extra_planet_fap: float | None = None  # see `unmodelled_signal`
    extra_jitter_minutes: float = 0.0  # error inflation used for that test
    ttv_snr: float | None = None  # sqrt(chi2) of the data against a straight-line ephemeris
    offset_test: OffsetTest | None = None  # only when the warning fired on 2+ missions

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CheckResult:
        """Inverse of `to_dict` (reads an `ttvcompanion infer --report` file)."""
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
            extra_planet=ExtraPlanet(d.get("extra_planet", "none")),
            extra_planet_fap=d.get("extra_planet_fap"),
            extra_jitter_minutes=float(d.get("extra_jitter_minutes", 0.0)),
            ttv_snr=d.get("ttv_snr"),
            offset_test=OffsetTest.from_dict(d.get("offset_test")),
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
        if self.extra_planet_fap is not None:  # absent from reports made before the test
            out["extra_planet"] = self.extra_planet.value
            out["extra_planet_fap"] = float(self.extra_planet_fap)
            out["extra_jitter_minutes"] = round(self.extra_jitter_minutes, 3)
        if self.ttv_snr is not None:
            out["ttv_snr"] = round(self.ttv_snr, 2)
        if self.offset_test is not None:
            out["offset_test"] = self.offset_test.to_dict()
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
    # The extra-planet test always uses the best fit with the quoted errors, so
    # the warning does not depend on the jitter option.
    plain_theta = best_fit[min(best_fit, key=lambda f: best_fit[f][1])][0]
    assert plain_theta is not None
    ex_s, ex_fap = extra_planet_fap(like, plain_theta)
    offsets = None
    if judge_extra_planet(ex_fap) is not ExtraPlanet.NONE:
        # every family's best fit: an offset may change which family is best
        begin = [th for th, c in best_fit.values() if th is not None and np.isfinite(c)]
        offsets = offset_test(like, begin, bounds, workers)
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
        extra_planet=judge_extra_planet(ex_fap),
        extra_planet_fap=ex_fap,
        extra_jitter_minutes=ex_s * 1440.0,
        ttv_snr=ttv_snr(like.transits),
        offset_test=offsets,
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


def _fap_text(fap: float | None) -> str:
    if fap is None:
        return ""
    shown = "< 1e-12" if fap < 1e-12 else f"{fap:.1g}"
    return f" (false-alarm probability {shown})"


def extra_planet_reason(
    level: ExtraPlanet,
    fap: float | None = None,
    snr: float | None = None,
    offsets: OffsetTest | None = None,
) -> str:
    """Why the warning fired ("" when it did not), and whether it survives `offset_test`.

    With a very strong signal (`snr` > `STRONG_SIGNAL_SNR`) the pattern can also
    mean that the search missed the right two-planet orbit, and the text says so.
    """
    if level is ExtraPlanet.LIKELY:
        reason = (
            "The best two-planet fit leaves a pattern in time that larger error bars "
            f"cannot explain{_fap_text(fap)}."
        )
    elif level is ExtraPlanet.POSSIBLE:
        reason = f"The best two-planet fit leaves a weak pattern in time{_fap_text(fap)}."
    else:
        return ""
    if snr is not None and snr > STRONG_SIGNAL_SNR:
        reason += (
            f" With a signal this strong (S/N {snr:.0f}) the search may also have missed "
            "the right two-planet orbit."
        )
    if offsets is not None:
        reason += f" {_offset_text(level, offsets)}"
    return reason


def _offset_text(level: ExtraPlanet, test: OffsetTest) -> str:
    """Whether the warning depends on a timing offset between missions."""
    shifts = "; ".join(
        f"{Mission(m).label} {v:+.1f} min for planet {p}"
        for p, d in test.offsets_minutes.items()
        for m, v in d.items()
    )
    if test.level is level:
        return f"It stays when each mission gets its own free timing offset (best fit: {shifts})."
    effect = "removes" if test.level is ExtraPlanet.NONE else f"changes to '{test.level.value}'"
    size = (
        "That is far more than Kepler and TESS timing is known to differ, so an "
        "instrument offset is an unlikely explanation."
        if test.largest_minutes > LARGE_OFFSET_MINUTES
        else "An offset this small could be instrumental, so do not rely on this warning alone."
    )
    if test.level is ExtraPlanet.NONE:
        return f"A free timing offset between missions {effect} it ({shifts}). {size}"
    return f"With a free timing offset between missions it {effect} ({shifts}). {size}"


def ttv_snr(transits: TransitTimes) -> float:
    """Strength of the timing signal: sqrt(chi2) after removing a straight-line ephemeris."""
    t = transits
    return float(
        np.sqrt(linear_marginal_chi2(t.epochs, t.times_bjd - t.times_bjd[0], t.sigma_days))
    )


def extra_planet_note(
    level: ExtraPlanet,
    fap: float | None = None,
    snr: float | None = None,
    offsets: OffsetTest | None = None,
) -> str:
    """Plain-language warning for `ExtraPlanet` ("" when there is nothing to say)."""
    reason = extra_planet_reason(level, fap, snr, offsets)
    if level is ExtraPlanet.LIKELY:
        return (
            f"Another planet is likely. {reason} This system may have a planet that "
            "the two-planet model does not include, so the companion estimate may be wrong."
        )
    if level is ExtraPlanet.POSSIBLE:
        return f"Another planet is possible. {reason} Treat the companion estimate with caution."
    return ""


def explain(res: CheckResult) -> str:
    """Plain-language summary: the verdict, then the extra-planet warning if any."""
    note = extra_planet_note(res.extra_planet, res.extra_planet_fap, res.ttv_snr, res.offset_test)
    return explain_verdict(res) + (f" {note}" if note else "")


def explain_verdict(res: CheckResult) -> str:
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
    if res.extra_planet is ExtraPlanet.NONE and res.extra_planet_fap is not None:
        return (
            "poor fit: no family matches the data within the error bars, but what is left "
            "looks like noise, so the error bars are probably too small (try the jitter "
            "option)."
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
    extra_planet: ExtraPlanet = ExtraPlanet.NONE  # see CheckResult
    extra_planet_fap: float | None = None  # both planets' tests combined
    offset_test: OffsetTest | None = None  # see CheckResult

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "extra_planet": self.extra_planet.value,
            "extra_planet_fap": self.extra_planet_fap,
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
        if self.offset_test is not None:
            out["offset_test"] = self.offset_test.to_dict()
        return out

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> JointFit:
        """Inverse of `to_dict` (reads an `ttvcompanion infer --companion-times --report` file)."""
        names = tuple(d["theta"])
        return cls(
            theta=np.array([d["theta"][n] for n in names], dtype=float),
            names=names,
            chi2=float(d["chi2"]),
            chi2_b=float(d["chi2_b"]),
            chi2_c=float(d["chi2_c"]),
            n_b=int(d["n_transits_b"]),
            n_c=int(d["n_transits_c"]),
            dof=int(d["dof"]),
            p_value=float(d["p_value"]),
            fits=bool(d["fits"]),
            jitter_minutes=float(d.get("jitter_minutes", 0.0)),
            # reports made before the extra-planet test have no warning
            extra_planet=ExtraPlanet(d.get("extra_planet", ExtraPlanet.NONE.value)),
            extra_planet_fap=d.get("extra_planet_fap"),
            offset_test=OffsetTest.from_dict(d.get("offset_test")),
        )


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
    plain_theta = theta  # the extra-planet test uses the fit with the quoted errors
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
    _, ex_fap = extra_planet_fap(like, plain_theta)
    offsets = None
    if judge_extra_planet(ex_fap) is not ExtraPlanet.NONE:
        good = sorted((f for f in fits if np.isfinite(f[1])), key=lambda f: f[1])
        offsets = offset_test(like, [th for th, _ in good[:4]], bounds, workers)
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
        extra_planet=judge_extra_planet(ex_fap),
        extra_planet_fap=ex_fap,
        offset_test=offsets,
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
