"""Transit durations in the exact likelihood (design docs/design/tdv.md §4, test 7)."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from ttvcompanion.config import load_config
from ttvcompanion.domain import TransitTimes
from ttvcompanion.inference.likelihood import TimingLikelihood, refine, with_geometry
from ttvcompanion.simulation.duration import transit_duration_variations
from ttvcompanion.simulation.nbody import ReboundSimulator, TransitStateSimulator, make_simulator
from ttvcompanion.simulation.observe import ObservationModel
from ttvcompanion.simulation.prior import CompanionPrior, to_system
from ttvcompanion.timing.ephemeris import fit_linear_ephemeris

ROOT = Path(__file__).resolve().parents[2]
# Kepler-88-like system (as in test_likelihood.py) with an eccentric companion.
THETA = np.array([np.log10(214), 2.04, 0.06, 1.0, 2.0, np.log10(9), 0.05, 0.5])
CONTEXT = np.array([10.95, 0.99])
IMPACT_B, P_B = 0.4, 0.04
IMPACT_C, P_C = 0.2, 0.08


def _setup(
    sim: TransitStateSimulator, tdv_noise: float = 0.0, seed: int = 3
) -> tuple[TransitTimes, TransitTimes, tuple[str, ...], np.ndarray, float, ObservationModel]:
    """Noise-free times of b and c with TDVs from the duration model (optionally noisy)."""
    cfg = load_config(ROOT / "configs" / "kepler88.yaml")
    observer = ObservationModel(cfg.observation)
    system = to_system(THETA, CONTEXT, phase_b=1.0)
    rng = np.random.default_rng(seed)

    def planet(k: int, impact_b: float, p: float) -> TransitTimes:
        states = sim.transit_states(system, observer.span_days, planet=k)
        observed = observer.observe(states.times, rng)  # picks epochs and sigmas
        e = observed.epochs
        sigma_tdv = np.full(len(e), 0.01)
        tdv = transit_duration_variations(
            states.r[e], states.v_sky[e], impact_b, p, weights=1.0 / sigma_tdv**2
        )
        tdv = tdv + 0.003 + rng.normal(0.0, tdv_noise, len(e))  # 0.003: template offset
        tdv[::7] = np.nan  # some transits without a duration
        sigma_tdv[::7] = np.nan
        times = states.times[e] + observer.t_start
        return replace(observed, times_bjd=times, tdv=tdv, sigma_tdv=sigma_tdv)

    b, c = planet(0, IMPACT_B, P_B), planet(1, IMPACT_C, P_C)
    names = CompanionPrior(cfg.prior).names
    full = np.append(THETA, CONTEXT[0] / fit_linear_ephemeris(b).period_days - 1.0)
    return b, c, names, full, observer.t_start, observer


def _with_b(names: tuple[str, ...], theta: np.ndarray, *values: float) -> tuple:
    geo = ("impact_b", "impact_b_c")[: len(values)]
    return (*names, *geo), np.append(theta, values)


def test_duration_residuals_vanish_at_the_truth() -> None:
    """Noise-free system: at the true theta and impact parameters every TDV residual is ~0."""
    sim = ReboundSimulator()
    b, c, names, full, t_ref, _ = _setup(sim)
    names_g, theta = _with_b(names, full, IMPACT_B, IMPACT_C)
    like = TimingLikelihood(
        b, names_g, CONTEXT[1], t_ref, sim, companion=c, durations=True,
        radius_ratio=P_B, radius_ratio_c=P_C,
    )  # fmt: skip
    r = like.residuals(theta)
    assert len(r) == len(like.sigma_all) == like.n_time + like.n_tdv_b + like.n_tdv_c
    assert like.n_tdv_b == np.isfinite(b.tdv).sum() and like.n_tdv_c == np.isfinite(c.tdv).sum()
    # In TDV units (residual * sigma): < 1e-5 against a signal of ~1e-2 (what is left
    # comes from matching phase and period to the times, not from the TDV model).
    assert np.max(np.abs(r[like.tdv_slice] * like.sigma_tdv)) < 1e-5
    parts = like.chi2_parts(theta)
    assert parts.tdv < 1e-4
    # Wrong impact parameters change the TDV shape and are penalised.
    _, wrong = _with_b(names, full, 0.8, IMPACT_C)
    assert like.chi2_parts(wrong).tdv_b > 100.0


def test_duration_residuals_vanish_at_the_truth_ttvfast() -> None:
    """The same with TTVFast states (tilted run) against REBOUND-made data."""
    pytest.importorskip("ttvfast")
    b, _c, names, full, t_ref, _ = _setup(ReboundSimulator())
    names_g, theta = _with_b(names, full, IMPACT_B)
    like = TimingLikelihood(
        b, names_g, CONTEXT[1], t_ref, make_simulator("ttvfast"), durations=True,
        radius_ratio=P_B,
    )  # fmt: skip
    assert np.max(np.abs(like.residuals(theta)[like.tdv_slice] * like.sigma_tdv)) < 1e-5


# chi2 of the setup below computed with the code on main before durations existed.
OLD_CHI2 = {
    "rebound": (110.60274249890222, 884.8293935590785, 206.35249765850068, 23162.71544767065),
    "ttvfast": (110.60207851324381, 884.8246767003089, 206.3455364091093, 23162.947507160527),
}


@pytest.mark.parametrize("backend", ["rebound", "ttvfast"])
def test_durations_off_reproduces_the_old_chi2(backend: str) -> None:
    if backend == "ttvfast":
        pytest.importorskip("ttvfast")
    cfg = load_config(ROOT / "configs" / "kepler88.yaml")
    names = CompanionPrior(cfg.prior).names
    observer = ObservationModel(cfg.observation)
    reb = ReboundSimulator()
    system = to_system(THETA, CONTEXT, phase_b=1.0)
    b = observer.observe(reb.transit_times(system, observer.span_days), np.random.default_rng(3))
    c = observer.observe(
        reb.transit_times(system, observer.span_days, planet=1), np.random.default_rng(4)
    )
    full = np.append(THETA, CONTEXT[0] / fit_linear_ephemeris(b).period_days - 1.0)
    off = full.copy()
    off[0] += 0.01
    off[2] += 0.01
    sim = make_simulator(backend)
    like = TimingLikelihood(b, names, CONTEXT[1], observer.t_start, sim, jitter_days=0.5 / 1440)
    likec = TimingLikelihood(b, names, CONTEXT[1], observer.t_start, sim, companion=c)
    got = (like.chi2(full), like.chi2(off), likec.chi2(full), likec.chi2(off))
    # rel=1e-6: N-body round-off differs slightly across runners; 1e-9 failed at random in CI.
    assert got == pytest.approx(OLD_CHI2[backend], rel=1e-6)
    # impact_b in theta is ignored (removed by name) when durations are off.
    names_g, theta_g = _with_b(names, full, 0.3)
    like_g = TimingLikelihood(b, names_g, CONTEXT[1], observer.t_start, sim, companion=c)
    assert like_g.chi2(theta_g) == likec.chi2(full)
    assert len(like_g.sigma_all) == len(likec.sigma_all)


def test_split_chi2_report() -> None:
    """chi2_parts adds up to chi2; the timing part equals the timing-only chi2 (REBOUND);
    with noisy TDVs, chi2_tdv ~ N_tdv at the truth."""
    sim = ReboundSimulator()
    b, c, names, full, t_ref, _ = _setup(sim, tdv_noise=0.01, seed=5)
    names_g, theta = _with_b(names, full, IMPACT_B, IMPACT_C)
    kw = dict(companion=c, jitter_days=0.3 / 1440)
    timing = TimingLikelihood(b, names, CONTEXT[1], t_ref, sim, **kw)
    like = TimingLikelihood(
        b, names_g, CONTEXT[1], t_ref, sim, durations=True, radius_ratio=P_B,
        radius_ratio_c=P_C, **kw,
    )  # fmt: skip
    parts = like.chi2_parts(theta)
    assert parts.total == pytest.approx(like.chi2(theta), rel=1e-12)
    assert parts.time == timing.chi2(full)
    assert parts.n_time == timing.n_time == len(b) + len(c)
    n = parts.n_tdv
    assert abs(parts.tdv - n) < 4 * np.sqrt(2 * n)
    assert parts.n_tdv_b == like.n_tdv_b and parts.n_tdv_c == like.n_tdv_c
    # TDV jitter inflates only the TDV errors.
    jit = like.with_tdv_jitter(0.01)
    assert np.all(jit.sigma_all[: parts.n_time] == like.sigma_all[: parts.n_time])
    assert jit.chi2_parts(theta).tdv == pytest.approx(parts.tdv / 2, rel=1e-6)
    assert jit.chi2_parts(theta).time == parts.time
    # Non-transiting geometry rejects the sample everywhere.
    bad = theta.copy()
    bad[names_g.index("impact_b")] = 1.2
    assert like.chi2(bad) == np.inf and like.chi2_parts(bad).tdv_b == np.inf


def test_refine_fits_impact_b() -> None:
    """impact_b is an ordinary bounded parameter for refine (TTVFast, for speed)."""
    pytest.importorskip("ttvfast")
    b, _, names, full, t_ref, _ = _setup(ReboundSimulator(), tdv_noise=0.002, seed=7)
    sim = make_simulator("ttvfast")
    cfg = load_config(ROOT / "configs" / "kepler88.yaml")
    bounds = CompanionPrior(cfg.prior).theta_bounds
    names_g, low, high = with_geometry(names, bounds.low, bounds.high, ("impact_b",))
    assert names_g[-1] == "impact_b" and (low[-1], high[-1]) == (0.0, 1.0)
    like = TimingLikelihood(
        b, names_g, CONTEXT[1], t_ref, sim, durations=True, radius_ratio=P_B,
    )  # fmt: skip
    start = np.append(full, 0.15)
    best, chi2 = refine(like, start, low, high, max_evals=60)
    assert chi2 < like.chi2(start)
    assert best[-1] == pytest.approx(IMPACT_B, abs=0.1)


def test_durations_need_impact_b_and_tdvs() -> None:
    sim = ReboundSimulator()
    b, c, names, _, t_ref, _ = _setup(sim)
    with pytest.raises(ValueError, match="impact_b"):
        TimingLikelihood(b, names, CONTEXT[1], t_ref, sim, durations=True)
    with pytest.raises(ValueError, match="impact_b_c"):
        TimingLikelihood(
            b, (*names, "impact_b"), CONTEXT[1], t_ref, sim, companion=c, durations=True
        )
    no_tdv = replace(b, tdv=None, sigma_tdv=None)
    with pytest.raises(ValueError, match="finite TDV"):
        TimingLikelihood(no_tdv, (*names, "impact_b"), CONTEXT[1], t_ref, sim, durations=True)
