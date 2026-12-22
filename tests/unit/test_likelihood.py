"""Exact timing likelihood and importance weights (no torch)."""

from pathlib import Path

import numpy as np
import pytest

from ttvcompanion.config import load_config
from ttvcompanion.inference.likelihood import (
    TimingLikelihood,
    importance_weights,
    linear_marginal_chi2,
    mode_of,
)
from ttvcompanion.simulation.nbody import ReboundSimulator
from ttvcompanion.simulation.observe import ObservationModel
from ttvcompanion.simulation.prior import CompanionPrior, to_system
from ttvcompanion.timing.ephemeris import fit_linear_ephemeris

ROOT = Path(__file__).resolve().parents[2]


def test_linear_marginal_chi2_ignores_a_linear_ephemeris() -> None:
    rng = np.random.default_rng(0)
    epochs = np.arange(50, dtype=np.int64)
    sigma = np.full(50, 0.01)
    noise = rng.normal(0, 0.01, 50)
    base = linear_marginal_chi2(epochs, noise, sigma)
    shifted = linear_marginal_chi2(epochs, noise + 0.3 - 0.002 * epochs, sigma)
    assert base == pytest.approx(shifted, rel=1e-9)
    assert linear_marginal_chi2(epochs, 0.1 + 0.01 * epochs, sigma) == pytest.approx(0.0, abs=1e-12)


def test_importance_weights_ess_and_support() -> None:
    chi2 = np.zeros(10)
    log_q = np.zeros(10)
    inside = np.ones(10, dtype=bool)
    res = importance_weights(chi2, log_q, inside)
    assert res.ess == pytest.approx(10.0)
    inside[:5] = False
    chi2[5] = np.inf
    res = importance_weights(chi2, log_q, inside)
    assert res.weights[:6].sum() == 0.0 and res.ess == pytest.approx(4.0)
    with pytest.raises(ValueError):
        importance_weights(chi2, log_q, np.zeros(10, dtype=bool))


def test_mode_labels() -> None:
    labels = mode_of(np.array([2.03, 2.48, 3.1, 1.5]))
    assert list(labels) == ["2:1", "5:2", "3:1", "other"]


def test_chi2_at_truth_matches_number_of_transits() -> None:
    """Self-consistency: data simulated from theta give chi2 ~ N at theta,
    whatever the transiting planet's (unknown) starting phase, and a much
    worse chi2 at a different period ratio."""
    cfg = load_config(ROOT / "configs" / "kepler88.yaml")
    names = CompanionPrior(cfg.prior).names
    observer = ObservationModel(cfg.observation)
    sim = ReboundSimulator()
    theta = np.array([np.log10(214), 2.04, 0.06, 1.0, 2.0, np.log10(9), 0.05, 0.5])
    context = np.array([10.95, 0.99])
    rng = np.random.default_rng(3)
    transits = observer.observe(
        sim.transit_times(to_system(theta, context, phase_b=1.0), observer.span_days), rng
    )
    eph = fit_linear_ephemeris(transits)
    full = np.append(theta, context[0] / eph.period_days - 1.0)
    like = TimingLikelihood(transits, names, context[1], observer.t_start, sim)
    n = len(transits)
    assert abs(like.chi2(full) - n) < 4 * np.sqrt(2 * n)
    wrong = full.copy()
    wrong[1] = 2.5
    assert like.chi2(wrong) > 100 * n


def test_refine_recovers_a_good_fit_from_a_perturbed_start() -> None:
    """Least-squares refinement from a nearby (wrong) start reaches chi2 ~ N."""
    pytest.importorskip("ttvfast")
    from ttvcompanion.inference.likelihood import refine
    from ttvcompanion.simulation.nbody import TTVFastSimulator

    cfg = load_config(ROOT / "configs" / "kepler88.yaml")
    prior = CompanionPrior(cfg.prior)
    observer = ObservationModel(cfg.observation)
    sim = TTVFastSimulator()
    theta = np.array([np.log10(214), 2.04, 0.06, 1.0, 2.0, np.log10(9), 0.05, 0.5])
    context = np.array([10.95, 0.99])
    transits = observer.observe(
        sim.transit_times(to_system(theta, context, phase_b=1.0), observer.span_days),
        np.random.default_rng(5),
    )
    eph = fit_linear_ephemeris(transits)
    truth = np.append(theta, context[0] / eph.period_days - 1.0)
    like = TimingLikelihood(transits, prior.names, context[1], observer.t_start, sim)
    start = truth + np.array([0.05, 0.003, 0.01, 0.1, 0.1, 0.1, 0.01, 0.1, 0.0])
    assert like.chi2(start) > 20 * len(transits)
    best, chi2 = refine(like, start, prior.theta_bounds.low, prior.theta_bounds.high)
    assert chi2 < 1.5 * len(transits)
    assert best[1] == pytest.approx(2.04, abs=0.002)


def test_fit_jitter_recovers_extra_noise() -> None:
    from ttvcompanion.inference.likelihood import fit_jitter

    rng = np.random.default_rng(3)
    sigma = np.full(4000, 1.0)
    resid = rng.normal(0.0, np.sqrt(1.0 + 2.0**2), 4000)
    assert abs(fit_jitter(resid, sigma) - 2.0) < 0.1
    assert fit_jitter(rng.normal(0.0, 0.5, 4000), sigma) == 0.0  # already within errors


def test_residual_fap_separates_noise_from_signal() -> None:
    from ttvcompanion.inference.likelihood import residual_fap

    rng = np.random.default_rng(4)
    t = np.arange(120) * 10.0
    noise = rng.normal(0.0, 1.0, 120)
    assert residual_fap(t, noise, 10.0) > 0.01
    assert residual_fap(t, noise + 2.0 * np.sin(2 * np.pi * t / 400.0), 10.0) < 1e-6


def test_companion_period_recovers_the_simulated_osculating_period() -> None:
    """The matched system must give back the osculating periods the data were made
    with, not period_ratio * mean transit spacing (which differ near resonance)."""
    from ttvcompanion.inference.likelihood import companion_periods

    cfg = load_config(ROOT / "configs" / "kepler88.yaml")
    names = CompanionPrior(cfg.prior).names
    observer = ObservationModel(cfg.observation)
    sim = ReboundSimulator()
    theta = np.array([np.log10(214), 2.04, 0.06, 1.0, 2.0, np.log10(9), 0.05, 0.5])
    context = np.array([10.95, 0.99])
    transits = observer.observe(
        sim.transit_times(to_system(theta, context, phase_b=1.0), observer.span_days),
        np.random.default_rng(3),
    )
    eph = fit_linear_ephemeris(transits)
    full = np.append(theta, context[0] / eph.period_days - 1.0)
    like = TimingLikelihood(transits, names, context[1], observer.t_start, sim)
    p_c = companion_periods(like, full[None, :])[0]
    assert abs(p_c - 2.04 * 10.95) < 0.002
    assert abs(2.04 * eph.period_days - 2.04 * 10.95) > 0.01  # the naive estimate is off


def test_simulators_agree_on_the_companions_transits() -> None:
    pytest.importorskip("ttvfast")
    from ttvcompanion.simulation.nbody import TTVFastSimulator

    theta = np.array([np.log10(30), 2.06, 0.05, 1.0, 2.0, np.log10(70), 0.03, 0.5])
    system = to_system(theta, np.array([43.0, 0.85]), phase_b=1.0)
    reb = ReboundSimulator().transit_times(system, 1400.0, planet=1)
    fast = TTVFastSimulator().transit_times(system, 1400.0, planet=1)
    assert len(reb) == len(fast) == pytest.approx(1400.0 / (2.06 * 43.0), abs=1)
    assert np.max(np.abs(reb - fast)) * 1440 < 1.0  # minutes


@pytest.mark.slow
def test_joint_fit_recovers_a_two_transiting_planet_system() -> None:
    """Both planets transit: the joint fit finds the truth from a wrong period
    ratio and phase, because the companion's own transits pin them down."""
    from ttvcompanion.domain import TransitTimes
    from ttvcompanion.inference.check import joint_fit

    cfg = load_config(ROOT / "configs" / "benchmarks.yaml")
    prior = CompanionPrior(cfg.prior)
    observer = ObservationModel(cfg.observation)
    sim = ReboundSimulator()
    theta = np.array([np.log10(30), 2.06, 0.05, 1.0, 2.0, np.log10(70), 0.03, 0.5])
    system = to_system(theta, np.array([43.0, 0.85]), phase_b=1.0)
    rng = np.random.default_rng(5)
    t_b = observer.observe(sim.transit_times(system, observer.span_days), rng)
    t_c_sim = sim.transit_times(system, observer.span_days, planet=1)
    sig = np.full(len(t_c_sim), 3.0 / 1440)
    t_c = TransitTimes(
        epochs=np.arange(len(t_c_sim)),
        times_bjd=t_c_sim + observer.t_start + rng.normal(0, sig),
        sigma_days=sig,
        missions=t_b.missions[:1] * len(t_c_sim),
    )
    eph = fit_linear_ephemeris(t_b)
    full = np.append(theta, 43.0 / eph.period_days - 1.0)
    like = TimingLikelihood(t_b, prior.names, 0.85, observer.t_start, sim, companion=t_c)
    start = full.copy()
    start[1], start[4] = 2.9, 5.0  # wrong family and phase: only c's times can fix them
    res = joint_fit(like, start[None, :], prior.theta_bounds, starts=1, phases=12)
    n = res.n_b + res.n_c
    assert res.chi2 < n + 4 * np.sqrt(2 * n)
    assert res.fits
    assert abs(res.theta[1] - 2.06) < 0.01


def test_refine_survives_unstable_steps_in_a_joint_fit() -> None:
    """In a joint fit the residual vector has b's and the companion's transits.
    If a step turns unstable, refine's fallback must have the same length, or
    least_squares crashes on a shape mismatch (31 vs 44 for Kepler-396)."""
    from ttvcompanion.inference.likelihood import UnstableSystemError, refine

    class FakeJointLikelihood:
        names = ("x", "y")
        transits = np.zeros(31)  # b's transits only
        sigma_all = np.ones(44)  # b's + the companion's

        def __init__(self) -> None:
            self.calls = 0

        def residuals(self, theta: np.ndarray) -> np.ndarray:
            self.calls += 1
            if self.calls > 1:  # stable at the start, unstable after
                raise UnstableSystemError("test")
            return np.full(44, 0.5)

        def chi2(self, theta: np.ndarray) -> float:
            return float("inf")

    like = FakeJointLikelihood()
    _, chi2 = refine(like, np.array([0.5, 0.5]), np.zeros(2), np.ones(2), max_evals=5)  # type: ignore[arg-type]
    assert chi2 == float("inf")
    assert like.calls > 1


def test_mission_offsets_recover_an_injected_shift() -> None:
    """A constant shift of one mission ruins the plain fit; free offsets find its size."""
    pytest.importorskip("ttvfast")
    from ttvcompanion.domain import Mission, TransitTimes
    from ttvcompanion.simulation.nbody import TTVFastSimulator

    cfg = load_config(ROOT / "configs" / "benchmarks.yaml")
    names = CompanionPrior(cfg.prior).names
    observer = ObservationModel(cfg.observation)
    sim = TTVFastSimulator()
    theta = np.array([np.log10(30), 2.06, 0.05, 1.0, 2.0, np.log10(70), 0.03, 0.5])
    system = to_system(theta, np.array([43.0, 0.85]), phase_b=1.0)
    rng = np.random.default_rng(8)

    def observed(planet: int, shift_min: float) -> TransitTimes:
        t = sim.transit_times(system, observer.span_days, planet=planet)
        late = np.arange(len(t)) >= 0.7 * len(t)
        sig = np.full(len(t), 1.0 / 1440)
        return TransitTimes(
            epochs=np.arange(len(t)),
            times_bjd=t + observer.t_start + rng.normal(0, sig) + late * shift_min / 1440,
            sigma_days=sig,
            missions=tuple(Mission.TESS if x else Mission.KEPLER for x in late),
        )

    t_b, t_c = observed(0, 20.0), observed(1, -15.0)
    full = np.append(theta, 43.0 / fit_linear_ephemeris(t_b).period_days - 1.0)
    like = TimingLikelihood(t_b, names, 0.85, observer.t_start, sim, companion=t_c)
    free = like.with_mission_offsets()
    n = like.n_time
    assert like.chi2(full) > 5 * n
    assert abs(free.chi2(full) - n) < 4 * np.sqrt(2 * n)
    offsets = free.mission_offsets(full)
    assert offsets["b"]["tess"] * 1440 == pytest.approx(20.0, abs=2.0)
    assert offsets["c"]["tess"] * 1440 == pytest.approx(-15.0, abs=2.0)
    assert like.mission_offsets(full) == {"b": {}}  # the original is untouched

    one = TransitTimes(t_b.epochs, t_b.times_bjd, t_b.sigma_days)
    with pytest.raises(ValueError, match="two or more missions"):
        TimingLikelihood(one, names, 0.85, observer.t_start, sim).with_mission_offsets()
