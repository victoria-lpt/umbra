"""Optional second companion d (exterior to c) in the exact-likelihood path."""

from pathlib import Path

import numpy as np
import pytest

from ttvcompanion.config import PriorConfig, load_config
from ttvcompanion.domain import PlanetarySystem, PlanetParams, StarParams, TransitTimes
from ttvcompanion.inference.likelihood import TimingLikelihood, refine
from ttvcompanion.simulation.nbody import is_hill_stable, make_simulator
from ttvcompanion.simulation.observe import ObservationModel
from ttvcompanion.simulation.prior import (
    CORE_THETA_NAMES,
    D_NAMES,
    DERIVED_NAMES,
    ECC_B_NAMES,
    CompanionPrior,
    to_system,
)
from ttvcompanion.timing.ephemeris import fit_linear_ephemeris

ROOT = Path(__file__).resolve().parents[2]
THIRD = {"log10_mass_earth": (-0.5, 2.0), "period_ratio": (2.1, 4.6), "eccentricity": (0.0, 0.4)}


def _prior_cfg(third: dict[str, tuple[float, float]] | None = THIRD) -> PriorConfig:
    base = load_config(ROOT / "configs" / "benchmarks.yaml").prior.model_dump()
    return PriorConfig(**{**base, "third_planet": third})


def test_prior_appends_the_d_block_before_derived_names() -> None:
    prior = CompanionPrior(_prior_cfg())
    assert prior.names == CORE_THETA_NAMES + ECC_B_NAMES + D_NAMES + DERIVED_NAMES
    i = prior.names.index("period_ratio_d")
    assert prior.theta_bounds.low[i] == 2.1 and prior.theta_bounds.high[i] == 4.6
    assert len(prior.sample(np.random.default_rng(0))[0]) == 13


def test_two_planet_prior_is_unchanged() -> None:
    prior = CompanionPrior(_prior_cfg(None))
    assert prior.names == CORE_THETA_NAMES + ECC_B_NAMES + DERIVED_NAMES


def test_third_planet_bounds_are_validated() -> None:
    with pytest.raises(ValueError, match="period_ratio"):
        _prior_cfg({**THIRD, "period_ratio": (0.5, 2.0)})


def test_to_system_adds_d_as_planets_2() -> None:
    core = [np.log10(10), 2.06, 0.05, 1.0, 2.0, np.log10(9), 0.1, 0.5]
    d = [np.log10(4.5), 3.35, 0.02, 3.0, 4.0]
    two = to_system(np.array(core), np.array([43.0, 0.85]))
    three = to_system(np.array(core + d), np.array([43.0, 0.85]))
    assert len(two.planets) == 2 and three.planets[:2] == two.planets
    assert three.planets[2].period_days == pytest.approx(43.0 * 3.35)
    assert three.planets[2].mass_earth == pytest.approx(4.5)
    # circular b with d: 11 parameters
    assert len(to_system(np.array(core[:6] + d), np.array([43.0, 0.85])).planets) == 3
    with pytest.raises(ValueError, match="expected 6, 8, 11 or 13"):
        to_system(np.array(core + d[:2]), np.array([43.0, 0.85]))


def _system(p_d: float, m_d: float = 5.0, ecc_d: float = 0.0) -> PlanetarySystem:
    return PlanetarySystem(
        star=StarParams(mass_msun=0.85),
        planets=(
            PlanetParams(mass_earth=9.0, period_days=43.0),
            PlanetParams(mass_earth=4.0, period_days=88.5, eccentricity=0.1),
            PlanetParams(mass_earth=m_d, period_days=p_d, eccentricity=ecc_d),
        ),
    )


def test_hill_check_covers_every_neighbouring_pair() -> None:
    assert is_hill_stable(_system(144.0))
    assert not is_hill_stable(_system(90.0))  # d on top of c
    assert not is_hill_stable(_system(144.0, ecc_d=0.39))  # d's pericentre crosses c
    assert not is_hill_stable(_system(70.0))  # d inside c's orbit: not supported


def _three_planet_data() -> tuple[TimingLikelihood, TimingLikelihood, np.ndarray]:
    """Kepler-396-like b, c, d (Yeh et al. 2026 masses); b and c transit."""
    pytest.importorskip("ttvfast")
    cfg = load_config(ROOT / "configs" / "benchmarks.yaml")
    prior3 = CompanionPrior(_prior_cfg())
    observer = ObservationModel(cfg.observation)
    sim = make_simulator("ttvfast")
    b_c = [np.log10(4.2), 2.0587, 0.11, 4.0, 2.0, np.log10(9.2), 0.13, 3.4]
    d = [np.log10(4.5), 3.350, 0.05, 1.0, 5.0]
    theta = np.array([*b_c, *d])
    system = to_system(theta, np.array([43.0, 0.85]), phase_b=1.0)
    rng = np.random.default_rng(7)
    t_b = observer.observe(sim.transit_times(system, observer.span_days), rng)
    t_c_sim = sim.transit_times(system, observer.span_days, planet=1)
    sig = np.full(len(t_c_sim), 3.0 / 1440)
    t_c = TransitTimes(
        epochs=np.arange(len(t_c_sim)),
        times_bjd=t_c_sim + observer.t_start + rng.normal(0, sig),
        sigma_days=sig,
        missions=t_b.missions[:1] * len(t_c_sim),
    )
    full = np.append(theta, 43.0 / fit_linear_ephemeris(t_b).period_days - 1.0)
    like3 = TimingLikelihood(t_b, prior3.names, 0.85, observer.t_start, sim, companion=t_c)
    prior2 = CompanionPrior(_prior_cfg(None))
    like2 = TimingLikelihood(t_b, prior2.names, 0.85, observer.t_start, sim, companion=t_c)
    return like3, like2, full


def test_three_planet_likelihood_fits_at_the_truth_and_d_matters() -> None:
    like3, like2, full = _three_planet_data()
    n = len(like3.sigma_all)
    assert like3.chi2(full) < n + 4 * np.sqrt(2 * n)
    # The same b and c without d miss the times by far.
    without_d = np.concatenate([full[:8], full[-1:]])
    assert like2.chi2(without_d) > 5 * n


@pytest.mark.slow
def test_refine_recovers_a_three_planet_fit_from_a_perturbed_start() -> None:
    like3, _, full = _three_planet_data()
    prior = CompanionPrior(_prior_cfg())
    start = full.copy()
    i = {n: k for k, n in enumerate(prior.names)}
    start[i["log10_mass_d_earth"]] += 0.15
    start[i["log10_mass_b_earth"]] -= 0.1
    start[i["ecc_c"]] += 0.03
    best = start
    for _ in range(3):
        best, chi2 = refine(
            like3, best, prior.theta_bounds.low, prior.theta_bounds.high, max_evals=300
        )
    n = len(like3.sigma_all)
    assert chi2 < n + 4 * np.sqrt(2 * n)
