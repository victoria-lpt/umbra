import numpy as np
import pytest

from umbra.config import ExperimentConfig
from umbra.domain import PlanetarySystem, PlanetParams, StarParams
from umbra.simulation.dataset import build_dataset
from umbra.simulation.features import decode_block, encode, feature_dim
from umbra.simulation.nbody import ReboundSimulator, UnstableSystemError, is_hill_stable
from umbra.simulation.observe import ObservationModel
from umbra.simulation.prior import THETA_NAMES, CompanionPrior, to_system
from umbra.timing.ephemeris import timing_residuals


def _system(mass_c: float, period_ratio: float, ecc_c: float = 0.0) -> PlanetarySystem:
    return PlanetarySystem(
        star=StarParams(mass_msun=1.0),
        planets=(
            PlanetParams(mass_earth=5.0, period_days=10.0),
            PlanetParams(mass_earth=mass_c, period_days=10.0 * period_ratio, eccentricity=ecc_c),
        ),
    )


class TestPrior:
    def test_samples_within_bounds(self, cfg: ExperimentConfig, rng: np.random.Generator) -> None:
        prior = CompanionPrior(cfg.prior)
        for _ in range(100):
            theta, ctx = prior.sample(rng)
            assert theta.shape == (len(THETA_NAMES),)
            assert np.all(theta >= prior.theta_bounds.low)
            assert np.all(theta <= prior.theta_bounds.high)
            system = to_system(theta, ctx)
            assert system.planets[1].period_days > system.planets[0].period_days


class TestNBody:
    def test_massless_companion_gives_linear_ephemeris(self) -> None:
        times = ReboundSimulator().transit_times(_system(1e-6, 2.3), span_days=400)
        assert len(times) == pytest.approx(40, abs=1)
        np.testing.assert_allclose(np.diff(times), 10.0, atol=1e-4)

    def test_near_resonant_companion_produces_ttvs(self) -> None:
        # 2:1 near-resonance with a Jupiter-mass companion: TTVs of order minutes+.
        times = ReboundSimulator().transit_times(_system(300.0, 2.05), span_days=1500)
        n = np.arange(len(times))
        oc = times - np.polyval(np.polyfit(n, times, 1), n)
        assert np.ptp(oc) * 1440 > 1.0

    def test_hill_unstable_is_rejected(self) -> None:
        system = _system(3000.0, 1.05)
        assert not is_hill_stable(system)
        with pytest.raises(UnstableSystemError):
            ReboundSimulator().transit_times(system, span_days=100)


class TestObservation:
    def test_only_inside_windows_and_reproducible(self, cfg: ExperimentConfig) -> None:
        obs = ObservationModel(cfg.observation)
        true_times = np.arange(0.0, obs.span_days, 7.3)
        a = obs.observe(true_times, np.random.default_rng(0))
        b = obs.observe(true_times, np.random.default_rng(0))
        np.testing.assert_array_equal(a.times_bjd, b.times_bjd)
        inside = np.zeros(len(a), dtype=bool)
        for w in cfg.observation.windows:
            inside |= (a.times_bjd > w.start - 0.1) & (a.times_bjd < w.end + 0.1)
        assert inside.all()
        assert 0 < len(a) < len(true_times)


class TestFeatures:
    def test_encode_layout_and_mask(self, cfg: ExperimentConfig, rng: np.random.Generator) -> None:
        obs = ObservationModel(cfg.observation)
        transits = obs.observe(np.arange(0.0, obs.span_days, 11.0), rng)
        resid = timing_residuals(transits)
        max_t = cfg.observation.max_transits
        x = encode(
            resid,
            np.array([11.0, 1.0]),
            t_ref=obs.t_start,
            span_days=obs.span_days,
            max_transits=max_t,
        )
        assert x.shape == (feature_dim(max_t),)
        block, ctx = decode_block(x, max_t)
        assert block[:, 3].sum() == len(transits)
        assert np.all(block[len(transits) :] == 0)
        assert ctx[0] == pytest.approx(np.log(11.0))

    def test_overflow_raises(self, cfg: ExperimentConfig, rng: np.random.Generator) -> None:
        obs = ObservationModel(cfg.observation)
        resid = timing_residuals(obs.observe(np.arange(0.0, obs.span_days, 11.0), rng))
        with pytest.raises(ValueError, match="max_transits"):
            encode(
                resid,
                np.array([11.0, 1.0]),
                t_ref=obs.t_start,
                span_days=obs.span_days,
                max_transits=5,
            )


@pytest.mark.slow
def test_build_small_dataset(cfg: ExperimentConfig, rng: np.random.Generator) -> None:
    data = build_dataset(cfg, ReboundSimulator(), n=3, rng=rng)
    assert data.theta.shape == (3, len(THETA_NAMES))
    assert np.isfinite(data.x).all()
