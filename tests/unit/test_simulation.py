import numpy as np
import pytest

from umbra.config import ExperimentConfig
from umbra.domain import PlanetarySystem, PlanetParams, StarParams
from umbra.simulation.features import (
    decode_block,
    encode_context,
    encode_rows,
    feature_dim,
    pad_batch,
)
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
            assert np.all(theta >= prior.sampled_bounds.low)
            assert np.all(theta <= prior.sampled_bounds.high)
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
    def test_rows_are_float32_and_pad_layout(
        self, cfg: ExperimentConfig, rng: np.random.Generator
    ) -> None:
        obs = ObservationModel(cfg.observation)
        transits = obs.observe(np.arange(0.0, obs.span_days, 11.0), rng)
        rows = encode_rows(timing_residuals(transits), t_ref=obs.t_start, span_days=obs.span_days)
        ctx = encode_context(np.array([11.0, 1.0]))
        assert rows.dtype == np.float32 and rows.shape == (len(transits), 3)

        width = cfg.observation.max_transits
        x = pad_batch([rows], ctx[None, :], width)
        assert x.shape == (1, feature_dim(width))
        block, context = decode_block(x[0], width)
        assert block[:, 3].sum() == len(transits)  # mask counts real transits
        assert np.all(block[len(transits) :] == 0)  # padding is zero
        np.testing.assert_allclose(block[: len(transits), :3], rows, rtol=1e-6)
        assert context[0] == pytest.approx(np.log(11.0))

    def test_pad_overflow_raises(self) -> None:
        rows = np.zeros((6, 3), dtype=np.float32)
        with pytest.raises(ValueError, match="width"):
            pad_batch([rows], np.zeros((1, 2), dtype=np.float32), width=5)
