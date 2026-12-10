import numpy as np
import pytest

from ttvcompanion.config import ExperimentConfig
from ttvcompanion.domain import PlanetarySystem, PlanetParams, StarParams
from ttvcompanion.simulation.features import (
    decode_block,
    encode_context,
    encode_rows,
    feature_dim,
    pad_batch,
)
from ttvcompanion.simulation.nbody import (
    EARTH_TO_SUN,
    HILL_FACTOR,
    ReboundSimulator,
    TTVFastSimulator,
    UnstableSystemError,
    is_hill_stable,
    make_simulator,
)
from ttvcompanion.simulation.observe import ObservationModel
from ttvcompanion.simulation.prior import THETA_NAMES, CompanionPrior, to_system
from ttvcompanion.timing.ephemeris import timing_residuals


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


def _gap_in_hill_radii(system: PlanetarySystem) -> float:
    """(outer pericentre - inner apocentre) / mutual Hill radius, for a two-planet system."""
    star = system.star.mass_msun
    inner, outer = system.planets
    a1, a2 = (((p.period_days / 365.25) ** 2 * star) ** (1 / 3) for p in (inner, outer))
    rh = ((inner.mass_earth + outer.mass_earth) * EARTH_TO_SUN / (3 * star)) ** (1 / 3)
    gap = a2 * (1 - outer.eccentricity) - a1 * (1 + inner.eccentricity)
    return gap / (rh * (a1 + a2) / 2)


class TestHillFactor:
    """The opt-in relaxed Hill pre-filter (research log section 23)."""

    # Two 5 M_earth planets 2.8 mutual Hill radii apart: below Gladman's 2 sqrt(3).
    close = _system(5.0, 1.0947)

    def test_default_is_gladman(self) -> None:
        assert np.isclose(HILL_FACTOR, 2 * np.sqrt(3))
        assert ReboundSimulator().hill_factor == HILL_FACTOR
        assert TTVFastSimulator().hill_factor == HILL_FACTOR
        for backend in ("rebound", "ttvfast"):
            assert make_simulator(backend).hill_factor == HILL_FACTOR  # type: ignore[attr-defined]

    def test_factor_sets_the_threshold(self) -> None:
        gap = _gap_in_hill_radii(self.close)
        assert 2.7 < gap < 2.9
        assert not is_hill_stable(self.close)
        assert not is_hill_stable(self.close, gap + 0.05)
        assert is_hill_stable(self.close, gap - 0.05)

    def test_zero_rejects_only_crossing_orbits(self) -> None:
        assert is_hill_stable(self.close, 0.0)
        crossing = _system(5.0, 1.0947, ecc_c=0.2)
        assert _gap_in_hill_radii(crossing) < 0
        assert not is_hill_stable(crossing, 0.0)

    def test_none_skips_separation_but_keeps_period_order(self) -> None:
        assert is_hill_stable(_system(5.0, 1.0947, ecc_c=0.2), None)
        assert not is_hill_stable(_system(5.0, 0.9), None)
        assert not is_hill_stable(_system(5.0, 1.0), None)

    @pytest.mark.parametrize("backend", ["rebound", "ttvfast"])
    def test_simulators_honour_the_factor(self, backend: str) -> None:
        if backend == "ttvfast":
            pytest.importorskip("ttvfast")
        with pytest.raises(UnstableSystemError):
            make_simulator(backend).transit_times(self.close, span_days=200)
        for factor in (2.5, 0.0, None):
            times = make_simulator(backend, hill_factor=factor).transit_times(
                self.close, span_days=200
            )
            assert len(times) == pytest.approx(20, abs=1)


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


def test_ttvs_match_lithwick_xie_wu_near_2to1() -> None:
    """Earth-mass pair at Delta = 0.02 from 2:1: N-body TTV amplitudes within 15% of LXW 2012."""
    import numpy as np

    from ttvcompanion.domain import PlanetarySystem, PlanetParams, StarParams
    from ttvcompanion.simulation.nbody import make_simulator

    p, p2 = 10.0, 20.0 * 1.02
    system = PlanetarySystem(
        StarParams(1.0), (PlanetParams(1.0, p, 0.0, 0.0, 0.0), PlanetParams(1.0, p2, 0.0, 0.0, 1.0))
    )
    sim = make_simulator("rebound")
    mu = 3.0034896e-6
    amps = []
    for planet in (0, 1):
        t = sim.transit_times(system, 2000.0, planet=planet)
        n = np.arange(len(t), dtype=float)
        pm = np.polyfit(n, t, 1)[0]
        amps.append((t, pm))
    (t1, pm1), (t2, pm2) = amps
    delta = pm2 / pm1 / 2 - 1
    p_ttv = 1 / abs(2 / pm2 - 1 / pm1)
    expected = (
        pm1 * mu * 1.190 / (np.pi * 2 ** (2 / 3) * abs(delta)),
        pm2 * mu * 0.4284 / (np.pi * 2 * abs(delta)),
    )
    for t, want in zip((t1, t2), expected, strict=True):
        w = 2 * np.pi * t / p_ttv
        design = np.column_stack([np.ones(len(t)), np.arange(len(t)), np.sin(w), np.cos(w)])
        coef = np.linalg.lstsq(design, t, rcond=None)[0]
        assert np.hypot(coef[2], coef[3]) == pytest.approx(want, rel=0.15)
