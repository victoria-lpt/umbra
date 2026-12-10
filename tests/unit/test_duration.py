"""TDV simulator tests (design docs/design/tdv.md §5, tests 1-4)."""

import numpy as np
import pytest
from scipy.optimize import least_squares

from ttvcompanion.domain import FloatArray, PlanetarySystem, PlanetParams, StarParams
from ttvcompanion.simulation.duration import (
    NonTransitingError,
    chord_duration,
    linear_coefficient,
    stretch,
    transit_duration_variations,
)
from ttvcompanion.simulation.nbody import (
    ReboundSimulator,
    TransitStateSimulator,
    TTVFastSimulator,
    make_simulator,
)

GAUSS_K2 = 0.01720209895**2  # G in AU^3 / (Msun day^2), as REBOUND uses


def _keplerian_states(
    e: float, omega: FloatArray, period: float = 10.0
) -> tuple[FloatArray, FloatArray]:
    """Analytic r and sky speed at transit in the finder's frame (observer +x, transit at θ = 0)."""
    a = (GAUSS_K2 * period**2 / (4 * np.pi**2)) ** (1 / 3)
    k = e * np.cos(omega)
    n = 2 * np.pi / period
    return a * (1 - e**2) / (1 + k), n * a * (1 + k) / np.sqrt(1 - e**2)


def _sinusoid_amplitude(t: FloatArray, y: FloatArray, period: float) -> float:
    w = 2 * np.pi * t / period
    design = np.column_stack([np.ones_like(t), t, np.sin(w), np.cos(w)])
    coef = np.linalg.lstsq(design, y, rcond=None)[0]
    return float(np.hypot(coef[2], coef[3]))


# --------------------------------------------------------------------------
# Test 1: duration model
# --------------------------------------------------------------------------


class TestDurationModel:
    def test_circular_edge_on_gives_zero(self) -> None:
        r, v = np.full(30, 0.09), np.full(30, 0.057)
        assert np.all(transit_duration_variations(r, v) == 0.0)
        assert np.allclose(transit_duration_variations(r, v, 0.6, 0.05), 0.0, atol=1e-15)

    def test_eccentric_matches_analytic(self) -> None:
        """b̄ = 0: D ∝ 1/v ∝ (1 + e cos ω)⁻¹ (the finder's frame; e sin ω in the usual one)."""
        e, omega = 0.2, np.linspace(0.0, 2 * np.pi, 40)
        r, v = _keplerian_states(e, omega)
        d = 1.0 / (1.0 + e * np.cos(omega))
        np.testing.assert_allclose(transit_duration_variations(r, v), d / d.mean() - 1, atol=1e-12)

    def test_rebound_states_match_keplerian_orbit(self) -> None:
        """A lone eccentric planet: r and v_sky at transit agree with the two-body formulas."""
        for e, omega in ((0.1, 0.3), (0.3, 2.0), (0.2, 4.5)):
            system = PlanetarySystem(StarParams(1.0), (PlanetParams(0.0, 10.0, e, omega, 1.0),))
            st = ReboundSimulator().transit_states(system, 40.0)
            r, v = _keplerian_states(e, np.array([omega]))
            np.testing.assert_allclose(st.r, r[0], rtol=1e-6)
            np.testing.assert_allclose(st.v_sky, v[0], rtol=1e-6)
            np.testing.assert_allclose(np.diff(st.times), 10.0, atol=1e-6)

    @pytest.mark.parametrize(
        ("impact_b", "p"), [(0.0, 0.0), (0.3, 0.02), (0.5, 0.08), (0.85, 0.03)]
    )
    def test_linearisation(self, impact_b: float, p: float) -> None:
        """Small δk: tdv ≈ -δk (1 - b̄²/(AB)); the b term opposes the velocity term."""
        e, omega = 0.002, np.linspace(0.0, 2 * np.pi, 64, endpoint=False)
        r, v = _keplerian_states(e, omega)
        tdv = transit_duration_variations(r, v, impact_b, p)
        dk = e * np.cos(omega)
        want = -(dk - dk.mean()) * linear_coefficient(impact_b, p)
        np.testing.assert_allclose(tdv, want, atol=0.01 * np.max(np.abs(want)) + 1e-12)

    def test_b_term_cancels_velocity_term_near_0p7(self) -> None:
        assert linear_coefficient(0.0) == 1.0
        assert linear_coefficient(1 / np.sqrt(2)) == pytest.approx(0.0, abs=1e-12)
        assert linear_coefficient(0.85, 0.03) < 0.0

    def test_weights_set_the_reference(self) -> None:
        r, v = np.full(4, 0.1), np.array([1.0, 1.0, 1.0, 0.5])
        w = np.array([1.0, 1.0, 1.0, 0.0])
        np.testing.assert_allclose(transit_duration_variations(r, v, weights=w), [0, 0, 0, 1])

    def test_grazing_is_continuous_and_finite(self) -> None:
        p = 0.1
        b = np.linspace(0.85, 1.09, 200)  # crosses 1 - p = 0.9 into grazing
        d = chord_duration(b, p)
        assert np.all(np.isfinite(d)) and np.all(np.diff(d) < 0)
        assert np.max(np.abs(np.diff(d))) < 0.02
        assert float(chord_duration(1 - p, p)) == pytest.approx(
            0.5 * np.sqrt((1 + p) ** 2 - (1 - p) ** 2)
        )
        # Grazing at b̄ = 0.95 still gives finite TDVs.
        r = 0.1 * (1 + 0.01 * np.sin(np.arange(20.0)))
        tdv = transit_duration_variations(r, np.ones(20), 0.95, p)
        assert np.all(np.isfinite(tdv)) and np.ptp(tdv) > 0

    def test_non_transiting_is_rejected(self) -> None:
        r = np.array([0.10, 0.11])
        with pytest.raises(NonTransitingError):
            stretch(r, np.ones(2), impact_b=1.06, radius_ratio=0.05)  # b_1 = 1.11 > 1.05
        with pytest.raises(NonTransitingError):
            stretch(np.full(2, 0.1), np.ones(2), impact_b=1.2, radius_ratio=0.05)
        with pytest.raises(ValueError, match="radius_ratio"):
            stretch(r, np.ones(2), 0.5, 1.5)


# Holczer-style check of S(b): a limb-darkened, 30-min-averaged transit is
# fitted with a stretched template (free depth), as Holczer et al. fit theirs.

_RHO = (np.arange(600) + 0.5) / 600


def _light_curve(z: FloatArray, p: float, u1: float = 0.4, u2: float = 0.25) -> FloatArray:
    """Quadratic limb darkening, by integrating the covered fraction of each annulus."""
    mu = np.sqrt(1 - _RHO**2)
    intensity = (1 - u1 * (1 - mu) - u2 * (1 - mu) ** 2) * _RHO
    z = np.maximum(z, 1e-9)[:, None]
    cos_phi = (_RHO**2 + z**2 - p**2) / (2 * _RHO * z)
    covered = np.arccos(np.clip(cos_phi, -1.0, 1.0)) / np.pi
    out: FloatArray = 1 - (covered * intensity).sum(1) / intensity.sum()
    return out


def _binned(
    t: FloatArray, b: float, p: float, speed: float = 2 / 3, cadence: float = 0.5
) -> FloatArray:
    """Flux averaged over `cadence` hours; speed in stellar radii per hour (~3 h transit)."""
    sub = (np.arange(9) + 0.5) / 9 * cadence - cadence / 2
    tt = (t[:, None] + sub).ravel()
    return _light_curve(np.sqrt(b**2 + (speed * tt) ** 2), p).reshape(len(t), len(sub)).mean(1)


def _fitted_stretch(b: float, impact_b: float, p: float) -> float:
    t = np.linspace(-4.0, 4.0, 321)
    data = _binned(t, b, p)

    def resid(q: FloatArray) -> FloatArray:
        return 1 - q[1] * (1 - _binned(t / q[0], impact_b, p)) - data

    return float(least_squares(resid, [1.0, 1.0], x_scale=[0.01, 0.01]).x[0])


def _stretch_slopes(impact_b: float, p: float, eps: float = 0.02) -> tuple[float, float]:
    """d ln s / d ln b from the template fit and from the chord-duration S(b)."""
    hi, lo = impact_b * (1 + eps), impact_b * (1 - eps)
    fit = np.log(_fitted_stretch(hi, impact_b, p) / _fitted_stretch(lo, impact_b, p)) / (2 * eps)
    chord = np.log(chord_duration(hi, p) / chord_duration(lo, p)) / (2 * eps)
    return float(fit), float(chord)


def test_chord_stretch_matches_template_fit() -> None:
    """b̄ = 0.5, p = 0.05: the b term from S(b) is within 10% of a numerical stretch fit."""
    fit, chord = _stretch_slopes(0.5, 0.05)
    assert fit == pytest.approx(chord, rel=0.10)


@pytest.mark.slow
@pytest.mark.parametrize("p", [0.03, 0.08])
@pytest.mark.parametrize("impact_b", [0.2, 0.5, 0.7])
def test_chord_stretch_matches_template_fit_grid(impact_b: float, p: float) -> None:
    """Within 10% of the b term up to b̄ = 0.7. (At b̄ = 0.85 it is 10-26% off, design §2.)"""
    fit, chord = _stretch_slopes(impact_b, p)
    assert fit == pytest.approx(chord, rel=0.10)


# --------------------------------------------------------------------------
# Tests 2-3: simulators
# --------------------------------------------------------------------------


def _backends() -> list[TransitStateSimulator]:
    sims: list[TransitStateSimulator] = [make_simulator("rebound")]
    try:
        import ttvfast  # noqa: F401
    except ImportError:
        return sims
    return [*sims, make_simulator("ttvfast")]


def test_zero_mass_companion_gives_zero_tdv() -> None:
    system = PlanetarySystem(
        StarParams(1.0),
        (PlanetParams(5.0, 10.0, 0.2, 1.0, 0.3), PlanetParams(0.0, 23.0, 0.1, 2.0, 1.0)),
    )
    for sim in _backends():
        st = sim.transit_states(system, 500.0)
        assert len(st.times) == 50
        tdv = transit_duration_variations(st.r, st.v_sky, 0.5, 0.05)
        assert np.max(np.abs(tdv)) < 1e-10, type(sim).__name__


def test_rebound_transit_times_unchanged() -> None:
    system = PlanetarySystem(
        StarParams(1.0), (PlanetParams(5.0, 10.0, 0.05), PlanetParams(30.0, 20.6, 0.05, 1.0, 1.0))
    )
    sim = ReboundSimulator()
    np.testing.assert_array_equal(
        sim.transit_states(system, 300.0).times, sim.transit_times(system, 300.0)
    )


AGREEMENT_SYSTEMS = [  # as in test_improvements.TestTTVFastBackend
    (
        PlanetarySystem(
            StarParams(1.1),
            (PlanetParams(5, 7.3, 0.1, 4.0, 0.3), PlanetParams(60, 16.0, 0.15, 5.5, 2.2)),
        ),
        800.0,
    ),
    (
        PlanetarySystem(
            StarParams(0.99),
            (PlanetParams(9.0, 10.95, 0.05, 0.5, 2.0), PlanetParams(214.0, 22.33, 0.06, 1.0, 2.0)),
        ),
        1470.0,
    ),
]


@pytest.mark.parametrize(("system", "span"), AGREEMENT_SYSTEMS)
def test_ttvfast_states_match_rebound(system: PlanetarySystem, span: float) -> None:
    """r and v_sky agree, TDVs to < 1e-4, and the tilt moves TTVFast times by < 1 s.

    TTVFast's mid-transit is the minimum sky separation, REBOUND's the y = 0
    crossing; with the tilt they differ by ~e P tilt² / (2π) (design open question 4).
    """
    pytest.importorskip("ttvfast")
    tf = TTVFastSimulator()
    rb, st = ReboundSimulator().transit_states(system, span), tf.transit_states(system, span)
    assert len(rb.times) == len(st.times)
    np.testing.assert_allclose(st.times, tf.transit_times(system, span), atol=1 / 86400)
    np.testing.assert_allclose(st.times, rb.times, atol=0.5 / 1440)
    np.testing.assert_allclose(st.r, rb.r, rtol=1e-5)
    np.testing.assert_allclose(st.v_sky, rb.v_sky, rtol=1e-5)
    for impact_b in (0.0, 0.5, 0.8):
        a = transit_duration_variations(rb.r, rb.v_sky, impact_b, 0.03)
        b = transit_duration_variations(st.r, st.v_sky, impact_b, 0.03)
        assert np.max(np.abs(a - b)) < 1e-4
    assert np.ptp(transit_duration_variations(rb.r, rb.v_sky)) > 1e-3  # a real TDV signal


# --------------------------------------------------------------------------
# Test 4: forced-eccentricity amplitude
# --------------------------------------------------------------------------


def test_tdv_amplitude_matches_forced_eccentricity_near_2to1() -> None:
    """Earth-mass pair at Δ = 0.02 from 2:1, b̄ = 0: the TDV amplitude is the forced
    eccentricity μ'|f|/(j|Δ|) of Lithwick, Xie & Wu (2012) to within a factor of 2
    (N-body: ~1.2x inner, ~0.8x outer; the rest is the semi-major-axis term), and
    barely depends on the free eccentricity."""
    mu = 3.0034896e-6
    sim = ReboundSimulator()

    def amplitudes(ecc_c: float) -> tuple[list[float], float]:
        system = PlanetarySystem(
            StarParams(1.0),
            (PlanetParams(1.0, 10.0, 0.0, 0.0, 0.0), PlanetParams(1.0, 20.4, ecc_c, 1.0, 1.0)),
        )
        states = [sim.transit_states(system, 2000.0, planet=k) for k in (0, 1)]
        pm = [np.polyfit(np.arange(len(s.times)), s.times, 1)[0] for s in states]
        delta = pm[1] / pm[0] / 2 - 1
        p_ttv = 1 / abs(2 / pm[1] - 1 / pm[0])
        amps = [
            _sinusoid_amplitude(s.times, transit_duration_variations(s.r, s.v_sky), p_ttv)
            for s in states
        ]
        return amps, float(delta)

    amps, delta = amplitudes(0.0)
    for amp, f in zip(amps, (1.190, 0.4284), strict=True):
        forced = mu * f / (2 * abs(delta))
        assert 0.5 * forced < amp < 2.0 * forced
    eccentric, _ = amplitudes(0.05)
    assert eccentric[0] == pytest.approx(amps[0], rel=0.05)
