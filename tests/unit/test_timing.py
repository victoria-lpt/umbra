import numpy as np
import pytest
from astropy.time import Time

from ttvcompanion.domain import Mission, TransitTimes
from ttvcompanion.timing.ephemeris import fit_linear_ephemeris, timing_residuals
from ttvcompanion.timing.measure import measure_transit_time, trapezoid
from ttvcompanion.timing.timesys import bjd_to_mission, mission_to_bjd


class TestTimeSystems:
    def test_offsets(self) -> None:
        assert mission_to_bjd(0.0, Mission.TESS).jd == pytest.approx(2457000.0)
        assert mission_to_bjd(0.0, Mission.KEPLER).jd == pytest.approx(2454833.0)

    def test_round_trip(self) -> None:
        values = np.array([120.5, 1400.25])
        for mission in Mission:
            back = bjd_to_mission(mission_to_bjd(values, mission), mission)
            np.testing.assert_allclose(back, values, atol=1e-9)

    def test_utc_input_is_converted_to_tdb(self) -> None:
        # Same JD number in UTC vs TDB differs by ~69 s (leap seconds + 32.184 s).
        t_utc = Time(2459000.0, format="jd", scale="utc")
        diff_s = (bjd_to_mission(t_utc, Mission.TESS) - 2000.0) * 86400
        assert 60 < diff_s < 75


def _transits(oc: np.ndarray, sigma: float = 1e-3) -> TransitTimes:
    n = np.arange(len(oc), dtype=np.int64)
    return TransitTimes(
        epochs=n, times_bjd=2455000.0 + 10.0 * n + oc, sigma_days=np.full(len(n), sigma)
    )


class TestEphemeris:
    def test_recovers_exact_linear(self) -> None:
        eph = fit_linear_ephemeris(_transits(np.zeros(20)))
        assert eph.t0_bjd == pytest.approx(2455000.0)
        assert eph.period_days == pytest.approx(10.0)

    def test_residuals_expose_sinusoidal_ttv(self) -> None:
        n = np.arange(200)
        amp = 5.0 / 1440  # 5 minutes
        resid = timing_residuals(_transits(amp * np.sin(2 * np.pi * n / 37)))
        assert np.ptp(resid.oc_days) == pytest.approx(2 * amp, rel=0.05)

    def test_needs_two_transits(self) -> None:
        with pytest.raises(ValueError):
            fit_linear_ephemeris(_transits(np.zeros(1)))


class TestMeasure:
    def test_recovers_injected_mid_time(self, rng: np.random.Generator) -> None:
        t = np.linspace(-0.3, 0.3, 600)
        tc_true, noise = 0.0123, 2e-4
        flux = trapezoid(t, tc_true, depth=5e-3, duration=0.15, ingress=0.015)
        flux = flux + rng.normal(0, noise, len(t))
        fit = measure_transit_time(t, flux, np.full(len(t), noise), 0.0, 0.15, 4e-3)
        assert abs(fit.tc - tc_true) < 4 * fit.tc_err
        assert fit.tc_err < 5e-4  # < ~45 s for this SNR
