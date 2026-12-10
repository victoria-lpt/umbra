"""Tests for: TTVFast backend, measured-noise sampling, eccentric prior, run records."""

from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from ttvcompanion.config import ExperimentConfig, ObservationConfig, ObservationWindow
from ttvcompanion.data.store import save_transit_times
from ttvcompanion.domain import Mission, PlanetarySystem, PlanetParams, StarParams, TransitTimes
from ttvcompanion.runrecord import calibration_verdict, read_record, record_path, write_record
from ttvcompanion.simulation.nbody import ReboundSimulator, make_simulator
from ttvcompanion.simulation.observe import ObservationModel
from ttvcompanion.simulation.prior import (
    CORE_THETA_NAMES,
    DERIVED_NAMES,
    ECC_B_NAMES,
    CompanionPrior,
    to_system,
)


def _oc(times: np.ndarray) -> np.ndarray:
    n = np.arange(len(times))
    return times - np.polyval(np.polyfit(n, times, 1), n)


class TestTTVFastBackend:
    def test_matches_rebound(self) -> None:
        pytest.importorskip("ttvfast")
        system = PlanetarySystem(
            StarParams(1.1),
            (PlanetParams(5, 7.3, 0.1, 4.0, 0.3), PlanetParams(60, 16.0, 0.15, 5.5, 2.2)),
        )
        rb = ReboundSimulator().transit_times(system, 800)
        tf = make_simulator("ttvfast").transit_times(system, 800)
        assert len(rb) == len(tf)
        np.testing.assert_allclose(tf, rb, atol=0.5 / 1440)  # within 30 s
        assert np.ptp(_oc(tf)) == pytest.approx(np.ptp(_oc(rb)), rel=0.01)

    def test_matches_rebound_for_massive_companion_near_resonance(self) -> None:
        """Kepler-88-like: 0.7 Jupiter masses near 2:1, 10-hour TTVs. Element
        conventions matter most here; the two backends must agree to < 0.5 min."""
        pytest.importorskip("ttvfast")
        system = PlanetarySystem(
            StarParams(0.99),
            (PlanetParams(9.0, 10.95, 0.05, 0.5, 2.0), PlanetParams(214.0, 22.33, 0.06, 1.0, 2.0)),
        )
        rb = ReboundSimulator().transit_times(system, 1470)
        tf = make_simulator("ttvfast").transit_times(system, 1470)
        assert len(rb) == len(tf)
        assert np.ptp(_oc(rb)) > 300 / 1440  # really a large-TTV system
        np.testing.assert_allclose(tf, rb, atol=0.5 / 1440)

    def test_unknown_backend(self) -> None:
        with pytest.raises(ValueError, match="unknown"):
            make_simulator("nbody9000")


class TestMeasuredNoise:
    def test_sigmas_drawn_from_measured_file(self, tmp_path: Path) -> None:
        measured = np.array([2.0, 5.0, 9.0]) / 1440
        tt = TransitTimes(np.arange(3), np.array([1.0, 2.0, 3.0]), measured, (Mission.KEPLER,) * 3)
        save_transit_times(tt, tmp_path / "m.ecsv")
        cfg = ObservationConfig(
            windows=(
                ObservationWindow(
                    mission=Mission.KEPLER,
                    start=0.0,
                    end=500.0,
                    sigma_minutes=99.0,
                    sigma_file=tmp_path / "m.ecsv",
                ),
            ),
            max_transits=200,
            missing_fraction=0.0,
        )
        obs = ObservationModel(cfg).observe(np.arange(0.0, 500.0, 5.0), np.random.default_rng(0))
        drawn = np.unique(np.round(obs.sigma_days * 1440, 6))
        assert set(drawn) <= {2.0, 5.0, 9.0}
        assert len(drawn) == 3  # all measured values used, constant 99 min never used


class TestEccentricPrior:
    def test_adds_two_nuisance_parameters(self, cfg: ExperimentConfig) -> None:
        assert CompanionPrior(cfg.prior).sampled_names == CORE_THETA_NAMES
        ecc_cfg = cfg.prior.model_copy(update={"transiting_eccentricity": (0.0, 0.2)})
        prior = CompanionPrior(ecc_cfg)
        assert prior.sampled_names == CORE_THETA_NAMES + ECC_B_NAMES
        assert prior.names == CORE_THETA_NAMES + ECC_B_NAMES + DERIVED_NAMES
        theta, ctx = prior.sample(np.random.default_rng(0))
        assert len(theta) == 8 and 0.0 <= theta[6] <= 0.2
        system = to_system(theta, ctx)
        assert system.transiting.eccentricity == pytest.approx(theta[6])


class TestRunRecord:
    def test_gate_flags_only_overconfidence(self) -> None:
        levels = [0.5, 0.68, 0.95]
        ok, _ = calibration_verdict(levels, {"a": [0.52, 0.70, 0.99]})  # slightly wide: fine
        assert ok
        bad, problems = calibration_verdict(levels, {"a": [0.30, 0.50, 0.80]})
        assert not bad and len(problems) == 3

    def test_write_and_read(self, tmp_path: Path) -> None:
        model = tmp_path / "posterior.pt"
        write_record(model, {"calibration": None})
        assert record_path(model).name == "posterior.run.json"
        assert read_record(model)["calibration"] is None
        assert "created" in read_record(model)

    def test_infer_refuses_unvalidated_model(self, tmp_path: Path) -> None:
        from ttvcompanion.cli import app

        model = tmp_path / "posterior.pt"
        model.write_bytes(b"")
        write_record(model, {"calibration": None})
        result = CliRunner().invoke(app, ["infer", str(model), str(tmp_path / "t.ecsv")])
        assert result.exit_code == 2
        assert "has not been validated" in result.output


class TestGuidedStack:
    @staticmethod
    def _segments(rng, offset: float | None, n: int = 6, noise: float = 5.8e-3):  # type: ignore[no-untyped-def]
        from ttvcompanion.timing.measure import trapezoid
        from ttvcompanion.timing.stacked import Segment

        segs = []
        for k in range(n):
            mu = 100.0 + 10.95 * k
            t = np.arange(mu - 6.0, mu + 6.0, 2 / 1440)  # TESS 2-min cadence, +/- 6 days
            f = np.ones_like(t)
            if offset is not None:
                f = trapezoid(t, mu + offset, 1.5e-3, 0.152, 0.019)
            segs.append(Segment(t, f + rng.normal(0, noise, len(t)), np.full(len(t), noise), mu))
        return segs

    def test_recovers_faint_stacked_signal(self) -> None:
        from ttvcompanion.timing.stacked import stacked_offset_search

        rng = np.random.default_rng(3)
        # Per-transit SNR ~2.7 (undetectable alone); 6 stacked -> detectable.
        segs = self._segments(rng, offset=0.05)
        null = np.concatenate([np.linspace(-5, -1, 30), np.linspace(1, 5, 30)])
        r = stacked_offset_search(segs, 1.5e-3, 0.152, half_width=0.2, null_shifts=null)
        assert abs(r.best_offset - 0.05) < 3 * r.offset_err + 0.01
        assert r.false_alarm_prob < 0.05

    def test_pure_noise_is_not_a_detection(self) -> None:
        from ttvcompanion.timing.stacked import stacked_offset_search

        rng = np.random.default_rng(4)
        segs = self._segments(rng, offset=None)
        null = np.concatenate([np.linspace(-5, -1, 30), np.linspace(1, 5, 30)])
        r = stacked_offset_search(segs, 1.5e-3, 0.152, half_width=0.2, null_shifts=null)
        assert r.false_alarm_prob > 0.05


def test_predictive_times_aligns_epochs() -> None:
    from ttvcompanion.domain import LinearEphemeris
    from ttvcompanion.inference.predict import predictive_times

    eph = LinearEphemeris(t0_bjd=1000.3, period_days=10.95, t0_err=0, period_err=0)
    theta = np.array([[-0.4, 2.6, 0.0, 0.0, 0.0, 0.5, 0.0]] * 5)  # tiny, far companion
    names = CORE_THETA_NAMES + DERIVED_NAMES
    pred = predictive_times(
        theta,
        names,
        10.95,
        1.0,
        eph,
        1000.0,
        1300.0,
        ReboundSimulator(),
        3,
        np.random.default_rng(0),
    )
    e = pred.first_epoch + 3
    assert np.nanmedian(pred.for_epoch(e)) == pytest.approx(1000.3 + e * 10.95, abs=0.01)


def test_system_from_posterior_handles_models_without_offset() -> None:
    from ttvcompanion.simulation.prior import system_from_posterior

    theta = np.array([2.0, 2.0, 0.05, 1.0, 2.0, 1.0])
    system = system_from_posterior(theta, CORE_THETA_NAMES, 10.95, 1.0, 0.0)
    assert system.transiting.period_days == pytest.approx(10.95)
