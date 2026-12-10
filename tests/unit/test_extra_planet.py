"""The "another planet is likely" warning of the physics check.

Fast tests cover the statistic and the trigger on synthetic residuals; slow
ones run the exact fits on Kepler-88 (must not warn) and Kepler-396 with
Kepler + TESS times of both planets (must warn), started from saved fits so
no trained network is needed.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from ttvcompanion.inference.check import (
    EXTRA_FAP_LIKELY,
    EXTRA_FAP_POSSIBLE,
    CheckResult,
    ExtraPlanet,
    clustered_fap,
    combined_fap,
    explain,
    extra_planet_note,
    judge_extra_planet,
    robust_jitter,
    time_chunks,
    unmodelled_signal,
)
from ttvcompanion.inference.likelihood import fit_jitter

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "examples" / "data"
DAY = 1440.0
PERIOD = 10.95


def _kepler_like(n: int = 110, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Transit times of a ~11 d planet over four years, ~10% missing; errors 2-8 min."""
    rng = np.random.default_rng(seed)
    epochs = np.sort(rng.choice(np.arange(int(n * 1.1)), n, replace=False))
    return 2454960.0 + PERIOD * epochs, rng.uniform(2, 8, n) / DAY


# --- trigger and helpers ------------------------------------------------------


def test_levels_follow_the_thresholds() -> None:
    assert EXTRA_FAP_LIKELY < EXTRA_FAP_POSSIBLE
    assert judge_extra_planet(None) is ExtraPlanet.NONE
    assert judge_extra_planet(float("nan")) is ExtraPlanet.NONE
    assert judge_extra_planet(0.5) is ExtraPlanet.NONE
    assert judge_extra_planet(EXTRA_FAP_POSSIBLE * 0.5) is ExtraPlanet.POSSIBLE
    assert judge_extra_planet(EXTRA_FAP_LIKELY * 0.5) is ExtraPlanet.LIKELY
    assert judge_extra_planet(0.5, likely=0.1, possible=0.9) is ExtraPlanet.POSSIBLE


def test_combined_fap_corrects_for_several_tests() -> None:
    assert combined_fap(0.01, 0.5) == pytest.approx(1 - 0.99**2)
    assert combined_fap(0.3) == pytest.approx(0.3)
    assert combined_fap(0.0, 1.0) == 0.0


def test_time_chunks_cover_every_transit_once_and_split_at_gaps() -> None:
    t, _ = _kepler_like(50)
    t = np.concatenate([t, t[-1] + 3000 + PERIOD * np.arange(4)])  # a TESS-like block
    chunks = time_chunks(t[::-1].copy(), PERIOD)  # order must not matter
    idx = np.sort(np.concatenate(chunks))
    assert np.array_equal(idx, np.arange(len(t)))
    late = {int(i) for i in np.flatnonzero(t[::-1] > t[49] + 1)}
    assert any({int(i) for i in c} == late for c in chunks)  # the late block is one chunk


def test_robust_jitter_ignores_a_few_missed_transits() -> None:
    rng = np.random.default_rng(1)
    _, sig = _kepler_like()
    r = rng.normal(0, 2 * sig)  # errors quoted 2x too small
    s = robust_jitter(r, sig)
    assert 1.2 < np.median(np.sqrt(sig**2 + s**2) / sig) < 2.8
    r_bad = r.copy()
    r_bad[-5:] += 200 / DAY  # five transits far off
    assert robust_jitter(r_bad, sig) < 1.5 * s
    assert fit_jitter(r_bad, sig) > 3 * s  # the maximum-likelihood jitter is pulled up
    assert robust_jitter(np.zeros(5), np.ones(5)) == 0.0


# --- the statistic on synthetic residuals ------------------------------------


def test_white_noise_rarely_warns_even_with_optimistic_error_bars() -> None:
    t, sig = _kepler_like()
    rng = np.random.default_rng(2)
    faps = [unmodelled_signal(t, rng.normal(0, 3 * sig), sig, PERIOD)[1] for _ in range(200)]
    levels = [judge_extra_planet(f) for f in faps]
    assert levels.count(ExtraPlanet.LIKELY) == 0
    assert levels.count(ExtraPlanet.POSSIBLE) <= 2


def test_a_leftover_sinusoid_warns() -> None:
    t, sig = _kepler_like()
    rng = np.random.default_rng(3)
    r = rng.normal(0, sig) + 15 / DAY * np.sin(2 * np.pi * t / 400.0)
    s, fap = unmodelled_signal(t, r, sig, PERIOD)
    assert judge_extra_planet(fap) is ExtraPlanet.LIKELY
    assert s > 0


def test_late_transits_a_fit_cannot_predict_warn() -> None:
    """Kepler-396-like: good fit to the early block, a later block hours off."""
    t, sig = _kepler_like(40)
    t_late = t[-1] + 2500 + 400 * np.arange(4)
    tt = np.concatenate([t, t_late])
    sg = np.concatenate([sig, np.full(4, 15 / DAY)])
    rng = np.random.default_rng(4)
    r = rng.normal(0, sg)
    r[-4:] += 180 / DAY
    _, fap = unmodelled_signal(tt, r, sg, PERIOD)
    assert judge_extra_planet(fap) is ExtraPlanet.LIKELY
    # the clustering test is what catches it
    z = r / np.sqrt(sg**2 + robust_jitter(r, sg) ** 2)
    assert clustered_fap(tt, z, PERIOD) < EXTRA_FAP_LIKELY


# --- reports, text and UI ------------------------------------------------------


def test_old_reports_load_without_a_warning() -> None:
    d = json.loads((DATA / "kepler88_infer_check.json").read_text())
    res = CheckResult.from_dict(d)
    assert res.extra_planet is ExtraPlanet.NONE and res.extra_planet_fap is None
    assert res.to_dict() == d
    assert "Another planet" not in explain(res)


def test_new_reports_round_trip_the_warning() -> None:
    d = json.loads((DATA / "kepler396_infer_check.json").read_text())
    d |= {"extra_planet": "likely", "extra_planet_fap": 1e-9, "extra_jitter_minutes": 1.5}
    res = CheckResult.from_dict(d)
    assert res.extra_planet is ExtraPlanet.LIKELY
    assert res.to_dict() == d
    text = explain(res)
    assert text.startswith("poor fit") and "Another planet is likely" in text
    assert "may be wrong" in text


def test_strong_signals_mention_a_missed_two_planet_orbit() -> None:
    assert "missed" not in extra_planet_note(ExtraPlanet.LIKELY, 1e-7, snr=12.0)
    assert "S/N 150" in extra_planet_note(ExtraPlanet.LIKELY, 1e-7, snr=150.0)
    assert extra_planet_note(ExtraPlanet.NONE, 0.5, snr=150.0) == ""


def test_ttv_snr_of_a_straight_line_is_zero() -> None:
    from ttvcompanion.domain import TransitTimes
    from ttvcompanion.inference.check import ttv_snr

    e = np.arange(30)
    t = TransitTimes(
        epochs=e,
        times_bjd=(2455000 + PERIOD * e).astype(np.float64),
        sigma_days=np.full(30, 2 / DAY),
    )
    assert ttv_snr(t) == pytest.approx(0.0, abs=1e-6)
    wiggly = TransitTimes(
        epochs=e,
        times_bjd=np.asarray(t.times_bjd + 20 / DAY * np.sin(e / 3), dtype=np.float64),
        sigma_days=t.sigma_days,
    )
    assert ttv_snr(wiggly) > 30


def test_notes() -> None:
    assert extra_planet_note(ExtraPlanet.NONE, 0.5) == ""
    assert "1e-07" in extra_planet_note(ExtraPlanet.LIKELY, 1e-7)
    assert "< 1e-12" in extra_planet_note(ExtraPlanet.LIKELY, 0.0)
    assert "possible" in extra_planet_note(ExtraPlanet.POSSIBLE, 1e-4)


def test_poor_fit_with_white_residuals_points_to_the_error_bars() -> None:
    d = json.loads((DATA / "kepler396_infer_check.json").read_text())
    d |= {"extra_planet": "none", "extra_planet_fap": 0.4}
    text = explain(CheckResult.from_dict(d))
    assert "error bars are probably too small" in text and "likely" not in text


def test_ui_payload_carries_the_warning() -> None:
    from ttvcompanion.ui.analysis import check_payload

    d = json.loads((DATA / "kepler396_infer_check.json").read_text())
    out = check_payload(CheckResult.from_dict(d), 43.0)
    assert out["extra_planet"] == {"level": "none", "fap": None, "note": "", "reason": ""}
    d |= {"extra_planet": "possible", "extra_planet_fap": 1e-4}
    out = check_payload(CheckResult.from_dict(d), 43.0)
    assert out["extra_planet"]["level"] == "possible"
    assert out["extra_planet"]["note"].startswith("Another planet is possible")


# --- real systems (exact fits, no network) -------------------------------------


def _starts(theta: dict[str, float], names: tuple[str, ...], n: int, seed: int) -> np.ndarray:
    """`n` draws scattered tightly around a saved fit, standing in for network draws."""
    rng = np.random.default_rng(seed)
    x = np.array([theta[k] for k in names])
    scale = np.where(np.isin(names, ("period_ratio", "period_b_offset")), 1e-4, 1e-2)
    return x + rng.normal(0, 1, (n, len(names))) * scale


def _mstar(name: str) -> float:
    from astropy.table import Table

    return float(Table.read(DATA / name, format="ascii.ecsv").meta["stellar_mass_msun"])


@pytest.mark.slow
def test_kepler88_does_not_warn() -> None:
    pytest.importorskip("ttvfast")
    from ttvcompanion.config import load_config
    from ttvcompanion.data.store import load_transit_times
    from ttvcompanion.inference.check import physics_check

    cfg = load_config(ROOT / "configs" / "kepler88.yaml")
    rep = json.loads((DATA / "kepler88_infer_check.json").read_text())
    theta = next(f["theta"] for f in rep["families"] if f["name"] == "2:1")
    names = tuple(theta)
    tt = load_transit_times(DATA / "kepler88b.ecsv")
    res = physics_check(
        tt, names, _mstar("kepler88b.ecsv"), cfg, _starts(theta, names, 16, 0), workers=4
    )
    assert res.best == "2:1"
    assert res.extra_planet is ExtraPlanet.NONE


@pytest.mark.slow
def test_kepler396_with_tess_warns() -> None:
    pytest.importorskip("ttvfast")
    from ttvcompanion.config import load_config
    from ttvcompanion.data.store import load_transit_times
    from ttvcompanion.inference.check import joint_physics_check

    cfg = load_config(ROOT / "configs" / "benchmarks.yaml")
    theta = json.loads((DATA / "kepler396_joint.json").read_text())["theta"]
    names = tuple(theta)
    b = load_transit_times(DATA / "kepler396b_kepler_tess.ecsv")
    c = load_transit_times(DATA / "kepler396c_kepler_tess.ecsv")
    m_star = _mstar("kepler396b_kepler_tess.ecsv")
    res = joint_physics_check(b, c, names, m_star, cfg, _starts(theta, names, 8, 0), workers=4)
    assert not res.fits
    assert res.extra_planet is ExtraPlanet.LIKELY
