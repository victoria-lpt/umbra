"""Data-layer tests on small fixtures in the real server formats (no network)."""

from pathlib import Path

import numpy as np
import pytest

from ttvcompanion.config import ExperimentConfig
from ttvcompanion.data.archive import parse_planet_csv
from ttvcompanion.data.catalogs import HOLCZER_OFFSET, holczer_from_table, parse_asu_tsv
from ttvcompanion.data.http import get_first_working
from ttvcompanion.data.store import load_transit_times, merge, save_transit_times
from ttvcompanion.domain import Mission, TransitTimes
from ttvcompanion.inference.apply import encode_observation
from ttvcompanion.timing.measure import measure_transit_time, search_transit_time, trapezoid

# Shape of a VizieR ASU-TSV answer for J/ApJS/225/9/table3 (KOI 142.01).
HOLCZER_TSV = """#
#   VizieR Astronomical Server vizier.cfa.harvard.edu
#RESOURCE=yCat_22250009
recno\tKOI\tN\ttn\tO-C\te_O-C
 \t \t \td\tmin\tmin
--------\t-------\t----\t-----------\t----------\t-------
1\t 142.01\t   0\t  54.675215\t  583.3000\t  2e+00
2\t 142.01\t   2\t  76.581371\t  504.2000\t  2e+00
3\t 142.01\t   1\t  65.628293\t  543.6000\t  2e+00
"""

ARCHIVE_CSV = (
    "pl_name,hostname,pl_orbper,pl_tranmid,pl_trandur,pl_trandep,pl_bmasse,st_mass,ra,dec,"
    "tic_id,sy_kepmag,sy_tmag\n"
    '"KOI-142 b","KOI-142",10.91647,2454966.009227,3.6496,0.1479,9.5,0.99,291.148,40.669,'
    '"TIC 122712595",13.113,12.5923\n'
)


def test_parse_holczer_and_convert_times() -> None:
    table = parse_asu_tsv(HOLCZER_TSV)
    assert len(table) == 3
    tt = holczer_from_table(table)
    np.testing.assert_array_equal(tt.epochs, [0, 1, 2])  # sorted by epoch
    expected = 54.675215 + HOLCZER_OFFSET + 583.3 / 1440
    assert tt.times_bjd[0] == pytest.approx(expected)
    assert tt.sigma_days[0] == pytest.approx(2.0 / 1440)
    assert tt.missions == (Mission.KEPLER,) * 3


def test_parse_archive_row() -> None:
    info = parse_planet_csv(ARCHIVE_CSV, "KOI-142 b")
    assert info.duration_days == pytest.approx(3.6496 / 24)
    assert info.depth == pytest.approx(0.001479)
    assert info.tic_id == "TIC 122712595"
    with pytest.raises(LookupError):
        parse_planet_csv(ARCHIVE_CSV.splitlines()[0] + "\n", "nope")


def test_mirror_fallback_skips_error_pages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import ttvcompanion.data.http as http

    def fake_get(url: str, cache_dir: Path, accept: str = "", timeout: float = 60) -> str:
        if "down" in url:
            raise ValueError("unexpected response (server error page?)")
        return "VizieR Astronomical Server ok"

    monkeypatch.setattr(http, "cached_get", fake_get)
    body = get_first_working(["https://down/x", "https://up/x"], tmp_path, "VizieR")
    assert body.endswith("ok")


def test_store_round_trip_and_merge(tmp_path: Path) -> None:
    kep = TransitTimes(
        np.array([0, 1]),
        np.array([10.0, 21.0]),
        np.array([0.002, 0.002]),
        (Mission.KEPLER, Mission.KEPLER),
    )
    tess = TransitTimes(np.array([400]), np.array([4400.0]), np.array([0.01]), (Mission.TESS,))
    both = merge(tess, kep)
    np.testing.assert_array_equal(both.epochs, [0, 1, 400])
    assert both.missions[-1] is Mission.TESS
    save_transit_times(both, tmp_path / "t.ecsv")
    back = load_transit_times(tmp_path / "t.ecsv")
    np.testing.assert_allclose(back.sigma_days, both.sigma_days)
    assert back.missions == both.missions


def test_search_finds_transit_hours_from_prediction(rng: np.random.Generator) -> None:
    # Kepler-like: 30-min cadence, a transit 9 h late, sloped baseline.
    t = np.arange(-1.2, 1.2, 0.0204)
    true_tc, depth, dur, noise = 9 / 24, 1.5e-3, 0.15, 2e-4
    flux = (1 + 3e-4 * t) * trapezoid(t, true_tc, depth, dur, dur / 8)
    flux += rng.normal(0, noise, len(t))
    err = np.full(len(t), noise)
    found = search_transit_time(t, flux, err, dur, -1.0, 1.0)
    assert abs(found.tc - true_tc) < dur / 4
    assert found.delta_chi2 > 25
    sel = np.abs(t - found.tc) < 2 * dur
    fit = measure_transit_time(t[sel], flux[sel], err[sel], found.tc, dur, found.depth)
    assert abs(fit.tc - true_tc) < 4 * fit.tc_err


def test_search_reports_nothing_in_pure_noise(rng: np.random.Generator) -> None:
    t = np.arange(-1.0, 1.0, 0.0014)
    flux = 1 + rng.normal(0, 6e-3, len(t))  # TESS-like noise, no transit
    found = search_transit_time(t, flux, np.full(len(t), 6e-3), 0.15, -0.8, 0.8)
    assert found.delta_chi2 < 25


def test_encode_observation_checks_trained_range(cfg: ExperimentConfig) -> None:
    n = np.arange(20)
    tt = TransitTimes(n, 2454970.0 + 100.0 * n, np.full(20, 0.003))  # P = 100 d
    with pytest.raises(ValueError, match="outside the trained range"):
        encode_observation(tt, cfg, 1.0)


def test_holczer_drops_flagged_o_minus_c() -> None:
    from astropy.table import Table

    table = Table(
        {
            "N": [0, 1, 2],
            "tn": [115.677038, 204.187716, 292.698394],
            "O-C": [-230.0, -18.68, -25.33],
            "e_O-C": [0.8, 0.8, 0.8],
            "f_O-C": ["*", "", ""],
            "Out": [37.0, 0.0, 5.0],  # not a per-transit flag: kept
        }
    )
    tt = holczer_from_table(table)
    np.testing.assert_array_equal(tt.epochs, [1, 2])


# Holczer table3 rows of KOI-2672.02 (Kepler-396 b) around epoch 19 in the
# ASU-TSV format (TPV columns left out); epoch 19 is flagged Out=56, Over=1. Two rows
# are made up to cover the other cases: epoch 22 has its TDV error starred,
# epoch 23 has no duration fit.
HOLCZER_TDV_TSV = """#
#   VizieR Astronomical Server vizier.cds.unistra.fr
KOI\tN\ttn\tO-C\te_O-C\tf_O-C\tTDV\te_TDV\tf_TDV\tOut\tOver
 \t \td\tmin\tmin\t \t \t \t \t \t
-------\t----\t-----------\t----------\t-------\t-\t---------\t---------\t-\t--\t-
2672.02\t  17\t 826.374938\t  -28.6000\t  2e+00\t \t 8.00e-03\t 1.40e-02\t \t 0\t0
2672.02\t  18\t 869.367860\t  -30.3000\t  2e+00\t \t-1.40e-02\t 1.60e-02\t \t 0\t0
2672.02\t  19\t 912.360782\t  -34.7100\t  7e-01\t \t 3.40e-01\t 4.30e-03\t \t56\t1
2672.02\t  20\t 955.353704\t  -27.1000\t  2e+00\t \t 3.00e-03\t 1.60e-02\t \t 0\t0
2672.02\t  22\t1041.339548\t  -20.0000\t  2e+00\t \t 5.00e-03\t 1.60e-02\t*\t 0\t0
2672.02\t  23\t1084.332470\t  -19.0000\t  2e+00\t \t         \t         \t \t 0\t0
"""


def test_holczer_durations_apply_flags() -> None:
    table = parse_asu_tsv(HOLCZER_TDV_TSV)
    timing_only = holczer_from_table(table)
    assert not timing_only.has_durations
    tt = holczer_from_table(table, durations=True)
    # Flags drop the TDV, never the timing row (that is a separate decision).
    np.testing.assert_array_equal(tt.epochs, [17, 18, 19, 20, 22, 23])
    np.testing.assert_array_equal(tt.times_bjd, timing_only.times_bjd)
    assert tt.tdv is not None and tt.sigma_tdv is not None
    np.testing.assert_allclose(tt.tdv[[0, 1, 3]], [0.008, -0.014, 0.003])
    np.testing.assert_allclose(tt.sigma_tdv[[0, 1, 3]], [0.014, 0.016, 0.016])
    # 19: Out/Over; 22: f_TDV = *; 23: no duration fitted.
    assert np.all(np.isnan(tt.tdv[[2, 4, 5]]))
    assert np.all(np.isnan(tt.sigma_tdv[[2, 4, 5]]))
    with pytest.raises(ValueError, match="no TDV"):
        holczer_from_table(parse_asu_tsv(HOLCZER_TSV), durations=True)


def _with_tdv() -> TransitTimes:
    return TransitTimes(
        np.array([0, 1, 2]),
        np.array([10.0, 21.0, 32.0]),
        np.array([0.002, 0.002, 0.002]),
        (Mission.KEPLER,) * 3,
        tdv=np.array([0.01, np.nan, -0.02]),
        sigma_tdv=np.array([0.005, np.nan, 0.006]),
    )


def test_store_round_trip_with_durations(tmp_path: Path) -> None:
    tt = _with_tdv()
    save_transit_times(tt, tmp_path / "t.ecsv", meta={"tdv_source": "holczer2016"})
    back = load_transit_times(tmp_path / "t.ecsv")
    assert back.tdv is not None and back.sigma_tdv is not None
    np.testing.assert_array_equal(back.tdv, tt.tdv)  # NaN where not measured
    np.testing.assert_array_equal(back.sigma_tdv, tt.sigma_tdv)
    # Without durations nothing changes: no columns, and the file loads as before.
    plain = TransitTimes(tt.epochs, tt.times_bjd, tt.sigma_days, tt.missions)
    save_transit_times(plain, tmp_path / "p.ecsv")
    assert "tdv" not in (tmp_path / "p.ecsv").read_text()
    assert not load_transit_times(tmp_path / "p.ecsv").has_durations


def test_merge_fills_missing_durations_with_nan() -> None:
    tess = TransitTimes(np.array([400]), np.array([4400.0]), np.array([0.01]), (Mission.TESS,))
    both = merge(tess, _with_tdv())
    assert both.tdv is not None and both.sigma_tdv is not None
    np.testing.assert_array_equal(both.epochs, [0, 1, 2, 400])
    np.testing.assert_array_equal(both.tdv, [0.01, np.nan, -0.02, np.nan])
    np.testing.assert_array_equal(both.sigma_tdv, [0.005, np.nan, 0.006, np.nan])
    tess2 = TransitTimes(np.array([401]), np.array([4411.0]), np.array([0.01]), (Mission.TESS,))
    assert not merge(tess, tess2).has_durations


def test_durations_are_validated() -> None:
    n, t, s = np.array([0, 1]), np.array([10.0, 21.0]), np.array([0.002, 0.002])
    with pytest.raises(ValueError, match="together"):
        TransitTimes(n, t, s, tdv=np.zeros(2))
    with pytest.raises(ValueError, match="match"):
        TransitTimes(n, t, s, tdv=np.zeros(3), sigma_tdv=np.ones(3))
    with pytest.raises(ValueError, match="finite exactly"):
        TransitTimes(n, t, s, tdv=np.array([0.0, np.nan]), sigma_tdv=np.ones(2))
    with pytest.raises(ValueError, match="positive"):
        TransitTimes(n, t, s, tdv=np.zeros(2), sigma_tdv=np.array([0.01, 0.0]))


def test_residuals_carry_durations() -> None:
    from ttvcompanion.timing.ephemeris import timing_residuals

    tt = _with_tdv()
    resid = timing_residuals(tt)
    np.testing.assert_array_equal(resid.tdv, tt.tdv)
    np.testing.assert_array_equal(resid.sigma_tdv, tt.sigma_tdv)


EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "data"


@pytest.mark.parametrize(
    ("stem", "n_tdv"),
    [
        ("kepler88b", 119),
        ("kepler396b", 29),
        ("kepler396c", 12),
        ("kepler396b_kepler_tess", 29),
        ("kepler396c_kepler_tess", 12),
    ],
)
def test_example_files_have_holczer_durations(stem: str, n_tdv: int) -> None:
    tt = load_transit_times(EXAMPLES / f"{stem}.ecsv")
    assert tt.tdv is not None
    assert int(np.isfinite(tt.tdv).sum()) == n_tdv
    if stem.startswith("kepler396b"):
        assert 19 not in tt.epochs  # dropped in #16 (Holczer Out/Over)
    if tt.missions:
        tess = np.array([m is Mission.TESS for m in tt.missions])
        assert np.all(np.isnan(tt.tdv[tess]))
