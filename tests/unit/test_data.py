"""Data-layer tests on small fixtures in the real server formats (no network)."""

from pathlib import Path

import numpy as np
import pytest

from umbra.config import ExperimentConfig
from umbra.data.archive import parse_planet_csv
from umbra.data.catalogs import HOLCZER_OFFSET, holczer_from_table, parse_asu_tsv
from umbra.data.http import get_first_working
from umbra.data.store import load_transit_times, merge, save_transit_times
from umbra.domain import Mission, TransitTimes
from umbra.inference.apply import encode_observation
from umbra.timing.measure import measure_transit_time, search_transit_time, trapezoid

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
    import umbra.data.http as http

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
