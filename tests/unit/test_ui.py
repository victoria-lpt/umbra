"""Web UI tests: payload helpers and the local API (no browser, no network)."""

import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx2")

from fastapi.testclient import TestClient

pytestmark = pytest.mark.ui
EXAMPLE = Path("examples/data/kepler88b.ecsv")
K88_REPORT = Path("examples/data/kepler88_infer_check.json")
K396_REPORT = Path("examples/data/kepler396_infer_check.json")
needs_example = pytest.mark.skipif(not EXAMPLE.exists(), reason="example data not present")


@pytest.fixture
def client() -> Iterator[TestClient]:
    from umbra.ui import server

    server.S.clear()
    yield TestClient(server.app)
    server.S.clear()


def _with_target(client: TestClient) -> None:
    from tests.unit.test_data import ARCHIVE_CSV
    from umbra.data.archive import parse_planet_csv
    from umbra.ui import server

    server.S.update(info=parse_planet_csv(ARCHIVE_CSV, "KOI-142 b"), koi="", system=[])


def test_index_and_empty_state(client: TestClient) -> None:
    assert "TTV Companion Finder" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/vendor/plotly.min.js").status_code == 200
    assert client.get("/api/state").json() == {"busy": False, "run": {}}


def test_transits_need_a_star_first(client: TestClient) -> None:
    r = client.post("/api/transits", json={"path": str(EXAMPLE)})
    assert r.status_code == 400
    assert "star" in r.json()["detail"]


@needs_example
def test_loaded_transits_show_the_ttv_pattern(client: TestClient) -> None:
    _with_target(client)
    st = client.post("/api/transits", json={"path": str(EXAMPLE)}).json()
    tr = st["transits"]
    assert tr["n"] == 122
    assert np.ptp(tr["oc_min"]) / 60 > 20  # ~24 h peak-to-peak for Kepler-88 b
    assert st["periodogram"]["of"] == "raw"
    assert 550 < st["periodogram"]["peak_period"] < 700  # the ~620-day super-period
    assert st["target"]["name"] == "KOI-142 b"


@needs_example
def test_uploaded_ecsv_text_is_accepted(client: TestClient) -> None:
    _with_target(client)
    st = client.post("/api/transits", json={"text": EXAMPLE.read_text(), "name": "k.ecsv"}).json()
    assert st["transits"]["n"] == 122


@needs_example
def test_opened_report_reproduces_its_fit(client: TestClient) -> None:
    _with_target(client)
    client.post("/api/transits", json={"path": str(EXAMPLE)})
    st = client.post(
        "/api/report", json={"path": str(K88_REPORT), "config": "configs/kepler88.yaml"}
    ).json()
    ck, fit = st["check"], st["fit"]
    assert ck["verdict"] == "confirmed"
    assert "2:1 confirmed" in ck["explain"]
    assert len(ck["families"]) == 4
    assert ck["latex"].count(r"\\") == 5  # header + one row per family
    assert not fit["mismatch"]  # the overlay reproduces the reported χ²
    assert abs(fit["chi2"] - ck["companion"]["chi2"]) < 1
    assert len(fit["oc_min"]) == 122
    assert len(fit["system"]["planets"]) == 2
    assert st["periodogram"]["of"] == "residuals"


@needs_example
def test_report_with_the_wrong_config_is_flagged(client: TestClient) -> None:
    _with_target(client)
    client.post("/api/transits", json={"path": str(EXAMPLE)})
    st = client.post(
        "/api/report", json={"path": str(K88_REPORT), "config": "configs/default.yaml"}
    ).json()
    assert st["fit"] is None or st["fit"]["mismatch"]


def test_poor_fit_report_payload() -> None:
    from umbra.inference.check import CheckResult
    from umbra.ui.analysis import check_payload

    res = CheckResult.from_dict(json.loads(K396_REPORT.read_text()))
    out = check_payload(res, 5.97)
    assert out["verdict"] == "poor fit"
    assert "poor fit" in out["explain"]


def test_simulate_reports_unstable_systems(client: TestClient) -> None:
    near = client.get("/api/simulate").json()
    far = client.get("/api/simulate", params={"ratio": 3.4}).json()
    assert near["resonance"] == "2:1"
    assert far["ptp_min"] < near["ptp_min"]
    bad = client.get("/api/simulate", params={"ratio": 1.1, "m_c": 3.5}).json()
    assert "Unstable" in bad["error"]


def test_models_list_skips_round_checkpoints(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = tmp_path / "models" / "k88" / "tsnpe" / "posterior.pt"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"")
    (model.parent / "round1.pt").write_bytes(b"")  # checkpoints must not be listed
    record = {
        "method": "TSNPE",
        "calibration": {
            "passed": True,
            "problems": [],
            "n_test": 300,
            "scope": "local (final truncation region)",
            "levels": [0.5],
            "coverage": {"period_ratio": [0.5]},
        },
    }
    model.with_suffix(".run.json").write_text(json.dumps(record))
    monkeypatch.chdir(tmp_path)
    models = client.get("/api/models").json()
    assert [m["path"] for m in models] == ["models/k88/tsnpe/posterior.pt"]
    assert models[0]["passed"]
    assert models[0]["scope"] == "local (final truncation region)"


def test_infer_refuses_uncalibrated_models(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from umbra.ui import server

    model = tmp_path / "models" / "m" / "posterior.pt"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"")
    monkeypatch.chdir(tmp_path)
    server.S["measured"] = object()
    r = client.post("/api/infer", json={"model": str(model), "m_star": 1.0})
    assert r.status_code == 400
    assert "calibration" in r.json()["detail"]


@needs_example
def test_models_say_whether_they_cover_the_star(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import yaml

    from umbra.data.store import load_transit_times
    from umbra.ui import server

    base = yaml.safe_load(Path("configs/kepler88.yaml").read_text())
    tt = load_transit_times(EXAMPLE)  # Kepler-88 b: P = 10.95 d
    for name, periods in (("fits", [10.0, 12.0]), ("other", [40.0, 50.0])):
        cfg = {**base, "prior": {**base["prior"], "transiting_period_days": periods}}
        (tmp_path / "configs").mkdir(exist_ok=True)
        (tmp_path / "configs" / f"{name}.yaml").write_text(yaml.safe_dump(cfg))
        m = tmp_path / "models" / name / "posterior.pt"
        m.parent.mkdir(parents=True)
        m.write_bytes(b"")
        calib = {"passed": True, "problems": [], "n_test": 300, "levels": [0.5], "coverage": {}}
        rec = {"config_file": f"configs/{name}.yaml", "calibration": calib}
        m.with_suffix(".run.json").write_text(json.dumps(rec))
    monkeypatch.chdir(tmp_path)
    server.S["measured"] = tt
    got = {m["name"]: m for m in client.get("/api/models").json()}
    assert got["fits"]["suits"] is True
    assert got["fits"].get("recommended")
    assert got["other"]["suits"] is False
    assert "periods 40" in got["other"]["suits_why"]
    assert not got["other"].get("recommended")


@needs_example
def test_finished_search_is_saved_and_restored(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from umbra.ui import server

    monkeypatch.setattr(server, "HISTORY", tmp_path / "history")
    _with_target(client)
    client.post("/api/transits", json={"path": str(EXAMPLE)})
    client.post("/api/report", json={"path": str(K88_REPORT), "config": "configs/kepler88.yaml"})
    hist = client.get("/api/history").json()
    assert len(hist) == 1
    assert hist[0]["verdict"] == "confirmed"
    assert hist[0]["planet"] == "KOI-142 b"
    # a second result keeps the first for comparison
    st = client.post(
        "/api/report", json={"path": str(K88_REPORT), "config": "configs/kepler88.yaml"}
    ).json()
    assert st["previous"]["verdict"] == "confirmed"
    assert len(st["previous"]["oc_min"]) == 122
    # restoring needs the archive for the target: stub it with the offline fixture
    from tests.unit.test_data import ARCHIVE_CSV
    from umbra.data.archive import parse_planet_csv

    def fake_target(name: str, koi: str) -> None:
        server.S.clear()
        server.S.update(info=parse_planet_csv(ARCHIVE_CSV, name), koi=koi, system=[])

    monkeypatch.setattr(server, "_set_target", fake_target)
    server.S.clear()
    st = client.post("/api/history/restore", json={"id": hist[0]["id"]}).json()
    assert st["check"]["verdict"] == "confirmed"
    assert st["transits"]["n"] == 122
    assert not st["fit"]["mismatch"]


def test_posterior_summary_quantiles() -> None:
    from umbra.ui.analysis import posterior_summary

    rng = np.random.default_rng(0)
    names = ["log10_mass_c_earth", "period_ratio", "ecc_c"]
    samples = np.column_stack(
        [rng.normal(2, 0.1, 4000), rng.normal(2, 0.01, 4000), rng.uniform(0, 0.2, 4000)]
    )
    out = posterior_summary(samples, names, 10.0)
    lo, med, hi = out["period_days"]
    assert lo < med < hi
    assert abs(med - 20) < 0.05
    assert abs(out["mass_earth"][1] - 100) < 3
