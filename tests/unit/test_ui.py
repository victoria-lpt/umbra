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
    from ttvcompanion.ui import server

    server.S.clear()
    yield TestClient(server.app)
    server.S.clear()


def _with_target(client: TestClient) -> None:
    from tests.unit.test_data import ARCHIVE_CSV
    from ttvcompanion.data.archive import parse_planet_csv
    from ttvcompanion.ui import server

    server.S.update(info=parse_planet_csv(ARCHIVE_CSV, "KOI-142 b"), koi="", system=[])


def test_index_and_empty_state(client: TestClient) -> None:
    assert "TTV Companion Finder" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/vendor/plotly.min.js").status_code == 200
    assert client.get("/api/state").json() == {"busy": False, "run": {}}


def test_page_works_on_phones(client: TestClient) -> None:
    """The canvas lives in a stage that stacks under the header on narrow screens."""
    html = client.get("/").text
    css = client.get("/static/app.css").text
    js = client.get("/static/app.js").text
    assert 'id="stage"' in html and html.index('id="stage"') < html.index('id="result"')
    assert "@media (max-width: 760px)" in css
    assert 'matchMedia("(max-width: 760px)")' in js  # the canvas uses the same breakpoint
    assert "getBoundingClientRect" in js  # pointer positions relative to the stage


def test_jargon_is_explained(client: TestClient) -> None:
    js = client.get("/static/app.js").text
    for key in ("chi2", "osc", "ratio", "fams", "oc"):
        assert f"{key}:" in js.split("const TERMS = {", 1)[1].split("};", 1)[0]
    assert "zenodo.25021272" in client.get("/").text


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
    from ttvcompanion.inference.check import CheckResult
    from ttvcompanion.ui.analysis import check_payload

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
    from ttvcompanion.ui import server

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

    from ttvcompanion.data.store import load_transit_times
    from ttvcompanion.ui import server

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
    from ttvcompanion.ui import server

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
    from ttvcompanion.data.archive import parse_planet_csv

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
    from ttvcompanion.ui.analysis import posterior_summary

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


# --- joint fit (both planets transit) -----------------------------------------

K396_B = Path("examples/data/kepler396b.ecsv")
K396_C = Path("examples/data/kepler396c.ecsv")
K396_JOINT = Path("examples/data/kepler396_joint.json")
needs_k396 = pytest.mark.skipif(not K396_JOINT.exists(), reason="Kepler-396 data not present")


def _kepler396_target(name: str = "Kepler-396 b", koi: str = "") -> None:
    """The offline archive fixture, renamed and given Kepler-396's star mass."""
    from dataclasses import replace

    from tests.unit.test_data import ARCHIVE_CSV
    from ttvcompanion.data.archive import parse_planet_csv
    from ttvcompanion.ui import server

    info = parse_planet_csv(ARCHIVE_CSV, "KOI-142 b")
    info = replace(info, name=name, host="Kepler-396", period_days=42.99, stellar_mass_msun=0.85)
    server.S.clear()
    server.S.update(info=info, koi=koi, system=[])


def _open_joint(client: TestClient) -> dict:
    client.post("/api/transits", json={"path": str(K396_B)})
    st = client.post("/api/companion", json={"path": str(K396_C)}).json()
    assert st["companion_transits"]["n"] == 13
    r = client.post(
        "/api/report", json={"path": str(K396_JOINT), "config": "configs/benchmarks.yaml"}
    )
    assert r.status_code == 200, r.text
    return r.json()


def test_joint_fit_dict_round_trip() -> None:
    from ttvcompanion.inference.check import ExtraPlanet, JointFit

    d = json.loads(K396_JOINT.read_text()) if K396_JOINT.exists() else None
    fit = JointFit(
        theta=np.array([0.3, 2.05, 0.1]),
        names=("log10_mass_c_earth", "period_ratio", "ecc_c"),
        chi2=60.0,
        chi2_b=40.0,
        chi2_c=20.0,
        n_b=30,
        n_c=13,
        dof=34,
        p_value=0.004,
        fits=True,
        jitter_minutes=1.5,
        extra_planet=ExtraPlanet.LIKELY,
        extra_planet_fap=1e-5,
    )
    back = JointFit.from_dict(fit.to_dict())
    assert back.to_dict() == fit.to_dict()
    assert back.extra_planet is ExtraPlanet.LIKELY
    if d is not None:  # a report made before the extra-planet test still opens
        old = JointFit.from_dict(d)
        assert old.extra_planet is ExtraPlanet.NONE and old.extra_planet_fap is None


def test_joint_payload_carries_the_warning() -> None:
    from ttvcompanion.inference.check import ExtraPlanet, JointFit
    from ttvcompanion.ui.analysis import joint_payload, result_payload

    names = ("log10_mass_c_earth", "period_ratio", "ecc_c", "log10_mass_b_earth", "ecc_b")
    fit = JointFit(
        theta=np.array([0.3, 2.0588, 0.02, 0.4, 0.01]),
        names=names,
        chi2=400.0,
        chi2_b=150.0,
        chi2_c=250.0,
        n_b=35,
        n_c=17,
        dof=43,
        p_value=1e-60,
        fits=False,
        extra_planet=ExtraPlanet.LIKELY,
        extra_planet_fap=1e-9,
    )
    out = joint_payload(fit, 42.99)
    assert result_payload(fit, 42.99) == out
    assert out["kind"] == "joint" and out["verdict"] == "poor fit"
    assert out["families"] == []
    assert out["extra_planet"]["level"] == "likely"
    assert "Another planet is likely" in out["extra_planet"]["note"]
    assert out["companion"]["period_days"] == pytest.approx(2.0588 * 42.99)
    assert out["companion"]["mass_earth"] == pytest.approx(10**0.3)
    assert out["planet_b"]["mass_earth"] == pytest.approx(10**0.4)
    assert "c & 17 & 250.0" in out["latex"]


@needs_k396
def test_companion_needs_b_first_and_a_different_planet(client: TestClient) -> None:
    _kepler396_target()
    r = client.post("/api/companion", json={"path": str(K396_C)})
    assert r.status_code == 400 and "visible planet" in r.json()["detail"]
    client.post("/api/transits", json={"path": str(K396_B)})
    r = client.post("/api/companion", json={"path": str(K396_B)})
    assert r.status_code == 400 and "same planet" in r.json()["detail"]
    # a joint report needs the companion's times
    r = client.post(
        "/api/report", json={"path": str(K396_JOINT), "config": "configs/benchmarks.yaml"}
    )
    assert r.status_code == 400 and "companion" in r.json()["detail"]
    client.post("/api/companion", json={"path": str(K396_C)})
    st = client.post("/api/companion", json={"clear": True}).json()
    assert "companion_transits" not in st


@needs_k396
def test_joint_report_payload(client: TestClient, tmp_path: Path, monkeypatch) -> None:
    from ttvcompanion.ui import server

    monkeypatch.setattr(server, "HISTORY", tmp_path / "history")
    _kepler396_target()
    st = _open_joint(client)
    ck, fit = st["check"], st["fit"]
    assert ck["kind"] == "joint" and ck["verdict"] == "poor fit" and not ck["fits"]
    assert ck["n_c"] == 13 and ck["chi2_b"] + ck["chi2_c"] == pytest.approx(ck["chi2"], abs=0.1)
    assert ck["extra_planet"]["level"] in {"none", "possible", "likely"}
    assert 2.0 < ck["companion"]["ratio"] < 2.1
    assert not fit["mismatch"]  # the re-simulated joint fit reproduces the report's chi2
    cf = fit["companion"]
    assert len(cf["oc_min"]) == len(cf["model_oc_min"]) == len(cf["resid_sigma"]) == 13
    assert len(cf["curve_year"]) >= 13  # every simulated transit over the span
    assert len(fit["oc_min"]) == st["transits"]["n"]
    assert "c & 13" in ck["latex"]


@needs_k396
def test_joint_fit_is_saved_and_restored(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ttvcompanion.ui import server

    monkeypatch.setattr(server, "HISTORY", tmp_path / "history")
    _kepler396_target()
    _open_joint(client)
    (saved,) = (tmp_path / "history").iterdir()
    assert (saved / "joint.json").exists() and (saved / "companion.ecsv").exists()
    assert not (saved / "check.json").exists()
    hist = client.get("/api/history").json()
    assert hist[0]["kind"] == "joint" and hist[0]["verdict"] == "poor fit"
    assert 85 < hist[0]["period_days"] < 92  # c's osculating period
    monkeypatch.setattr(server, "_set_target", _kepler396_target)
    server.S.clear()
    st = client.post("/api/history/restore", json={"id": hist[0]["id"]}).json()
    assert st["check"]["kind"] == "joint"
    assert st["companion_transits"]["n"] == 13
    assert not st["fit"]["mismatch"]
    assert json.loads(client.get("/api/download/check.json").text)["n_transits_c"] == 13


@needs_example
def test_old_history_without_kind_still_restores(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Folders saved before joint fits (no `kind`, check.json only) open as before."""
    from ttvcompanion.ui import server

    monkeypatch.setattr(server, "HISTORY", tmp_path / "history")
    _with_target(client)
    client.post("/api/transits", json={"path": str(EXAMPLE)})
    client.post("/api/report", json={"path": str(K88_REPORT), "config": "configs/kepler88.yaml"})
    (saved,) = (tmp_path / "history").iterdir()
    meta = json.loads((saved / "meta.json").read_text())
    for k in ("kind", "companion_source", "jitter"):
        meta.pop(k)
    (saved / "meta.json").write_text(json.dumps(meta))
    from tests.unit.test_data import ARCHIVE_CSV
    from ttvcompanion.data.archive import parse_planet_csv

    def fake_target(name: str, koi: str) -> None:
        server.S.clear()
        server.S.update(info=parse_planet_csv(ARCHIVE_CSV, name), koi=koi, system=[])

    monkeypatch.setattr(server, "_set_target", fake_target)
    st = client.post("/api/history/restore", json={"id": saved.name}).json()
    assert st["check"]["verdict"] == "confirmed" and "kind" not in st["check"]
    assert "companion_transits" not in st


# --- possible extra planet: candidate orbits for the orbit view ----------------


def test_candidate_orbits_are_cleaned() -> None:
    from ttvcompanion.ui.analysis import candidate_orbits

    assert candidate_orbits(None) is None
    assert candidate_orbits({}) is None
    assert candidate_orbits({"orbits": [{"period_days": "x"}, {"period_days": -3}, {}]}) is None
    got = candidate_orbits(
        {
            "planet": "d",
            "label": "Possible planet d",
            "link": "javascript:alert(1)",
            "orbits": [{"period_days": 196, "preferred": True}, {"period_days": "144"}],
        }
    )
    assert got is not None
    assert [o["period_days"] for o in got["orbits"]] == [144.0, 196.0]  # sorted, numeric
    assert got["orbits"][1]["preferred"] and not got["orbits"][0]["preferred"]
    assert got["link"] == ""  # only http(s) links reach the page


def test_kepler396_demo_carries_its_candidate_orbits() -> None:
    from ttvcompanion.ui.analysis import candidate_orbits

    meta = json.loads(Path("deploy/hf-space/demo/examples/kepler396/meta.json").read_text())
    got = candidate_orbits(meta["candidate_orbits"])
    assert got is not None
    assert [round(o["period_days"]) for o in got["orbits"]] == [144, 158, 196]
    assert [o["preferred"] for o in got["orbits"]] == [False, False, True]
    assert got["link"].endswith("/releases/tag/kepler396-predictions-2026-12")
    k88 = json.loads(Path("deploy/hf-space/demo/examples/kepler88/meta.json").read_text())
    assert "candidate_orbits" not in k88


@needs_example
def test_candidate_orbits_travel_with_a_saved_analysis(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Absent by default (older folders and reports); kept when a folder carries them."""
    from ttvcompanion.ui import server

    monkeypatch.setattr(server, "HISTORY", tmp_path / "history")
    _with_target(client)
    client.post("/api/transits", json={"path": str(EXAMPLE)})
    st = client.post(
        "/api/report", json={"path": str(K88_REPORT), "config": "configs/kepler88.yaml"}
    ).json()
    assert st["check"]["extra_planet"]["candidates"] is None
    (saved,) = (tmp_path / "history").iterdir()
    meta = json.loads((saved / "meta.json").read_text())
    assert "candidate_orbits" not in meta
    meta["candidate_orbits"] = {"planet": "d", "orbits": [{"period_days": 60.0}]}
    (saved / "meta.json").write_text(json.dumps(meta))
    from tests.unit.test_data import ARCHIVE_CSV
    from ttvcompanion.data.archive import parse_planet_csv

    def fake_target(name: str, koi: str) -> None:
        server.S.clear()
        server.S.update(info=parse_planet_csv(ARCHIVE_CSV, name), koi=koi, system=[])

    monkeypatch.setattr(server, "_set_target", fake_target)
    st = client.post("/api/history/restore", json={"id": saved.name}).json()
    assert st["check"]["extra_planet"]["candidates"]["orbits"][0]["period_days"] == 60.0
    # a new result replaces them: they belonged to the restored analysis
    st = client.post(
        "/api/report", json={"path": str(K88_REPORT), "config": "configs/kepler88.yaml"}
    ).json()
    assert st["check"]["extra_planet"]["candidates"] is None
