"""Public demo mode of the web UI (UMBRA_DEMO=1): per-visitor state and hard limits."""

import importlib
import time
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx2")

from fastapi.testclient import TestClient

from umbra.ui import demo

pytestmark = pytest.mark.ui
DEMO = Path("deploy/hf-space/demo")
EXAMPLE = "examples/data/kepler88b.ecsv"
A = {"X-Umbra-Session": "visitor-a-123"}
B = {"X-Umbra-Session": "visitor-b-456"}


@pytest.fixture
def srv(monkeypatch: pytest.MonkeyPatch) -> Iterator[ModuleType]:
    """The UI server module reloaded in demo mode, restored afterwards."""
    from umbra.inference import check
    from umbra.ui import server

    original = check.physics_check
    monkeypatch.setenv("UMBRA_DEMO", "1")
    monkeypatch.setenv("UMBRA_DEMO_EXAMPLES", str(DEMO / "examples"))
    monkeypatch.setenv("UMBRA_DEMO_MAX_TRANSITS", "50")
    s = importlib.reload(server)
    s.CACHE = DEMO  # archive answers for the examples: no network
    yield s
    check.physics_check = original
    monkeypatch.delenv("UMBRA_DEMO")
    importlib.reload(server)


def _with_target(srv: ModuleType, headers: dict[str, str]) -> None:
    from tests.unit.test_data import ARCHIVE_CSV
    from umbra.data.archive import parse_planet_csv

    token = demo._session.set(headers["X-Umbra-Session"])
    try:
        srv.S.update(info=parse_planet_csv(ARCHIVE_CSV, "KOI-142 b"), koi="", system=[])
    finally:
        demo._session.reset(token)


def test_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("UMBRA_DEMO", raising=False)
    assert not demo.enabled()
    monkeypatch.setenv("UMBRA_DEMO", "1")
    assert demo.enabled()


def test_limits_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UMBRA_DEMO_CHECK_SECONDS", "30")
    monkeypatch.setenv("UMBRA_DEMO_WORKERS", "0")
    lim = demo.Limits.from_env()
    assert lim.check_seconds == 30
    assert lim.workers == 1  # never below one
    assert lim.max_samples == demo.Limits().max_samples


def test_session_state_is_per_visitor_and_bounded() -> None:
    st = demo.SessionState(max_sessions=2)
    for sid in ("a", "b", "c"):
        token = demo._session.set(sid)
        st["who"] = sid
        assert dict(st) == {"who": sid}
        demo._session.reset(token)
    assert st.sessions == 2  # "a" was the least recently used
    token = demo._session.set("a")
    assert "who" not in st
    demo._session.reset(token)


def test_run_limited_returns_and_times_out() -> None:
    assert demo.run_limited(60, max, 2, 7) == 7
    t0 = time.monotonic()
    with pytest.raises(demo.DemoLimitError, match="demo allows"):
        demo.run_limited(1, time.sleep, 60)
    assert time.monotonic() - t0 < 30
    with pytest.raises(RuntimeError, match="ZeroDivisionError"):
        demo.run_limited(60, divmod, 1, 0)


def test_page_loads_the_demo_script(srv: ModuleType) -> None:
    c = TestClient(srv.app)
    html = c.get("/").text
    assert html.index("/static/demo.js") < html.index("/static/app.js")
    assert c.get("/static/demo.js").status_code == 200
    assert c.get("/api/demo").json()["limits"]["max_transits"] == 50


def test_each_visitor_has_their_own_analysis(srv: ModuleType) -> None:
    c = TestClient(srv.app)
    _with_target(srv, A)
    assert c.post("/api/transits", json={"path": EXAMPLE}, headers=A).status_code == 200
    assert "transits" in c.get("/api/state", headers=A).json()
    assert c.get("/api/state", headers=B).json() == {"busy": False, "run": {}}
    # downloads are links: the session comes in the query string
    assert c.get("/api/download/transits.ecsv?sid=visitor-a-123").status_code == 200
    assert c.get("/api/download/transits.ecsv?sid=visitor-b-456").status_code == 404


def test_guards(srv: ModuleType) -> None:
    c = TestClient(srv.app)
    _with_target(srv, A)
    assert c.post("/api/transits", json={"path": "/etc/passwd"}, headers=A).status_code == 403
    assert c.post("/api/measure", json={}, headers=A).status_code == 403
    r = c.post("/api/infer", json={"model": "/tmp/x.pt", "m_star": 1}, headers=A)
    assert r.status_code == 403
    assert c.get("/api/models/history", params={"path": "/tmp/x.pt"}).status_code == 403
    assert c.get("/api/simulate", params={"years": 500}).status_code == 400
    assert c.post("/api/forecast", json={"draws": 10_000}, headers=A).status_code == 400
    big = "epoch time sigma\n" + "\n".join(f"{i} {i} 1" for i in range(60))
    r = c.post("/api/transits", json={"text": big, "name": "x.ecsv"}, headers=A)
    assert r.status_code == 413
    assert "50 transits" in r.json()["detail"]
    r = c.post("/api/transits", json={"text": "x" * 300_000}, headers=A)
    assert r.status_code == 413


def test_one_search_at_a_time(srv: ModuleType) -> None:
    c = TestClient(srv.app)
    srv._jobs["other"] = {"id": "other", "status": "running", "log": [], "error": None}
    try:
        r = c.post("/api/forecast", json={"draws": 10}, headers=A)
        assert r.status_code == 429
        assert "busy" in r.json()["detail"]
        assert c.get("/api/state", headers=A).json()["busy"] is False  # not this visitor's job
    finally:
        del srv._jobs["other"]


@pytest.mark.skipif(not (DEMO / "examples").exists(), reason="precomputed examples absent")
def test_precomputed_examples_open_instantly(srv: ModuleType) -> None:
    c = TestClient(srv.app)
    ex = {r["id"]: r for r in c.get("/api/history").json()}
    assert {"kepler88", "kepler396"} <= set(ex)
    assert ex["kepler88"]["verdict"] == "confirmed"
    t0 = time.monotonic()
    st = c.post("/api/history/restore", json={"id": "kepler88"}, headers=A).json()
    assert time.monotonic() - t0 < 20
    assert st["check"]["verdict"] == "confirmed"
    assert st["transits"]["n"] == 122
    assert "corner" in st
    assert c.get("/api/state", headers=B).json() == {"busy": False, "run": {}}
