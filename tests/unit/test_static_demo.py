"""The static Hugging Face demo: the build bakes the precomputed examples into JSON."""

import importlib.util
import json
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx2")
pytest.importorskip("plotly")

pytestmark = pytest.mark.ui
BUILD = Path("deploy/hf-space/build.py")


def _build_module():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location("hf_space_build", BUILD)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_build_writes_a_self_contained_site(tmp_path: Path) -> None:
    from ttvcompanion.ui import server

    build = _build_module()
    out = tmp_path / "space"
    try:
        build.build(out, tmp_path / "no-models")  # no models: offline, cards empty
    finally:
        server.HISTORY, server.CACHE = Path("data/ui_history"), Path("data/raw")
        server.S.clear()

    html = (out / "index.html").read_text()
    assert html.index("static/static-demo.js") < html.index("static/app.js")
    assert '"/static/' not in html and '"/vendor/' not in html  # relative: works on any host
    for f in ("static/app.js", "static/app.css", "vendor/plotly.min.js", "README.md"):
        assert (out / f).is_file()
    assert "sdk: static" in (out / "README.md").read_text()

    history = json.loads((out / "api/history.json").read_text())
    assert {r["id"] for r in history} == {e["id"] for e in build.EXAMPLES}
    k88 = json.loads((out / "api/state/kepler88.json").read_text())
    assert k88["check"]["verdict"] == "confirmed"
    assert k88["transits"]["n"] == 122
    assert "corner" in k88 and k88["fit"] is not None
    assert (out / "download/kepler396/check.json").is_file()
    assert json.loads((out / "api/simulate.json").read_text())["oc_min"]

    # strangers aren't pointed at missing models or CLI-only scripts
    demo = (out / "static/static-demo.js").read_text()
    assert "window.TTVCOMPANION_DEMO" in demo and "Demo: precomputed examples only" in demo
    assert "pypi.org/project/ttv-companion-finder" in demo and "zenodo.25021272" in demo
    app = (out / "static/app.js").read_text()
    assert "DEMO() ? " in app.split("no trained models in models/")[0].rsplit("\n", 1)[1]


def test_build_refuses_to_write_into_the_repo() -> None:
    build = _build_module()
    with pytest.raises(SystemExit, match="outside the repository"):
        build.build(build.REPO / "space-out", build.REPO / "models")
