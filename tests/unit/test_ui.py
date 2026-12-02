"""Headless UI tests: run each Streamlit page as a script (no browser, no network)."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")

from streamlit.testing.v1 import AppTest

pytestmark = pytest.mark.ui
EXAMPLE = Path("examples/data/kepler88b.ecsv")


def _target() -> None:
    from umbra.ui import pages

    pages.target()


def _transits() -> None:
    from umbra.ui import pages

    pages.transits()


def _playground() -> None:
    from umbra.ui import pages

    pages.playground()


def _models() -> None:
    from umbra.ui import pages

    pages.models_page()


def _hidden() -> None:
    from umbra.ui import pages

    pages.hidden_planet()


def _metric(at: AppTest, label: str) -> str:
    return next(m.value for m in at.metric if m.label == label)


def test_target_page_renders_without_lookup() -> None:
    at = AppTest.from_function(_target).run(timeout=30)
    assert not at.exception
    assert at.text_input[0].value == "KOI-142 b"


def test_transits_page_asks_for_target_first() -> None:
    at = AppTest.from_function(_transits).run(timeout=30)
    assert not at.exception
    assert "Target" in at.info[0].value


@pytest.mark.skipif(not EXAMPLE.exists(), reason="example data not present")
def test_transits_page_shows_loaded_data() -> None:
    from tests.unit.test_data import ARCHIVE_CSV
    from umbra.data.archive import parse_planet_csv
    from umbra.data.store import load_transit_times

    at = AppTest.from_function(_transits)
    at.session_state["info"] = parse_planet_csv(ARCHIVE_CSV, "KOI-142 b")
    at.session_state["measured"] = load_transit_times(EXAMPLE)
    at.session_state["report"] = None
    at.run(timeout=60)
    assert not at.exception
    assert _metric(at, "Transits") == "122"
    assert float(_metric(at, "TTV peak-to-peak").split()[0]) > 20  # ~24 h for Kepler-88 b


def test_playground_reacts_to_sliders() -> None:
    at = AppTest.from_function(_playground).run(timeout=60)
    assert not at.exception
    near_resonance = _metric(at, "TTV peak-to-peak")
    at.slider(key="pg_ratio").set_value(3.4).run(timeout=60)  # far from 2:1
    assert not at.exception
    far = _metric(at, "TTV peak-to-peak")
    assert float(far.split()[0]) < float(near_resonance.split()[0])


def test_playground_reports_unstable_systems() -> None:
    at = AppTest.from_function(_playground).run(timeout=60)
    at.slider(key="pg_ratio").set_value(1.1).run(timeout=60)
    at.slider(key="pg_mc").set_value(3.5).run(timeout=60)
    assert not at.exception
    assert any("Unstable" in e.value for e in at.error)


def test_models_and_hidden_pages_render() -> None:
    for fn in (_models, _hidden):
        at = AppTest.from_function(fn).run(timeout=60)
        assert not at.exception


def test_models_page_shows_sequential_rounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    model = tmp_path / "models" / "k88" / "tsnpe" / "posterior.pt"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"")
    (model.parent / "round1.pt").write_bytes(b"")  # checkpoints must not be listed
    rnd = {
        "round": 1,
        "simulated": 120000,
        "accepted": 20000,
        "acceptance": 0.167,
        "threshold": -5.0,
        "training_systems": 80000,
        "epochs": 12,
        "seconds": 376.0,
        "quantiles_16_50_84": {"period_ratio": [1.74, 2.47, 3.04]},
    }
    record = {
        "method": "TSNPE",
        "rounds": [rnd],
        "training": {},
        "data": {},
        "git": {},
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
    at = AppTest.from_function(_models).run(timeout=60)
    assert not at.exception
    assert [str(o) for o in at.selectbox[0].options] == ["models/k88/tsnpe/posterior.pt"]
    assert "local (final truncation region)" in at.success[0].value
    assert len(at.dataframe) >= 1


def _check(path: str) -> None:
    import json
    from pathlib import Path

    from umbra.inference.check import CheckResult
    from umbra.ui import pages

    pages._show_check(CheckResult.from_dict(json.loads(Path(path).read_text())), 10.95)


@pytest.mark.parametrize(
    ("report", "verdict", "box"),
    [
        ("examples/data/kepler88_infer_check.json", "2:1 confirmed", "success"),
        ("examples/data/kepler396_infer_check.json", "poor fit", "error"),
    ],
)
def test_physics_check_section_shows_verdict(report: str, verdict: str, box: str) -> None:
    at = AppTest.from_function(_check, kwargs={"path": report}).run(timeout=30)
    assert not at.exception
    assert verdict in getattr(at, box)[0].value
    assert len(at.dataframe[0].value) == 4  # one row per period-ratio family
    assert _metric(at, "χ²")
