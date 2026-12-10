"""Physics check: verdict rules (fast) and an end-to-end run on simulated data (slow)."""

from pathlib import Path

import numpy as np
import pytest

from ttvcompanion.inference.check import FamilyStatus, Verdict, judge

ROOT = Path(__file__).resolve().parents[2]
INF = float("inf")


def test_confirmed_when_one_family_fits_and_others_are_far() -> None:
    verdict, best, status, p, dof = judge(
        {"2:1": 100.0, "5:2": 5e4, "3:1": 1463.0, "other": INF}, n_transits=122, n_free=8
    )
    assert verdict is Verdict.CONFIRMED and best == "2:1" and dof == 114
    assert status == {
        "2:1": FamilyStatus.BEST,
        "5:2": FamilyStatus.EXCLUDED,
        "3:1": FamilyStatus.EXCLUDED,
        "other": FamilyStatus.EMPTY,
    }
    assert 0.5 < p < 1.0


def test_ambiguous_when_two_families_fit_about_equally() -> None:
    verdict, best, status, _, _ = judge({"2:1": 110.0, "3:1": 120.0}, n_transits=122, n_free=8)
    assert verdict is Verdict.AMBIGUOUS and best == "2:1"
    assert status["3:1"] is FamilyStatus.ALLOWED


def test_poor_fit_when_even_the_best_family_misses_the_data() -> None:
    verdict, best, _, p, _ = judge({"2:1": 600.0, "3:1": 1500.0}, n_transits=122, n_free=8)
    assert verdict is Verdict.POOR_FIT and best == "2:1" and p < 1e-3


def test_no_finite_family_is_an_error() -> None:
    with pytest.raises(ValueError):
        judge({"2:1": INF}, n_transits=10, n_free=2)


@pytest.mark.slow
def test_check_confirms_the_true_family_on_simulated_data() -> None:
    """Draws from the true (2:1) family and a wrong (3:1) one: the check picks 2:1."""
    pytest.importorskip("ttvfast")
    from ttvcompanion.config import load_config
    from ttvcompanion.inference.check import check_families
    from ttvcompanion.inference.likelihood import TimingLikelihood
    from ttvcompanion.simulation.nbody import TTVFastSimulator
    from ttvcompanion.simulation.observe import ObservationModel
    from ttvcompanion.simulation.prior import CompanionPrior, to_system
    from ttvcompanion.timing.ephemeris import fit_linear_ephemeris

    cfg = load_config(ROOT / "configs" / "kepler88.yaml")
    prior = CompanionPrior(cfg.prior)
    observer = ObservationModel(cfg.observation)
    sim = TTVFastSimulator()
    theta = np.array([np.log10(214), 2.04, 0.06, 1.0, 2.0, np.log10(9), 0.05, 0.5])
    context = np.array([10.95, 0.99])
    transits = observer.observe(
        sim.transit_times(to_system(theta, context, phase_b=1.0), observer.span_days),
        np.random.default_rng(5),
    )
    truth = np.append(theta, context[0] / fit_linear_ephemeris(transits).period_days - 1.0)
    like = TimingLikelihood(transits, prior.names, context[1], observer.t_start, sim)
    rng = np.random.default_rng(0)
    near = truth + rng.normal(0, 1, (6, 9)) * [0.03, 0.002, 0.01, 0.05, 0.05, 0.05, 0.01, 0.05, 0]
    wrong = near.copy()
    wrong[:, 1] = 3.05
    res = check_families(like, np.vstack([near, wrong]), prior.theta_bounds, starts=2, workers=1)
    assert res.best == "2:1"
    assert res.verdict is Verdict.CONFIRMED
    fams = {f.name: f for f in res.families}
    assert fams["3:1"].status is FamilyStatus.EXCLUDED
    assert fams["5:2"].status is FamilyStatus.EMPTY
    assert res.to_dict()["verdict"] == "confirmed"


def test_report_round_trips_through_json() -> None:
    import json
    from pathlib import Path

    from ttvcompanion.inference.check import CheckResult, best_family, explain

    d = json.loads(Path("examples/data/kepler396_infer_check.json").read_text())
    res = CheckResult.from_dict(d)
    assert res.to_dict() == d
    assert best_family(res).name == "other"
    assert explain(res).startswith("poor fit")
