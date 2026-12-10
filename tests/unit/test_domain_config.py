import numpy as np
import pytest
from pydantic import ValidationError

from ttvcompanion.config import ExperimentConfig, PriorConfig
from ttvcompanion.domain import PlanetParams, TransitTimes


def test_default_config_loads(cfg: ExperimentConfig) -> None:
    assert cfg.prior.period_ratio[0] > 1.0
    assert len(cfg.observation.windows) >= 2


@pytest.mark.parametrize(
    ("field", "value"),
    [("period_ratio", (0.9, 2.0)), ("eccentricity", (0.0, 1.0)), ("log10_mass_earth", (3, 1))],
)
def test_prior_rejects_bad_bounds(cfg: ExperimentConfig, field: str, value: tuple) -> None:
    raw = cfg.prior.model_dump() | {field: value}
    with pytest.raises(ValidationError):
        PriorConfig.model_validate(raw)


def test_config_rejects_unknown_keys(cfg: ExperimentConfig) -> None:
    raw = cfg.model_dump() | {"tpyo": 1}
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(raw)


def test_transit_times_validation() -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        TransitTimes(np.array([0, 0]), np.zeros(2), np.ones(2))
    with pytest.raises(ValueError, match="positive"):
        TransitTimes(np.array([0, 1]), np.zeros(2), np.zeros(2))


def test_planet_params_validation() -> None:
    with pytest.raises(ValueError):
        PlanetParams(mass_earth=1.0, period_days=10.0, eccentricity=1.2)
