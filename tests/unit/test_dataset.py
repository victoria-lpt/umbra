from pathlib import Path

import numpy as np
import pytest

from ttvcompanion.config import ExperimentConfig
from ttvcompanion.domain import FloatArray, PlanetarySystem
from ttvcompanion.simulation.dataset import SimulatedDataset, build_dataset
from ttvcompanion.simulation.features import feature_dim
from ttvcompanion.simulation.prior import THETA_NAMES


def _fake(n: int, seed: int, lengths: list[int] | None = None) -> SimulatedDataset:
    rng = np.random.default_rng(seed)
    lengths = lengths or list(rng.integers(3, 20, size=n))
    rows = rng.normal(size=(sum(lengths), 3)).astype(np.float32)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    return SimulatedDataset(
        theta=rng.normal(size=(n, 6)).astype(np.float32),
        context=rng.normal(size=(n, 2)).astype(np.float32),
        rows=rows,
        offsets=offsets,
        n_rejected=1,
    )


class TestRaggedDataset:
    def test_rows_of_and_max(self) -> None:
        data = _fake(3, 0, lengths=[4, 7, 5])
        assert [len(data.rows_of(i)) for i in range(3)] == [4, 7, 5]
        assert data.max_transits == 7

    def test_concat_preserves_systems(self) -> None:
        a, b = _fake(3, 0), _fake(4, 1)
        c = SimulatedDataset.concat([a, b])
        assert len(c) == 7 and c.n_rejected == 2
        np.testing.assert_array_equal(c.rows_of(4), b.rows_of(1))
        np.testing.assert_array_equal(c.theta[3:], b.theta)

    def test_dense_matches_rows(self) -> None:
        data = _fake(5, 2)
        x = data.dense([1, 3], width=32)
        assert x.shape == (2, feature_dim(32)) and x.dtype == np.float32
        n1 = len(data.rows_of(1))
        np.testing.assert_array_equal(x[0, : n1 * 4].reshape(n1, 4)[:, :3], data.rows_of(1))

    def test_save_load_round_trip(self, tmp_path: Path) -> None:
        data = _fake(6, 3)
        data.save(tmp_path / "d.npz")
        back = SimulatedDataset.load(tmp_path / "d.npz")
        np.testing.assert_array_equal(back.rows, data.rows)
        np.testing.assert_array_equal(back.offsets, data.offsets)
        assert back.n_rejected == data.n_rejected

    def test_inconsistent_offsets_rejected(self) -> None:
        data = _fake(3, 0, lengths=[4, 4, 4])
        with pytest.raises(ValueError):
            SimulatedDataset(data.theta, data.context, data.rows, data.offsets[:-1])

    def test_memory_scales_with_real_transits(self) -> None:
        # 1000 systems x 100 transits: ragged float32 vs dense float64 at width 1024.
        data = _fake(1000, 4, lengths=[100] * 1000)
        dense_f64_bytes = 1000 * feature_dim(1024) * 8
        assert data.nbytes < dense_f64_bytes / 20


class _ConstantSimulator:
    """Cheap stand-in for REBOUND: a linear ephemeris with no TTVs."""

    def transit_times(
        self, system: PlanetarySystem, span_days: float, planet: int = 0
    ) -> FloatArray:
        return np.arange(0.0, span_days, system.transiting.period_days)


def test_parallel_build_is_deterministic(cfg: ExperimentConfig) -> None:
    small = cfg.model_copy(
        update={"simulation": cfg.simulation.model_copy(update={"chunk_size": 3})}
    )
    one = build_dataset(small, _ConstantSimulator(), n=10, seed=7, n_workers=1)
    two = build_dataset(small, _ConstantSimulator(), n=10, seed=7, n_workers=2)
    assert len(one) == 10 and one.theta.shape[1] == len(THETA_NAMES) + 1  # + derived offset
    np.testing.assert_allclose(one.theta[:, -1], 0.0, atol=1e-6)  # no TTVs -> mean = osc
    np.testing.assert_array_equal(one.theta, two.theta)
    np.testing.assert_array_equal(one.rows, two.rows)
    other_seed = build_dataset(small, _ConstantSimulator(), n=10, seed=8, n_workers=1)
    assert not np.array_equal(one.theta, other_seed.theta)


@pytest.mark.slow
def test_build_small_rebound_dataset(cfg: ExperimentConfig) -> None:
    from ttvcompanion.simulation.nbody import ReboundSimulator

    data = build_dataset(cfg, ReboundSimulator(), n=4, seed=1, n_workers=2)
    assert len(data) == 4
    assert np.isfinite(data.rows).all()
    assert data.rows.dtype == np.float32


def test_subset_keeps_selected_systems() -> None:
    data = _fake(6, 5)
    sub = data.subset([4, 1])
    assert len(sub) == 2
    np.testing.assert_array_equal(sub.rows_of(0), data.rows_of(4))
    np.testing.assert_array_equal(sub.theta[1], data.theta[1])


class _StubPosterior:
    """Duck-typed posterior: log density = first parameter (log10 mass)."""

    def log_prob(self, theta: np.ndarray, x: np.ndarray) -> np.ndarray:
        return theta[:, 0]


def test_truncated_dataset_keeps_only_region(cfg: ExperimentConfig) -> None:
    from ttvcompanion.inference.sequential import truncated_dataset

    small = cfg.model_copy(
        update={"simulation": cfg.simulation.model_copy(update={"chunk_size": 50})}
    )
    data, simulated = truncated_dataset(
        small,
        _ConstantSimulator(),
        _StubPosterior(),
        np.zeros(1, dtype=np.float32),
        threshold=2.0,
        n_target=40,
        seed=3,
        batch=200,
        n_workers=1,
    )
    assert len(data) == 40
    assert np.all(data.theta[:, 0] >= 2.0)  # only the "high posterior" region kept
    assert simulated >= 200


def test_fresh_simulations_match_build_dataset() -> None:
    """Background (spawned) simulation gives exactly the stored-dataset result."""
    from ttvcompanion.config import load_config
    from ttvcompanion.simulation.dataset import FreshSimulations
    from ttvcompanion.simulation.nbody import ReboundSimulator

    root = Path(__file__).resolve().parents[2]
    k88 = load_config(root / "configs" / "kepler88.yaml")
    k88 = k88.model_copy(update={"simulation": k88.simulation.model_copy(update={"chunk_size": 2})})
    fresh = FreshSimulations(k88, ReboundSimulator(), n_workers=2)
    try:
        online = fresh.prefetch(4, seed=7)()
    finally:
        fresh.close()
    stored = build_dataset(k88, ReboundSimulator(), 4, seed=7, n_workers=1)
    np.testing.assert_array_equal(online.theta, stored.theta)
    np.testing.assert_array_equal(online.rows, stored.rows)
