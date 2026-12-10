"""Training-loop plumbing on a cheap fake dataset (no N-body)."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sbi")

from ttvcompanion.config import ExperimentConfig
from ttvcompanion.inference.npe import TrainedPosterior, train_npe
from ttvcompanion.simulation.dataset import SimulatedDataset
from ttvcompanion.simulation.prior import CompanionPrior

pytestmark = pytest.mark.ml


def _fake_dataset(cfg: ExperimentConfig, n: int, seed: int = 0) -> SimulatedDataset:
    """theta from the prior; rows weakly depend on theta[0] so there is signal."""
    rng = np.random.default_rng(seed)
    prior = CompanionPrior(cfg.prior)
    thetas, rows, ctx, lengths = [], [], [], []
    for _ in range(n):
        theta, context = prior.sample(rng)
        k = int(rng.integers(5, 30))
        r = rng.normal(size=(k, 3))
        r[:, 1] += theta[0]
        thetas.append(np.append(theta, 0.0))  # + derived period_b_offset
        rows.append(r)
        ctx.append([np.log(context[0]), context[1]])
        lengths.append(k)
    return SimulatedDataset(
        theta=np.asarray(thetas, dtype=np.float32),
        context=np.asarray(ctx, dtype=np.float32),
        rows=np.concatenate(rows).astype(np.float32),
        offsets=np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64),
    )


def test_train_save_load_sample(cfg: ExperimentConfig, tmp_path: Path) -> None:
    small = cfg.model_copy(
        update={
            "observation": cfg.observation.model_copy(update={"max_transits": 32}),
            "training": cfg.training.model_copy(
                update={"max_epochs": 3, "batch_size": 64, "patience": 2}
            ),
        }
    )
    data = _fake_dataset(small, 300)
    post = train_npe(small, data)
    assert 1 <= len(post.history) <= 3
    assert all(np.isfinite(h["val_loss"]) for h in post.history)

    post.save(tmp_path / "p.pt")
    loaded = TrainedPosterior.load(tmp_path / "p.pt")
    samples = loaded.sample(data.rows_of(0), data.context[0], n=50, seed=0)
    assert samples.shape == (50, data.theta.shape[1])
    bounds = CompanionPrior(small.prior).theta_bounds
    assert np.all(samples >= bounds.low - 1e-5) and np.all(samples <= bounds.high + 1e-5)


def test_resume_matches_uninterrupted_training(cfg: ExperimentConfig, tmp_path: Path) -> None:
    small = cfg.model_copy(
        update={
            "observation": cfg.observation.model_copy(update={"max_transits": 32}),
            "training": cfg.training.model_copy(update={"batch_size": 64, "patience": 50}),
        }
    )
    data = _fake_dataset(small, 200)
    straight = train_npe(small, data, max_epochs=4)

    ckpt = tmp_path / "run.ckpt"
    train_npe(small, data, max_epochs=2, checkpoint=ckpt, checkpoint_every=1)  # "interrupted"
    assert ckpt.exists()
    resumed = train_npe(small, data, max_epochs=4, checkpoint=ckpt, checkpoint_every=1)

    assert len(resumed.history) == 4
    np.testing.assert_allclose(
        [h["val_loss"] for h in resumed.history],
        [h["val_loss"] for h in straight.history],
        rtol=1e-5,
    )


def test_checkpoint_rejects_different_data(cfg: ExperimentConfig, tmp_path: Path) -> None:
    small = cfg.model_copy(
        update={
            "observation": cfg.observation.model_copy(update={"max_transits": 32}),
            "training": cfg.training.model_copy(update={"batch_size": 64}),
        }
    )
    ckpt = tmp_path / "run.ckpt"
    train_npe(small, _fake_dataset(small, 200), max_epochs=1, checkpoint=ckpt, checkpoint_every=1)
    with pytest.raises(ValueError, match="different data"):
        train_npe(small, _fake_dataset(small, 150), max_epochs=2, checkpoint=ckpt)


@pytest.mark.parametrize("kind", ["conv", "transformer"])
def test_sequence_embeddings_train(cfg: ExperimentConfig, kind: str, tmp_path: Path) -> None:
    small = cfg.model_copy(
        update={
            "observation": cfg.observation.model_copy(update={"max_transits": 32}),
            "training": cfg.training.model_copy(
                update={"embedding": kind, "max_epochs": 2, "batch_size": 64, "patience": 5}
            ),
        }
    )
    data = _fake_dataset(small, 200)
    post = train_npe(small, data)
    assert len(post.history) == 2
    assert all(np.isfinite(h["val_loss"]) for h in post.history)
    post.save(tmp_path / "p.pt")
    samples = TrainedPosterior.load(tmp_path / "p.pt").sample(
        data.rows_of(0), data.context[0], n=20, seed=0
    )
    assert samples.shape == (20, data.theta.shape[1])


class _FakeFresh:
    """Deterministic stand-in for FreshSimulations: a new fake dataset per seed."""

    def __init__(self, cfg: ExperimentConfig) -> None:
        self.cfg = cfg
        self.seeds: list[int] = []

    def prefetch(self, n: int, seed: int):  # type: ignore[no-untyped-def]
        self.seeds.append(seed)
        return lambda: _fake_dataset(self.cfg, n, seed=seed)


def _online(cfg: ExperimentConfig) -> ExperimentConfig:
    return cfg.model_copy(
        update={
            "observation": cfg.observation.model_copy(update={"max_transits": 32}),
            "training": cfg.training.model_copy(
                update={"batch_size": 64, "patience": 50, "fresh_simulations_per_epoch": 150}
            ),
        }
    )


def test_online_training_uses_new_systems_each_epoch(cfg: ExperimentConfig) -> None:
    small = _online(cfg)
    fresh = _FakeFresh(small)
    post = train_npe(small, _fake_dataset(small, 100), max_epochs=3, fresh=fresh)
    assert len(post.history) == 3
    # Epochs 1..3 trained on distinct seeds, epoch 4 was never requested.
    assert len(set(fresh.seeds)) == 3


def test_online_training_resume_matches(cfg: ExperimentConfig, tmp_path: Path) -> None:
    small = _online(cfg)
    data = _fake_dataset(small, 100)
    straight = train_npe(small, data, max_epochs=3, fresh=_FakeFresh(small))
    ckpt = tmp_path / "run.ckpt"
    train_npe(
        small, data, max_epochs=2, checkpoint=ckpt, checkpoint_every=1, fresh=_FakeFresh(small)
    )
    resumed = train_npe(
        small, data, max_epochs=3, checkpoint=ckpt, checkpoint_every=1, fresh=_FakeFresh(small)
    )
    np.testing.assert_allclose(
        [h["val_loss"] for h in resumed.history],
        [h["val_loss"] for h in straight.history],
        rtol=1e-5,
    )
