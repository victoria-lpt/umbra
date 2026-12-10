import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ttvcompanion.inference.embedding import (  # noqa: E402
    ConvEmbedding,
    TimingEmbedding,
    TransformerEmbedding,
    make_embedding,
)
from ttvcompanion.simulation.features import N_CHANNELS  # noqa: E402

pytestmark = pytest.mark.ml

KINDS = ["deepsets", "conv", "transformer"]


def _x(rows: np.ndarray, max_t: int) -> "torch.Tensor":
    block = np.zeros((max_t, N_CHANNELS))
    block[: len(rows)] = rows
    flat = np.concatenate([block.ravel(), [2.0, 1.0]])
    return torch.as_tensor(flat[None], dtype=torch.float32)


def _rows(n: int = 7) -> np.ndarray:
    t = np.linspace(0, 1, n)
    return np.column_stack([t, np.sin(7 * t), np.full(n, 1.2), np.ones(n)])


def _pair(kind: str) -> tuple["torch.nn.Module", "torch.nn.Module"]:
    torch.manual_seed(0)
    small = make_embedding(kind, max_transits=16, out_dim=8).eval()
    big = make_embedding(kind, max_transits=40, out_dim=8).eval()
    big.load_state_dict(small.state_dict())  # weights don't depend on max_transits
    return small, big


@pytest.mark.parametrize("kind", KINDS)
def test_invariant_to_padding_width(kind: str) -> None:
    small, big = _pair(kind)
    with torch.no_grad():
        torch.testing.assert_close(
            small(_x(_rows(), 16)), big(_x(_rows(), 40)), atol=1e-5, rtol=1e-5
        )


@pytest.mark.parametrize("kind", ["deepsets", "transformer"])
def test_time_stamped_set_models_ignore_row_order(kind: str) -> None:
    """DeepSets and the transformer read times, not row positions."""
    small, big = _pair(kind)
    with torch.no_grad():
        torch.testing.assert_close(
            small(_x(_rows(), 16)), big(_x(_rows()[::-1].copy(), 40)), atol=1e-5, rtol=1e-5
        )


def test_conv_is_sensitive_to_transit_order() -> None:
    """Shuffling which O-C sits next to which changes the conv summary."""
    rows = _rows(12)
    shuffled = rows.copy()
    shuffled[:, 1] = rows[np.random.default_rng(1).permutation(12), 1]
    torch.manual_seed(0)
    conv = ConvEmbedding(max_transits=16, out_dim=8).eval()
    deep = TimingEmbedding(max_transits=16, out_dim=8).eval()
    with torch.no_grad():
        assert not torch.allclose(conv(_x(rows, 16)), conv(_x(shuffled, 16)), atol=1e-4)
        # Same rows, reversed: DeepSets is identical, conv is not.
        rev = rows[::-1].copy()
        torch.testing.assert_close(deep(_x(rows, 16)), deep(_x(rev, 16)))
        assert not torch.allclose(conv(_x(rows, 16)), conv(_x(rev, 16)), atol=1e-4)


def test_transformer_models_interactions_between_transits() -> None:
    """Moving one transit changes the others' tokens via attention, so the
    summary is not a sum of independent per-transit terms (unlike DeepSets)."""
    torch.manual_seed(0)
    net = TransformerEmbedding(max_transits=16, out_dim=8).eval()
    a, b = _rows(6), _rows(6)
    b[0, 1] += 2.0
    c, d = a.copy(), b.copy()
    c[5, 1] += 2.0
    d[5, 1] += 2.0
    with torch.no_grad():
        f = [net(_x(r, 16)) for r in (a, b, c, d)]
    # For an additive (DeepSets-mean) model, f(b)-f(a) == f(d)-f(c) exactly.
    assert not torch.allclose(f[1] - f[0], f[3] - f[2], atol=1e-4)


def test_unknown_embedding_rejected() -> None:
    with pytest.raises(ValueError):
        make_embedding("lstm", max_transits=8, out_dim=4)  # type: ignore[arg-type]
