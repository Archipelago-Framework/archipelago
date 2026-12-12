import numpy as np
import pytest

from archipelago import kernels
from archipelago.encoding.features import ExpressionTreeAdapter, PermutationAdapter
from archipelago.encoding.hashing import MinHasher

pytestmark = pytest.mark.skipif(kernels.native is None, reason="the archipelago-kernels package isn't installed")


# Calls fn once on the Python paths and once on the kernels.
def _both(monkeypatch: pytest.MonkeyPatch, fn):
    native = kernels.native
    monkeypatch.setattr(kernels, "native", None)
    python = fn()
    monkeypatch.setattr(kernels, "native", native)
    return python, fn()


def test_the_feature_kernels_encode_like_python(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(2)
    texts = ["sub(mul(x,-0.45799),add(1e-05,y))", "", "add(", "x,,)(", *("".join(rng.choice(list("ab1.-(),e _x9"), size=30)) for _ in range(300))]
    tours = [rng.permutation(n).tolist() for n in (1, 2, 5, 52, 100)]
    tree, tour = ExpressionTreeAdapter(3), PermutationAdapter(100, 3)

    python, rust = _both(monkeypatch, lambda: [tree.encode(t) for t in texts] + [tour.encode(t) for t in tours])
    for (python_vector, python_ids), (rust_vector, rust_ids) in zip(python, rust, strict=True):
        assert np.array_equal(python_vector, rust_vector)
        assert np.array_equal(python_ids, rust_ids) and python_ids.dtype == rust_ids.dtype


def test_the_minhash_kernel_matches_the_signatures() -> None:
    hasher = MinHasher(128, 0)
    rng = np.random.default_rng(3)
    sets = [np.unique(rng.integers(0, 2**64 - 1, size=int(size), dtype=np.uint64)) for size in rng.integers(0, 40, size=500)]

    keys = kernels.native.minhash(sets, hasher.a[:6], hasher.b[:6], MinHasher.MERSENNE_PRIME)

    assert np.array_equal(keys, np.array([hasher.signature(ids)[:6].astype(np.int64) for ids in sets]))
