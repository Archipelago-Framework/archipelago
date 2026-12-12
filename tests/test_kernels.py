import numpy as np
import pytest

from archipelago import kernels
from archipelago.encoding.hashing import MinHasher

pytestmark = pytest.mark.skipif(kernels.native is None, reason="the archipelago-kernels package isn't installed")


def test_the_minhash_kernel_matches_the_signatures() -> None:
    hasher = MinHasher(128, 0)
    rng = np.random.default_rng(3)
    sets = [np.unique(rng.integers(0, 2**64 - 1, size=int(size), dtype=np.uint64)) for size in rng.integers(0, 40, size=500)]

    keys = kernels.native.minhash(sets, hasher.a[:6], hasher.b[:6], MinHasher.MERSENNE_PRIME)

    assert np.array_equal(keys, np.array([hasher.signature(ids)[:6].astype(np.int64) for ids in sets]))
