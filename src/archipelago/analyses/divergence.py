from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.sparse import csr_matrix

from ..models import (
    Separation,
    SeparationPairs,
    SeparationWindowPairs,
    SeparationWindows,
)

# How separate the islands are: MMD (maximum mean discrepancy) between their genomes. Exact MMD
# sums a Gaussian kernel exp(-|x - y|^2 / h) over every pair of points, which is quadratic. With
# random Fourier features (Rahimi & Recht, 2007) the kernel becomes a dot product of explicit
# features z(x) = [cos(w.x), sin(w.x)] / sqrt(D), w ~ N(0, 2/h I), and MMD^2 becomes the squared
# distance between two mean feature vectors: linear in the number of evaluations.

# Random frequencies per feature map; more -> closer to exact MMD, slower.
FREQUENCIES = 512
# Generations per window in the over-time view.
WINDOW_GENERATIONS = 10
# Generation swaps per island pair in the permutation test; sets the smallest p (1 / (SWAPS + 1)).
SWAPS = 300
# Rows sampled for the median-heuristic bandwidth.
BANDWIDTH_SAMPLE = 2000
# Distinct rows turned into Fourier features at a time, so 100k rows never need the full feature matrix.
CHUNK = 10000


# The median heuristic: the median squared distance between points, from a sample.
def median_bandwidth(x: np.ndarray, rng: np.random.Generator) -> float:
    if len(x) > BANDWIDTH_SAMPLE:
        x = x[rng.choice(len(x), size=BANDWIDTH_SAMPLE, replace=False)]
    sq = (x * x).sum(axis=1)
    d2 = sq[:, None] + sq[None, :] - 2.0 * (x @ x.T)
    d2 = d2[np.triu_indices(len(x), k=1)]
    d2 = d2[d2 > 1e-12]
    return float(np.median(d2)) if d2.size else 1.0


def frequencies(dimension: int, bandwidth: float, rng: np.random.Generator) -> np.ndarray:
    return rng.normal(0.0, np.sqrt(2.0 / bandwidth), size=(dimension, FREQUENCIES))


# z(x) for every row, so that z(x) . z(y) approximates exp(-|x - y|^2 / bandwidth).
# float32: its rounding (~1e-7 relative) is far below the random-feature noise (a few percent).
def fourier_features(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    projection = x.astype(np.float32) @ w.astype(np.float32)
    m = w.shape[1]
    z = np.empty((len(x), 2 * m), dtype=np.float32)
    np.cos(projection, out=z[:, :m])
    np.sin(projection, out=z[:, m:])
    z *= np.float32(1.0 / np.sqrt(m))
    return z


# The distinct rows of x, and for each row the index of its distinct row, so duplicate genomes are featurised once.
def distinct_rows(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    seen: dict[bytes, int] = {}
    contiguous = np.ascontiguousarray(x)
    of_row = np.fromiter((seen.setdefault(row.tobytes(), len(seen)) for row in contiguous), dtype=np.int64, count=len(x))
    first = np.zeros(len(seen), dtype=np.int64)
    first[of_row[::-1]] = np.arange(len(x) - 1, -1, -1)
    return contiguous[first], of_row


# Feature sums (float64) and row counts per key, where every row carries a key in [0, size).
def _sums(distinct: np.ndarray, of_row: np.ndarray, key: np.ndarray, size: int, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    used, local = np.unique(of_row, return_inverse=True)
    local = local.ravel()
    order = np.argsort(local, kind="stable")
    bounds = np.searchsorted(local[order], np.arange(0, used.size + CHUNK, CHUNK))
    sums = np.zeros((size, 2 * w.shape[1]))
    for chunk, start in enumerate(range(0, used.size, CHUNK)):
        rows = order[bounds[chunk] : bounds[chunk + 1]]
        stop = min(start + CHUNK, used.size)
        # How many rows of each key share each distinct row of this chunk.
        tally = csr_matrix((np.ones(rows.size), (key[rows], local[rows] - start)), shape=(size, stop - start))
        sums += tally @ fourier_features(distinct[used[start:stop]], w)
    return sums, np.bincount(key, minlength=size).astype(np.float64)


def _gap(sum_a: np.ndarray, n_a: float, sum_b: np.ndarray, n_b: float) -> float:
    return float(((sum_a / n_a - sum_b / n_b) ** 2).sum())


# MMD^2 between two islands, and how often random generation swaps match or beat it. Whole
# generations move, not single evaluations, because a child sits next to its parent.
def swap_test(sums_a: np.ndarray, counts_a: np.ndarray, sums_b: np.ndarray, counts_b: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    total_a, total_b = sums_a.sum(axis=0), sums_b.sum(axis=0)
    n_a, n_b = counts_a.sum(), counts_b.sum()
    observed = _gap(total_a, n_a, total_b, n_b)
    delta = sums_b - sums_a
    delta_n = counts_b - counts_a
    at_least = 0
    for _ in range(SWAPS):
        swap = rng.random(len(delta)) < 0.5
        moved, moved_n = delta[swap].sum(axis=0), delta_n[swap].sum()
        if n_a + moved_n > 0 and n_b - moved_n > 0:
            at_least += _gap(total_a + moved, n_a + moved_n, total_b - moved, n_b - moved_n) >= observed
    return observed, (1 + at_least) / (1 + SWAPS)


# A window's typical distance and its (island a, island b, mmd2) pairs, at the window's own scale; None with fewer than two islands.
# The window has its own seed, so it doesn't depend on the windows before it.
# Rows are put in (island, seq) order first, so batch and streaming give the same answer.
def window_divergence(
    x: np.ndarray, islands: np.ndarray, seq: np.ndarray, seed: int, window: int
) -> tuple[float, list[tuple[int, int, float]]] | None:
    order = np.lexsort((seq, islands))
    x, islands = x[order], islands[order]
    present = sorted(int(i) for i in np.unique(islands))
    if len(present) < 2:
        return None
    rng = np.random.default_rng([seed, window])
    h = median_bandwidth(x, rng)
    distinct, of_row = distinct_rows(x)
    sums, sizes = _sums(distinct, of_row, np.searchsorted(present, islands), len(present), frequencies(x.shape[1], h, rng))
    pairs = [(present[a], present[b], _gap(sums[a], sizes[a], sums[b], sizes[b])) for a, b in combinations(range(len(present)), 2)]
    return float(np.sqrt(h)), pairs


# MMD between islands for one run: every pair over the whole run with a generation-swap p-value,
# and every pair per window of generations at that window's own scale (one whole-run scale is set
# by the wide early search and makes a contracted late population look the same everywhere).
def island_divergence(x: np.ndarray, islands: np.ndarray, generations: np.ndarray, seq: np.ndarray, seed: int) -> Separation:
    order = np.lexsort((seq, islands))
    x, islands, generations, seq = x[order], islands[order], generations[order], seq[order]
    keys = sorted(int(i) for i in np.unique(islands))
    pairs: dict[str, list] = {"a": [], "b": [], "mmd2": [], "p": []}
    windows: dict[str, list] = {"from_generation": [], "typical_distance": []}
    window_pairs: dict[str, list] = {"window": [], "a": [], "b": [], "mmd2": []}
    typical = None
    if len(keys) >= 2:
        rng = np.random.default_rng(seed)
        bandwidth = median_bandwidth(x, rng)
        typical = float(np.sqrt(bandwidth))
        group = np.searchsorted(keys, islands)
        first = int(generations.min())
        cells = int(generations.max()) - first + 1
        distinct, of_row = distinct_rows(x)
        key = group * cells + (generations - first)
        flat_sums, flat_counts = _sums(distinct, of_row, key, len(keys) * cells, frequencies(x.shape[1], bandwidth, rng))
        sums, counts = flat_sums.reshape(len(keys), cells, -1), flat_counts.reshape(len(keys), cells)
        for i, j in combinations(range(len(keys)), 2):
            mmd2, p = swap_test(sums[i], counts[i], sums[j], counts[j], rng)
            for name, value in zip(("a", "b", "mmd2", "p"), (keys[i], keys[j], mmd2, p)):
                pairs[name].append(value)

        window_of = generations // WINDOW_GENERATIONS
        for window in np.unique(window_of).tolist():
            rows = window_of == window
            found = window_divergence(x[rows], islands[rows], seq[rows], seed, window)
            if found is None:
                continue
            index = len(windows["from_generation"])
            windows["from_generation"].append(window * WINDOW_GENERATIONS)
            windows["typical_distance"].append(found[0])
            for a, b, gap in found[1]:
                for name, value in zip(("window", "a", "b", "mmd2"), (index, a, b, gap)):
                    window_pairs[name].append(value)

    return Separation.model_construct(
        method="mmd-random-fourier-features",
        typical_distance=typical,
        pairs=SeparationPairs.model_construct(**pairs),
        windows=SeparationWindows.model_construct(**windows),
        window_pairs=SeparationWindowPairs.model_construct(**window_pairs),
    )
