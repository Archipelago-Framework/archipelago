from __future__ import annotations

import zlib
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh, orthogonal_procrustes
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist

from ..config import (
    MDS_FIRST_FIT_STEPS,
    MDS_FULL_FIT,
    MDS_LANDMARK_KEEP,
    MDS_LANDMARKS,
    MDS_MEDOID_SAMPLE,
    MDS_PLACE_STEPS,
    MDS_REFIT_STEPS,
)


@dataclass(frozen=True)
class Figures:
    stress_2d: float
    stress_3d: float
    # None with too few distinct points for the share to mean anything.
    neighbours_2d: float | None


@dataclass(frozen=True)
class Fit:
    # One row per input set, in input order.
    positions: np.ndarray
    # The sets new points are placed against, and their positions.
    anchors: list[np.ndarray]
    anchor_positions: np.ndarray
    figures: Figures


def _incidence(sets: Sequence[np.ndarray]) -> tuple[csr_matrix, np.ndarray]:
    sizes = np.array([len(s) for s in sets])
    _, columns = np.unique(np.concatenate(sets), return_inverse=True)
    return csr_matrix((np.ones(columns.size), columns, np.r_[0, sizes.cumsum()])), sizes


def _distances(left: csr_matrix, left_sizes: np.ndarray, right: csr_matrix, right_sizes: np.ndarray) -> np.ndarray:
    shared = (left @ right.T).toarray()
    union = left_sizes[:, None] + right_sizes[None, :] - shared
    return np.clip(1 - np.divide(shared, union, out=np.ones_like(shared), where=union > 0), 0.0, 1.0)


def jaccard(a: Sequence[np.ndarray], b: Sequence[np.ndarray] | None = None) -> np.ndarray:
    matrix, sizes = _incidence([*a, *(b or [])])
    n = len(a)
    if b is None:
        d = _distances(matrix, sizes, matrix, sizes)
        np.fill_diagonal(d, 0.0)
        return d
    return _distances(matrix[:n], sizes[:n], matrix[n:], sizes[n:])


# The member with the smallest total Jaccard distance to the others, from a fixed-size sample.
def medoid(sets: Sequence[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    if len(sets) > MDS_MEDOID_SAMPLE:
        sets = [sets[i] for i in rng.choice(len(sets), MDS_MEDOID_SAMPLE, replace=False)]
    if len(sets) <= 2:
        return sets[0]
    return sets[int(jaccard(sets).sum(axis=1).argmin())]


# Classical scaling of sqrt(Jaccard), which embeds in Euclidean space without negative eigenvalues.
# Its squared distances are the Jaccard distances themselves, so d goes in as they are.
def _classical(d: np.ndarray, dims: int) -> np.ndarray:
    n = len(d)
    gram = -0.5 * (d - d.mean(axis=0) - d.mean(axis=1, keepdims=True) + d.mean())
    values, vectors = eigh(gram, subset_by_index=(max(n - dims, 0), n - 1))
    out = np.zeros((n, dims))
    take = min(dims, n)
    out[:, :take] = vectors[:, ::-1][:, :take] * np.sqrt(np.maximum(values[::-1][:take], 0.0))
    return out


# Unweighted SMACOF (Guttman transform), moving only the columns in free.
# The stress majoriser is separable by column, so fixing some columns still never raises the stress.
def _smacof(x: np.ndarray, d: np.ndarray, steps: int, free: slice = slice(None)) -> np.ndarray:
    n = len(d)
    x = x.copy()
    previous = np.inf
    for _ in range(steps):
        current = cdist(x, x)
        value = np.square(current - d).sum()
        # Stop once a step lowers the stress by less than a millionth.
        if np.isfinite(previous) and previous - value <= 1e-6 * previous:
            break
        previous = value
        ratio = np.divide(d, current, out=np.zeros_like(d), where=current > 0)
        x[:, free] = ((ratio.sum(axis=1)[:, None] * x - ratio @ x) / n)[:, free]
    return x


# Moves each point to lower its stress against fixed anchors, in the free columns only.
# The mean over anchors of x_k + r_ik (x_i - x_k) is expanded, so no points x anchors x 3 array is built.
def _place(anchors: np.ndarray, d: np.ndarray, start: np.ndarray, free: slice) -> np.ndarray:
    x = start.copy()
    fixed = anchors[:, free]
    centre = fixed.mean(axis=0)
    ratio = np.empty_like(d)
    for _ in range(MDS_PLACE_STEPS):
        cdist(x, anchors, out=ratio)
        np.divide(d, ratio, out=ratio, where=ratio > 0)
        # einsum works row by row, unlike a BLAS product, so a set's position doesn't depend on what is placed with it.
        weighted = np.einsum("ij,jk->ik", ratio, fixed, optimize=False)
        x[:, free] = centre + (ratio.sum(axis=1, keepdims=True) * x[:, free] - weighted) / len(anchors)
    return x


# Each set is placed on its own, so it gets the same position whatever else is placed with it.
# Blocks of 1,024 sets bound the memory, which grows with sets x anchors.
def place(fit: Fit, sets: Sequence[np.ndarray]) -> np.ndarray:
    if not sets:
        return np.zeros((0, 3))
    return np.vstack([_place_block(fit, sets[i : i + 1024]) for i in range(0, len(sets), 1024)])


def _place_block(fit: Fit, sets: Sequence[np.ndarray]) -> np.ndarray:
    d = jaccard(sets, fit.anchors)
    start = fit.anchor_positions[d.argmin(axis=1)].copy()
    # A set that shares nothing with any anchor would be pulled to the same spot as every other such set.
    # It stays on the map's rim instead, at an angle set by its own contents.
    blind = np.flatnonzero(d.min(axis=1) >= 1)
    if blind.size:
        centre = fit.anchor_positions.mean(axis=0)
        radius = np.linalg.norm(fit.anchor_positions[:, :2] - centre[:2], axis=1).max()
        angles = np.array([zlib.crc32(sets[i].tobytes()) for i in blind]) / 2**32 * 2 * np.pi
        start[blind] = centre
        start[blind, :2] += radius * np.column_stack([np.cos(angles), np.sin(angles)])
    xy = _place(fit.anchor_positions[:, :2], d, start[:, :2], slice(None))
    placed = _place(fit.anchor_positions, d, np.column_stack([xy, start[:, 2]]), slice(2, 3))
    placed[blind] = start[blind]
    # A set identical to an anchor takes the anchor's position.
    exact = d.min(axis=1) == 0
    placed[exact] = fit.anchor_positions[d[exact].argmin(axis=1)]
    return placed


# Landmarks are drawn at random, which follows where the clusters are.
# Farthest-point picks would favour clusters that share nothing with any other, which carry no structure.
# A refit keeps the first MDS_LANDMARK_KEEP of the last landmarks and fills the rest from other clusters.
def _landmarks(n: int, count: int, previous: list[int]) -> np.ndarray:
    kept = previous[: int(MDS_LANDMARK_KEEP * count)]
    fresh = np.setdiff1d(np.arange(n), previous)
    if fresh.size < count - len(kept):
        fresh = np.setdiff1d(np.arange(n), kept)
    chosen = np.random.default_rng(n).choice(fresh, count - len(kept), replace=False)
    return np.concatenate([np.array(kept, dtype=np.int64), chosen.astype(np.int64)])


def _stress(x: np.ndarray, d: np.ndarray) -> float:
    upper = np.triu_indices(len(d), 1)
    m, t = cdist(x, x)[upper], d[upper]
    if not t.any():
        return 0.0
    # A map with every point in one place keeps none of the distances.
    if not m.any():
        return 1.0
    scale = (m @ t) / (m @ m)
    return round(float(np.sqrt(np.square(scale * m - t).sum() / np.square(t).sum())), 6)


# Share of each point's 10 nearest on the map that are among its 10 nearest by Jaccard distance.
# Points tied at the cut-off share the places left, so ties earn the overlap a random pick would.
def _neighbours(x: np.ndarray, d: np.ndarray) -> float | None:
    n, k = len(d), 10
    if n <= k + 1:
        return None
    true = d + np.diag(np.full(n, np.inf))
    cut = np.sort(true, axis=1)[:, k - 1 : k]
    nearer, tied = true < cut - 1e-12, np.abs(true - cut) <= 1e-12
    share = (k - nearer.sum(axis=1, keepdims=True)) / tied.sum(axis=1, keepdims=True)
    credit = np.where(nearer, 1.0, np.where(tied, share, 0.0))
    drawn = np.argsort(cdist(x, x) + np.diag(np.full(n, np.inf)), axis=1, kind="stable")[:, :k]
    return round(float(np.take_along_axis(credit, drawn, axis=1).sum()) / (n * k), 6)


def figures(x: np.ndarray, d: np.ndarray) -> Figures:
    return Figures(stress_2d=_stress(x[:, :2], d), stress_3d=_stress(x, d), neighbours_2d=_neighbours(x[:, :2], d))


# The rotation or reflection, shift and one scale that best map moved onto previous.
# z only flips, shifts and scales with x and y.
def _align(moved: np.ndarray, previous: np.ndarray) -> np.ndarray:
    a = moved - moved.mean(axis=0)
    b = previous - previous.mean(axis=0)
    rotation, _ = orthogonal_procrustes(a[:, :2], b[:, :2])
    xy = a[:, :2] @ rotation
    scale = (xy * b[:, :2]).sum() / (xy * xy).sum() if (xy * xy).sum() > 0 else 1.0
    z = a[:, 2] if (a[:, 2] * b[:, 2]).sum() >= 0 else -a[:, 2]
    return np.column_stack([xy, z]) * scale + previous.mean(axis=0)


def _principal(xy: np.ndarray) -> np.ndarray:
    centred = xy - xy.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    return centred @ vt.T


def _flat(values: np.ndarray, scale: float) -> bool:
    return float(np.ptp(values)) <= 1e-9 * max(scale, 1e-12)


# A start with fewer than two real flat axes, such as a first fit over one or two distinct sets.
# SMACOF can't grow an axis that starts at zero, so such a map is fitted again from scratch.
def collapsed(start: np.ndarray) -> bool:
    centred = start[:, :2] - start[:, :2].mean(axis=0)
    spread = np.linalg.svd(centred, compute_uv=False)
    return bool(spread[-1] <= 1e-9 * max(float(spread[0]), 1e-12))


# A 2D fit for the flat map, then a third axis fitted with x and y held where they are.
# start, the sets' positions in the current map, makes it a refit that continues from that map.
# A depth axis with no spread starts from classical MDS instead.
def _fit_points(d: np.ndarray, start: np.ndarray | None) -> np.ndarray:
    classical = _classical(d, 3)
    if start is None:
        xy = _principal(_smacof(classical[:, :2], d, MDS_FIRST_FIT_STEPS))
        return _smacof(np.column_stack([xy, classical[:, 2]]), d, MDS_FIRST_FIT_STEPS, slice(2, 3))
    xy = _smacof(start[:, :2], d, MDS_REFIT_STEPS)
    z = classical[:, 2] if _flat(start[:, 2], float(np.ptp(xy))) else start[:, 2]
    return _smacof(np.column_stack([xy, z]), d, MDS_REFIT_STEPS, slice(2, 3))


# previous, the sets' positions in the current map (NaN where a set has none), makes it a refit that lines up with that map.
# keep lists the last fit's landmarks, most important first.
def fit(sets: Sequence[np.ndarray], previous: np.ndarray | None = None, keep: np.ndarray | None = None) -> Fit:
    # Identical sets are fitted once and share a position.
    first: dict[bytes, int] = {}
    for i, s in enumerate(sets):
        first.setdefault(s.tobytes(), i)
    group_of = {key: g for g, key in enumerate(first)}
    group = np.array([group_of[s.tobytes()] for s in sets], dtype=np.int64)
    distinct = [sets[i] for i in first.values()]
    n = len(distinct)
    if n < 3:
        positions = np.zeros((n, 3))
        if n == 2:
            positions[:, 0] = [-1.0, 1.0]
        result = positions[group]
        return Fit(result, distinct, positions, Figures(0.0, 0.0, None))

    representatives = np.array(list(first.values()))
    known = None
    if previous is not None:
        known = previous[representatives]
    d_all = None
    if n <= MDS_FULL_FIT:
        chosen = np.arange(n)
        d = d_all = jaccard(distinct)
    else:
        previous_landmarks = [] if keep is None else list(dict.fromkeys(group[keep].tolist()))
        chosen = _landmarks(n, MDS_LANDMARKS, previous_landmarks)
        d = jaccard([distinct[i] for i in chosen])

    start = None
    if known is not None and np.isfinite(known[chosen]).all(axis=1).sum() >= 3:
        start = known[chosen].copy()
        missing = ~np.isfinite(start).all(axis=1)
        if missing.any():
            have = np.flatnonzero(~missing)
            near = have[d[np.ix_(np.flatnonzero(missing), have)].argmin(axis=1)]
            start[missing] = start[near]
    if start is not None and collapsed(start):
        start = None
    anchor_positions = _fit_points(d, start)
    if start is not None:
        anchor_positions = _align(anchor_positions, start)

    positions = np.zeros((n, 3))
    positions[chosen] = anchor_positions
    rest = np.setdiff1d(np.arange(n), chosen)
    anchors = [distinct[i] for i in chosen]
    partial = Fit(positions, anchors, anchor_positions, Figures(0.0, 0.0, 0.0))
    if rest.size:
        positions[rest] = place(partial, [distinct[i] for i in rest])
    if d_all is None:
        sample = np.sort(np.random.default_rng(n).choice(n, MDS_FULL_FIT, replace=False))
        score = figures(positions[sample], jaccard([distinct[i] for i in sample]))
    else:
        score = figures(positions, d_all)
    return Fit(positions[group], anchors, anchor_positions, score)
