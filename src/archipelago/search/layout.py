from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.linalg import eigh, orthogonal_procrustes
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from ..config import LAYOUT_BY_METRIC, MDS_LANDMARKS
from ..encoding.features import FeatureSet, FeatureStore, Metric
from ..encoding.genome import PERMUTATION
from ..models import JaccardMDS, LayoutInfo
from ..records import RunMeta
from .state import GraphState

COMPONENTS = 3
# The tour layout stores several dense pairwise matrices.
JACCARD_MAX_NODES = 1000
SMACOF_STEPS = 60


# A fitted projection that can place rows it wasn't fitted on: raw components, then the
# min-max scaling of the rows it was fitted on.
@dataclass(frozen=True)
class Projection:
    method: str
    raw: Callable[[np.ndarray], np.ndarray]
    low: np.ndarray
    span: np.ndarray
    variance_kept_2d: float
    variance_kept_3d: float


def _pad(matrix: np.ndarray) -> np.ndarray:
    if matrix.shape[1] >= COMPONENTS:
        return matrix[:, :COMPONENTS]
    padded = np.zeros((matrix.shape[0], COMPONENTS))
    padded[:, : matrix.shape[1]] = matrix
    return padded


def _scale(coords: np.ndarray, low: np.ndarray, span: np.ndarray) -> np.ndarray:
    safe = np.where(span > 0, span, 1.0)
    return np.where(span > 0, (coords - low) / safe * 2.0 - 1.0, 0.0)


def _pca(matrix: np.ndarray, seed: int) -> tuple[Callable[[np.ndarray], np.ndarray], list[float]]:
    components = min(COMPONENTS, matrix.shape[0], matrix.shape[1])
    model = PCA(n_components=components, random_state=seed).fit(matrix)
    return lambda rows: _pad(model.transform(rows)), [float(v) for v in model.explained_variance_ratio_]


# Landmark (classical) MDS: embed a random sample exactly, then place every row relative to it.
# On Euclidean feature distances, classical MDS of the landmarks is PCA of the landmarks
# (Gower), so it is solved with an SVD of the centred landmarks: the same embedding (up to axis
# sign) and eigenvalue ratios, without the landmarks x landmarks eigenproblem, and placing a
# row is a projection instead of distances to every landmark.
def _mds(matrix: np.ndarray, seed: int) -> tuple[Callable[[np.ndarray], np.ndarray], list[float]]:
    rng = np.random.default_rng(seed)
    take = min(MDS_LANDMARKS, matrix.shape[0])
    index = rng.choice(matrix.shape[0], size=take, replace=False) if take < matrix.shape[0] else np.arange(take)
    anchors = matrix[index]
    mean = anchors.mean(axis=0)
    _, singular, rotation = np.linalg.svd(anchors - mean, full_matrices=False)
    values = singular**2
    total = float(values.sum())
    variance = [float(v / total) for v in values[:COMPONENTS]] if total > 0 else []
    basis = rotation[:COMPONENTS].T

    def raw(rows: np.ndarray) -> np.ndarray:
        return _pad((rows - mean) @ basis)

    return raw, variance


# Fit a projection and return it with the scaled coordinates. The metric supplies the default method.
def fit(matrix: np.ndarray, metric: Metric, seed: int, *, method: Literal["pca", "mds"] | None = None) -> tuple[Projection, np.ndarray]:
    if matrix.shape[0] < 2 or matrix.shape[1] == 0:
        zeros = np.zeros(COMPONENTS)
        projection = Projection("none", lambda rows: np.zeros((rows.shape[0], COMPONENTS)), zeros, zeros, 0.0, 0.0)
        return projection, np.zeros((matrix.shape[0], COMPONENTS))

    method = method if method is not None else LAYOUT_BY_METRIC[metric.value]
    raw, variance = _mds(matrix, seed) if method == "mds" else _pca(matrix, seed)
    coords = raw(matrix)
    low = coords.min(axis=0)
    span = coords.max(axis=0) - low
    projection = Projection(
        method=method,
        raw=raw,
        low=low,
        span=span,
        variance_kept_2d=round(sum(variance[:2]), 6),
        variance_kept_3d=round(sum(variance[:3]), 6),
    )
    return projection, _scale(coords, low, span)


# Place rows the projection wasn't fitted on; they can fall outside the fitted range, so clip.
def transform(projection: Projection, matrix: np.ndarray) -> np.ndarray:
    if matrix.shape[0] == 0:
        return np.zeros((0, COMPONENTS))
    return np.clip(_scale(projection.raw(matrix), projection.low, projection.span), -1.0, 1.0)


# None when no projection was ever fitted (no usable rows).
def layout_info(projection: Projection | None, jaccard_mds: JaccardMDS | None = None) -> LayoutInfo:
    if projection is None:
        return LayoutInfo(method="none", variance_kept_2d=0.0, variance_kept_3d=0.0)
    return LayoutInfo(
        method=projection.method,
        variance_kept_2d=projection.variance_kept_2d,
        variance_kept_3d=projection.variance_kept_3d,
        jaccard_mds=jaccard_mds,
    )


def _representatives(state: GraphState, ids: list[int], matrix: np.ndarray, usable: np.ndarray | None = None) -> list[int]:
    """Nearest visit to each visible node's centroid, breaking ties in processing order."""
    order = np.argsort(state.row_node[: state.rows], kind="stable")
    # In batch mode, map graph rows back to the source features before gathering each cluster.
    if usable is not None:
        order = usable[order]
    offsets = np.r_[0, state.visits[: state.nodes].cumsum()]
    chosen = []
    for node in ids:
        rows = order[offsets[node] : offsets[node + 1]]
        vectors = matrix[rows]
        squared = np.square(vectors - vectors.mean(axis=0)).sum(axis=1)
        chosen.append(int(rows[squared.argmin()]))
    return chosen


def _jaccard_distances(roads: list[np.ndarray]) -> np.ndarray:
    # PermutationAdapter already gives unique undirected edges, including the closing edge.
    lengths = np.array([len(row) for row in roads])
    _, columns = np.unique(np.concatenate(roads), return_inverse=True)
    edges = csr_matrix((np.ones(columns.size), columns, np.r_[0, lengths.cumsum()]))
    shared = (edges @ edges.T).toarray()
    return 1 - shared / (lengths[:, None] + lengths - shared)


def _jaccard_embedding(d: np.ndarray) -> np.ndarray:
    """Classical scaling followed by equal-weight metric SMACOF in three dimensions."""
    n = len(d)
    squared = d**2
    centered = squared.mean(axis=0) - squared
    gram = 0.5 * (centered - centered.mean(axis=1, keepdims=True))
    values, vectors = eigh(gram, subset_by_index=(n - COMPONENTS, n - 1))
    keep = values > max(0.0, values[-1]) * 1e-12
    xyz = gram @ (vectors[:, keep][:, ::-1] / np.sqrt(values[keep][::-1]))
    xyz = _pad(xyz)

    previous = np.inf
    for _ in range(SMACOF_STEPS):
        current = cdist(xyz, xyz)
        stress = np.square(current - d).sum()
        if stress == 0 or (np.isfinite(previous) and previous - stress <= 1e-6 * previous):
            break
        previous = stress
        ratio = np.divide(d, current, out=np.zeros_like(d), where=current > 0)
        xyz = (ratio.sum(axis=1)[:, None] * xyz - ratio @ xyz) / n
    return xyz


def jaccard_layout(
    meta: RunMeta, state: GraphState, ids: list[int], features: FeatureSet | FeatureStore | None, reference: np.ndarray | None = None
) -> JaccardMDS | None:
    """Positions for symmetric TSP networks, in visible node order."""
    if meta.benchmark != "tsp" or meta.genome_encoding != PERMUTATION or not 3 <= len(ids) <= JACCARD_MAX_NODES:
        return None
    if features is None or features.sets is None:
        return None
    cities = meta.benchmark_params.get("num_cities", meta.benchmark_params.get("dimension"))
    # Older logs omit the distance matrix. When present, exclude directed tours.
    if "distances" in meta.problem:
        try:
            costs = np.asarray(meta.problem["distances"], dtype=float)
        except (TypeError, ValueError, OverflowError):
            return None
        if costs.shape != (cities, cities) or not np.isfinite(costs).all() or not np.array_equal(costs, costs.T):
            return None
    usable = features.usable if isinstance(features, FeatureSet) else None
    rows = _representatives(state, ids, features.matrix, usable)
    roads = [features.sets[i] for i in rows]
    if not cities or any(len(row) != cities for row in roads):
        return None

    with threadpool_limits(limits=1, user_api="blas"):
        d = _jaccard_distances(roads)
        if not d.any():
            return None
        try:
            xyz = _jaccard_embedding(d)
            # The solution is free to rotate or reflect. Use the same warm-up IDs on every
            # fit, including finish(), so the orientation doesn't depend on chunk boundaries.
            if reference is not None:
                shared = np.flatnonzero(np.asarray(ids) < len(reference))
                if len(shared) >= COMPONENTS:
                    source = xyz[shared]
                    target = reference[np.asarray(ids)[shared]]
                    rotation, _ = orthogonal_procrustes(source - source.mean(axis=0), target - target.mean(axis=0))
                    xyz = xyz @ rotation
        except np.linalg.LinAlgError:
            return None

    # Preserve relative distances with a single scale for all three axes.
    span = np.ptp(xyz, axis=0)
    if not np.isfinite(xyz).all() or not span.max():
        return None
    xyz = (xyz - xyz.min(axis=0) - span / 2) * (2 / span.max())
    return JaccardMDS(x=xyz[:, 0].tolist(), y=xyz[:, 1].tolist(), z=xyz[:, 2].tolist())
