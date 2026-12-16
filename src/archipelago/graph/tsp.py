"""A second, horizontal layout for the final clusters of symmetric TSP runs."""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from ..encoding.features import FeatureSet, FeatureStore
from ..encoding.genome import PERMUTATION
from ..models import JaccardMDS
from ..records import RunMeta
from .state import GraphState

# Full MDS stores several dense N x N matrices.
MAX_NODES = 1000
MAX_STEPS = 60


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


def _distances(roads: list[np.ndarray]) -> np.ndarray:
    # PermutationAdapter already gives unique undirected edges, including the closing edge.
    lengths = np.array([len(row) for row in roads])
    _, columns = np.unique(np.concatenate(roads), return_inverse=True)
    edges = csr_matrix((np.ones(columns.size), columns, np.r_[0, lengths.cumsum()]))
    shared = (edges @ edges.T).toarray()
    return 1 - shared / (lengths[:, None] + lengths - shared)


def _embed(d: np.ndarray) -> np.ndarray:
    """Classical scaling followed by equal-weight metric SMACOF in the plane."""
    n = len(d)
    squared = d**2
    centered = squared.mean(axis=0) - squared
    gram = 0.5 * (centered - centered.mean(axis=1, keepdims=True))
    values, vectors = eigh(gram, subset_by_index=(n - 2, n - 1))
    keep = values > max(0.0, values[-1]) * 1e-12
    xy = gram @ (vectors[:, keep][:, ::-1] / np.sqrt(values[keep][::-1]))
    xy = np.pad(xy, ((0, 0), (0, 2 - xy.shape[1])))

    previous = np.inf
    for _ in range(MAX_STEPS):
        current = cdist(xy, xy)
        stress = np.square(current - d).sum()
        if stress == 0 or (np.isfinite(previous) and previous - stress <= 1e-6 * previous):
            break
        previous = stress
        ratio = np.divide(d, current, out=np.zeros_like(d), where=current > 0)
        xy = (ratio.sum(axis=1)[:, None] * xy - ratio @ xy) / n
    return xy


def layout(meta: RunMeta, state: GraphState, ids: list[int], features: FeatureSet | FeatureStore | None) -> JaccardMDS | None:
    if meta.benchmark != "tsp" or meta.genome_encoding != PERMUTATION or not 3 <= len(ids) <= MAX_NODES:
        return None
    if features is None or features.sets is None:
        return None
    cities = meta.benchmark_params.get("num_cities", meta.benchmark_params.get("dimension"))
    # Batch features include rejected rows. Stream features are already in usable row order.
    usable = features.usable if isinstance(features, FeatureSet) else None
    rows = _representatives(state, ids, features.matrix, usable)
    roads = [features.sets[i] for i in rows]
    if not cities or any(len(row) != cities for row in roads):
        return None

    with threadpool_limits(limits=1, user_api="blas"):
        d = _distances(roads)
        if not d.any():
            return None
        try:
            xy = _embed(d)
        except np.linalg.LinAlgError:
            return None

    # Preserve relative distances with a single scale for both axes.
    span = np.ptp(xy, axis=0)
    if not np.isfinite(xy).all() or not span.max():
        return None
    xy = (xy - xy.min(axis=0) - span / 2) * (2 / span.max())
    return JaccardMDS(x=xy[:, 0].tolist(), y=xy[:, 1].tolist())
