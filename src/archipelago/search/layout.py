from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from ..encoding.features import Metric
from ..encoding.genome import PERMUTATION
from ..models import JaccardLayout, NoLayout, PcaLayout
from ..records import RunMeta
from . import mds
from .state import GraphState

COMPONENTS = 3


# A fitted projection that can place rows it wasn't fitted on.
# raw gives the components, which centre and factor scale as the fitted rows were.
@dataclass(frozen=True)
class Projection:
    raw: Callable[[np.ndarray], np.ndarray]
    centre: np.ndarray
    factor: float
    variance_kept_2d: float
    variance_kept_3d: float


def _pad(matrix: np.ndarray) -> np.ndarray:
    if matrix.shape[1] >= COMPONENTS:
        return matrix[:, :COMPONENTS]
    padded = np.zeros((matrix.shape[0], COMPONENTS))
    padded[:, : matrix.shape[1]] = matrix
    return padded


# The centre and the one factor for every axis that make the widest axis span -1..1, so the map keeps its proportions.
# The factor is 0 when every point is in the same place.
def uniform_scale(points: np.ndarray) -> tuple[np.ndarray, float]:
    low, high = points.min(axis=0), points.max(axis=0)
    widest = float((high - low).max())
    return (low + high) / 2, 2.0 / widest if widest > 0 else 0.0


# PCA on the feature vectors, with the scaled coordinates. None when there is nothing to fit.
def fit(matrix: np.ndarray, seed: int) -> tuple[Projection | None, np.ndarray]:
    if matrix.shape[0] < 2 or matrix.shape[1] == 0:
        return None, np.zeros((matrix.shape[0], COMPONENTS))

    components = min(COMPONENTS, matrix.shape[0], matrix.shape[1])
    model = PCA(n_components=components, random_state=seed).fit(matrix)
    variance = [float(v) for v in model.explained_variance_ratio_]

    def raw(rows: np.ndarray) -> np.ndarray:
        return _pad(model.transform(rows))

    coords = raw(matrix)
    centre, factor = uniform_scale(coords)
    projection = Projection(
        raw=raw,
        centre=centre,
        factor=factor,
        variance_kept_2d=round(sum(variance[:2]), 6),
        variance_kept_3d=round(sum(variance[:3]), 6),
    )
    return projection, (coords - centre) * factor


# Place rows the projection wasn't fitted on; they can fall outside the fitted range, so clip.
def transform(projection: Projection | None, matrix: np.ndarray) -> np.ndarray:
    if projection is None or matrix.shape[0] == 0:
        return np.zeros((matrix.shape[0], COMPONENTS))
    return np.clip((projection.raw(matrix) - projection.centre) * projection.factor, -1.0, 1.0)


def layout_info(projection: Projection | None) -> PcaLayout | NoLayout:
    if projection is None:
        return NoLayout(method="none")
    return PcaLayout(method="pca", variance_kept_2d=projection.variance_kept_2d, variance_kept_3d=projection.variance_kept_3d)


# Tours are compared as undirected edge sets, so a run whose distance matrix isn't symmetric keeps PCA.
def directed(problem: Mapping[str, Any]) -> bool:
    if "distances" not in problem:
        return False
    try:
        costs = np.asarray(problem["distances"], dtype=float)
    except (TypeError, ValueError, OverflowError):
        return False
    square = costs.ndim == 2 and costs.shape[0] == costs.shape[1] and np.isfinite(costs).all()
    return square and not np.array_equal(costs, costs.T)


# Tours and GP trees get the Jaccard map.
def uses_jaccard_map(meta: RunMeta, metric: Metric) -> bool:
    return metric is Metric.JACCARD and not (meta.genome_encoding == PERMUTATION and directed(meta.problem))


# Jaccard MDS positions per node, in the fit's own units; nodes keep their place between refits.
# The output is scaled so the shown nodes spanned -1..1 at the last refit.
@dataclass
class JaccardMap:
    positions: np.ndarray = field(default_factory=lambda: np.full((0, COMPONENTS), np.nan))
    fit: mds.Fit | None = None
    centre: np.ndarray = field(default_factory=lambda: np.zeros(COMPONENTS))
    factor: float = 1.0
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))

    def scaled(self, positions: np.ndarray) -> np.ndarray:
        return np.clip((positions - self.centre) * self.factor, -1.0, 1.0)


def _grow(jmap: JaccardMap, nodes: int) -> None:
    if len(jmap.positions) < nodes:
        jmap.positions = np.vstack([jmap.positions, np.full((nodes - len(jmap.positions), COMPONENTS), np.nan)])


# Each node's medoid among its rows' sets. usable maps graph rows to feature rows in batch.
def _medoids(jmap: JaccardMap, state: GraphState, ids: np.ndarray, sets: Sequence[np.ndarray], usable: np.ndarray | None) -> list[np.ndarray]:
    owner = state.row_node[: state.rows]
    order = np.argsort(owner, kind="stable")
    starts = np.searchsorted(owner[order], ids)
    ends = np.searchsorted(owner[order], ids, side="right")
    found = []
    for start, end in zip(starts.tolist(), ends.tolist()):
        rows = order[start:end]
        if usable is not None:
            rows = usable[rows]
        found.append(mds.medoid([sets[i] for i in rows.tolist()], jmap.rng))
    return found


# Fits the shown nodes, from the current map after the first fit, and keeps every other node's position.
def refit_map(jmap: JaccardMap, state: GraphState, ids: np.ndarray, sets: Sequence[np.ndarray], usable: np.ndarray | None = None) -> None:
    _grow(jmap, state.nodes)
    if not ids.size:
        return
    medoids = _medoids(jmap, state, ids, sets, usable)
    previous = keep = None
    if jmap.fit is not None:
        previous = jmap.positions[ids]
        rank = {anchor.tobytes(): r for r, anchor in enumerate(jmap.fit.anchors)}
        found = [(rank[m.tobytes()], i) for i, m in enumerate(medoids) if m.tobytes() in rank]
        keep = np.array([i for _, i in sorted(found)], dtype=np.int64)
    with threadpool_limits(limits=1, user_api="blas"):
        jmap.fit = mds.fit(medoids, previous, keep)
    jmap.positions[ids] = jmap.fit.positions
    jmap.centre, jmap.factor = uniform_scale(jmap.fit.positions)


# Coordinates for rows about to be added, and each new node's position by (island, label) for record_new_nodes.
# A row of a placed node takes its position; the first row of a new node places it from its own set.
def place_rows(
    jmap: JaccardMap, state: GraphState, keys: Sequence[tuple[int, int]], sets: Sequence[np.ndarray]
) -> tuple[np.ndarray, dict[tuple[int, int], np.ndarray]]:
    _grow(jmap, state.nodes)
    nodes = np.array([state.node_of.get(key, -1) for key in keys], dtype=np.int64)
    known = np.zeros(len(keys), dtype=bool)
    known[nodes >= 0] = ~np.isnan(jmap.positions[nodes[nodes >= 0]]).any(axis=1)
    coords = np.zeros((len(keys), COMPONENTS))
    coords[known] = jmap.scaled(jmap.positions[nodes[known]])
    first: dict[tuple[int, int], int] = {}
    for i in np.flatnonzero(~known).tolist():
        first.setdefault(keys[i], i)
    if not first or jmap.fit is None:
        return coords, {}
    with threadpool_limits(limits=1, user_api="blas"):
        positions = mds.place(jmap.fit, [sets[i] for i in first.values()])
    fresh = dict(zip(first, positions))
    for i in np.flatnonzero(~known).tolist():
        coords[i] = jmap.scaled(fresh[keys[i]])
    return coords, fresh


def record_new_nodes(jmap: JaccardMap, state: GraphState, fresh: dict[tuple[int, int], np.ndarray]) -> None:
    _grow(jmap, state.nodes)
    for key, position in fresh.items():
        jmap.positions[state.node_of[key]] = position


def row_coords(jmap: JaccardMap, state: GraphState) -> np.ndarray:
    _grow(jmap, state.nodes)
    positions = jmap.positions[state.row_node[: state.rows]]
    return jmap.scaled(np.where(np.isnan(positions), jmap.centre, positions))


def jaccard_info(jmap: JaccardMap) -> JaccardLayout:
    figures = jmap.fit.figures if jmap.fit is not None else mds.Figures(0.0, 0.0, None)
    return JaccardLayout(method="jaccard_mds", stress_2d=figures.stress_2d, stress_3d=figures.stress_3d, neighbours_2d=figures.neighbours_2d)
