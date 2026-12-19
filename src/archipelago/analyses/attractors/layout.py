from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ...encoding import genome
from ...encoding.features import Adapter, Metric, RealVectorAdapter, build_adapter
from ...models import (
    AttractorLayout,
    JaccardAttractorLayout,
    NoAttractorLayout,
    OriginalAttractorLayout,
    PcaAttractorLayout,
)
from ...search import mds
from ...search.layout import directed, fit, uniform_scale
from .locations import CONTINUOUS, Representative, expected_dimension


def _feature_matrix(adapter: Adapter, representatives: Sequence[Representative]) -> np.ndarray:
    features = [adapter.encode(rep.location)[0] for rep in representatives]
    width = max((feature.size for feature in features), default=0)
    matrix = np.zeros((len(features), width), dtype=np.float64)
    for i, feature in enumerate(features):
        matrix[i, : feature.size] = feature
    return matrix


def _project(matrix: np.ndarray, seed: int) -> tuple[list[tuple[float, float]], float | None]:
    if not np.isfinite(matrix).all():
        raise ValueError("Attractor layout requires finite features")
    if len(matrix) < 2 or np.all(matrix == matrix[0]):
        return [(0.0, 0.0)] * len(matrix), None

    projection, coordinates = fit(matrix, seed)
    if projection is None:
        return [(0.0, 0.0)] * len(matrix), None
    if not np.isfinite(coordinates).all():
        raise ValueError("Attractor projection returned non-finite coordinates")
    return [(float(x), float(y)) for x, y in coordinates[:, :2]], projection.variance_kept_2d


# The 2D part of a Jaccard MDS fit.
def _jaccard(adapter: Adapter, representatives: Sequence[Representative]) -> tuple[list[tuple[float, float]], mds.Figures]:
    sets = [adapter.encode(rep.location)[1] for rep in representatives]
    if any(s is None for s in sets):
        raise ValueError("Attractor layout requires genome sets")
    fitted = mds.fit([s for s in sets if s is not None])
    xy = fitted.positions[:, :2]
    centre, factor = uniform_scale(xy)
    xy = (xy - centre) * factor
    return [(float(x), float(y)) for x, y in xy], fitted.figures


# Fits once over all representatives and returns their positions in representative order.
# problem is the run's problem description, which says whether tours are directed.
def build_layout(
    representatives: Sequence[Representative], encoding: str, params: dict[str, Any], seed: int, problem: Mapping[str, Any] | None = None
) -> tuple[AttractorLayout, list[tuple[float, float]]]:
    dimension = expected_dimension(encoding, params)
    if dimension is None and encoding != genome.EXPRESSION_TREE:
        dimensions = {len(rep.location) for rep in representatives}
        if len(dimensions) == 1:
            (dimension,) = dimensions

    continuous = encoding in CONTINUOUS
    if continuous and dimension is None:
        return NoAttractorLayout(
            method="none",
            x_axis="x",
            y_axis="y",
            original_dimension=None,
            normalisation="none",
        ), []

    if continuous and dimension in (1, 2):
        coordinates = [(float(rep.location[0]), float(rep.location[1]) if dimension == 2 else 0.0) for rep in representatives]
        return OriginalAttractorLayout(
            method="original",
            x_axis="x1",
            y_axis="x2" if dimension == 2 else "0",
            original_dimension=dimension,
            normalisation="raw-units",
        ), coordinates

    if continuous:
        # Representatives already contain the position without velocity or sigma.
        adapter = RealVectorAdapter(genome.REAL_VECTOR, params.get("lower"), params.get("upper"))
        normalisation = "benchmark-bounds" if adapter.normalised else "raw-units"
    else:
        if encoding == genome.PERMUTATION and dimension is not None:
            params = {**params, "num_cities": dimension}
        adapter = build_adapter(encoding, params, seed)
        normalisation = "feature-adapter"

    jaccard = adapter.metric is Metric.JACCARD and not (encoding == genome.PERMUTATION and directed(problem or {}))
    if jaccard and representatives:
        coordinates, figures = _jaccard(adapter, representatives)
        return JaccardAttractorLayout(
            method="jaccard_mds",
            x_axis="MDS 1",
            y_axis="MDS 2",
            original_dimension=dimension,
            normalisation=normalisation,
            stress=figures.stress_2d,
            neighbours=figures.neighbours_2d,
        ), coordinates

    coordinates, variance = _project(_feature_matrix(adapter, representatives), seed)
    return PcaAttractorLayout(
        method="pca",
        x_axis="PCA 1",
        y_axis="PCA 2",
        original_dimension=dimension,
        normalisation=normalisation,
        variance_kept=variance,
    ), coordinates
