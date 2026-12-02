from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np

from ...config import LAYOUT_BY_METRIC
from ...encoding import genome
from ...encoding.features import Adapter, Metric, RealVectorAdapter, build_adapter
from ...graph.layout import fit
from ...models import AttractorLayout
from .locations import CONTINUOUS, Representative, expected_dimension


def _feature_matrix(adapter: Adapter, representatives: Sequence[Representative]) -> np.ndarray:
    features = [adapter.encode(rep.location)[0] for rep in representatives]
    width = max((feature.size for feature in features), default=0)
    matrix = np.zeros((len(features), width), dtype=np.float64)
    for i, feature in enumerate(features):
        matrix[i, : feature.size] = feature
    return matrix


def _project(matrix: np.ndarray, metric: Metric, seed: int, method: Literal["mds"] | None) -> list[tuple[float, float]]:
    if not np.isfinite(matrix).all():
        raise ValueError("Attractor layout requires finite features")
    if len(matrix) < 2 or np.all(matrix == matrix[0]):
        return [(0.0, 0.0)] * len(matrix)

    projection, coordinates = fit(matrix, metric, seed, method=method)
    if not np.isfinite(coordinates).all():
        raise ValueError("Attractor projection returned non-finite coordinates")
    # A rank-deficient fit can leave round-off on an otherwise flat axis. Do not scale that noise to the plot width.
    span = projection.span[:2]
    flat = span <= np.max(span) * np.finfo(np.float64).eps
    xy = np.where(flat, 0.0, coordinates[:, :2])
    return [(float(x), float(y)) for x, y in xy]


def build_layout(
    representatives: Sequence[Representative], encoding: str | None, params: dict[str, Any], seed: int
) -> tuple[AttractorLayout, list[tuple[float, float]]]:
    """Fit once over all representatives and return positions in representative order."""
    if encoding is None and representatives:
        encoding = representatives[0].encoding
    dimension = expected_dimension(encoding, params)
    if dimension is None and encoding != genome.EXPRESSION_TREE:
        dimensions = {len(rep.location) for rep in representatives}
        if len(dimensions) == 1:
            (dimension,) = dimensions

    continuous = encoding in CONTINUOUS
    if encoding is None or (continuous and dimension is None):
        return AttractorLayout(
            method="none",
            x_axis="x",
            y_axis="y",
            representation=encoding,
            original_dimension=None,
            feature_metric=None,
            normalisation="none",
            coordinate_scaling="none",
            seed=seed,
        ), []

    if continuous and dimension in (1, 2):
        coordinates = [(float(rep.location[0]), float(rep.location[1]) if dimension == 2 else 0.0) for rep in representatives]
        return AttractorLayout(
            method="original",
            x_axis="x1",
            y_axis="x2" if dimension == 2 else "0",
            representation=encoding,
            original_dimension=dimension,
            feature_metric="l2",
            normalisation="raw-units",
            coordinate_scaling="none",
            seed=seed,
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

    override = "mds" if continuous else None
    method = override or LAYOUT_BY_METRIC[adapter.metric.value]
    coordinates = _project(_feature_matrix(adapter, representatives), adapter.metric, seed, override)
    return AttractorLayout(
        method=method,
        x_axis=f"{method.upper()} 1",
        y_axis=f"{method.upper()} 2",
        representation=encoding,
        original_dimension=dimension,
        feature_metric=adapter.metric.value,
        normalisation=normalisation,
        coordinate_scaling="axis-min-max",
        seed=seed,
    ), coordinates
