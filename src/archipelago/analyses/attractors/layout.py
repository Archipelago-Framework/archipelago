from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from ...config import LAYOUT_BY_METRIC
from ...encoding import genome
from ...encoding.features import Adapter, Metric, RealVectorAdapter, build_adapter
from ...models import AttractorLayout
from ...search.layout import fit
from .locations import CONTINUOUS, Representative, expected_dimension


def _feature_matrix(adapter: Adapter, representatives: Sequence[Representative]) -> np.ndarray:
    features = [adapter.encode(rep.location)[0] for rep in representatives]
    width = max((feature.size for feature in features), default=0)
    matrix = np.zeros((len(features), width), dtype=np.float64)
    for i, feature in enumerate(features):
        matrix[i, : feature.size] = feature
    return matrix


def _project(matrix: np.ndarray, metric: Metric, seed: int) -> tuple[list[tuple[float, float]], float | None]:
    if not np.isfinite(matrix).all():
        raise ValueError("Attractor layout requires finite features")
    if len(matrix) < 2 or np.all(matrix == matrix[0]):
        return [(0.0, 0.0)] * len(matrix), None

    projection, coordinates = fit(matrix, metric, seed)
    if not np.isfinite(coordinates).all():
        raise ValueError("Attractor projection returned non-finite coordinates")
    span = projection.span[:2]
    flat = span <= np.max(span) * np.finfo(np.float64).eps
    xy = coordinates[:, :2] * np.where(flat, 0.0, span / np.max(span))
    return [(float(x), float(y)) for x, y in xy], projection.variance_kept_2d


def build_layout(
    representatives: Sequence[Representative], encoding: str, params: dict[str, Any], seed: int
) -> tuple[AttractorLayout, list[tuple[float, float]]]:
    """Fit once over all representatives and return positions in representative order."""
    dimension = expected_dimension(encoding, params)
    if dimension is None and encoding != genome.EXPRESSION_TREE:
        dimensions = {len(rep.location) for rep in representatives}
        if len(dimensions) == 1:
            (dimension,) = dimensions

    continuous = encoding in CONTINUOUS
    if continuous and dimension is None:
        return AttractorLayout(
            method="none",
            x_axis="x",
            y_axis="y",
            representation=encoding,
            original_dimension=None,
            feature_metric=None,
            normalisation="none",
            variance_kept=None,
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
            variance_kept=None,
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

    method = LAYOUT_BY_METRIC[adapter.metric.value]
    coordinates, variance = _project(_feature_matrix(adapter, representatives), adapter.metric, seed)
    return AttractorLayout(
        method=method,
        x_axis=f"{method.upper()} 1",
        y_axis=f"{method.upper()} 2",
        representation=encoding,
        original_dimension=dimension,
        feature_metric=adapter.metric.value,
        normalisation=normalisation,
        variance_kept=variance,
        seed=seed,
    ), coordinates
