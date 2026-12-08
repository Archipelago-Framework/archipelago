import json

import numpy as np
import pytest
from conftest import attractor_history, match_attractor_locations

from archipelago.encoding.features import Metric
from archipelago.explainability.attractors import layout
from archipelago.graph.layout import fit


def _representatives(encoding, genomes, params):
    rows = [attractor_history(1, island=i)[0]._replace(genome_encoding=encoding, genome_repr=value) for i, value in enumerate(genomes)]
    representatives, _ = match_attractor_locations(*rows, params=params, epsilon=1e-5)
    return representatives


@pytest.mark.parametrize(
    ("encoding", "genomes", "coords", "y_axis"),
    [
        ("real_vector", [[-3.0], [12.0]], [(-3.0, 0.0), (12.0, 0.0)], "0"),
        ("real_vector_velocity", [{"x": [-3.0, 7.0], "v": [0, 0]}, {"x": [12.0, 10.0], "v": [8, 9]}], [(-3.0, 7.0), (12.0, 10.0)], "x2"),
    ],
)
def test_original_axes_keep_positions_in_benchmark_units(encoding, genomes, coords, y_axis) -> None:
    dimension = 1 if y_axis == "0" else 2
    params = {"dimension": dimension, "lower": -50.0, "upper": 50.0}
    representatives = _representatives(encoding, genomes, params)
    info, positions = layout.build_layout(representatives, encoding, params, seed=0)

    assert positions == coords
    assert (info.method, info.x_axis, info.y_axis, info.original_dimension) == ("original", "x1", y_axis, dimension)
    assert (info.normalisation, info.representation) == ("raw-units", encoding)
    assert info.variance_kept is None


def test_high_dimensional_layout_fits_bounded_positions_once_with_pca_at_uniform_scale(monkeypatch: pytest.MonkeyPatch) -> None:
    params = {"dimension": 4, "lower": -5.0, "upper": 5.0}
    points = np.array([[-5, -3, 0, 4], [0, 5, 5, 5], [5, 0, -5, -3], [2, 1, 0, -2]], dtype=float)
    genomes = [{"x": point, "sigma": [i + 1]} for i, point in enumerate(points.tolist())]
    representatives = _representatives("real_vector_sigma", genomes, params)
    calls = []

    def observed_fit(matrix, metric, seed, *, method=None):
        calls.append((matrix.copy(), metric, seed, method))
        return fit(matrix, metric, seed, method=method)

    monkeypatch.setattr(layout, "fit", observed_fit)
    info, positions = layout.build_layout(representatives, "real_vector_sigma", params, seed=5)

    [(features, metric, seed, method)] = calls
    assert (metric, seed, method) == (Metric.L2, 5, None)
    assert np.array_equal(features, (points + 5) / 10)
    # Both axes are scaled by the wider one's span, so the narrower axis keeps its share of the width.
    projection, expected = fit(features, metric, seed)
    span = projection.span[:2]
    assert np.allclose(positions, expected[:, :2] * span / span.max())
    assert (info.method, info.x_axis, info.y_axis) == ("pca", "PCA 1", "PCA 2")
    assert (info.original_dimension, info.normalisation, info.seed) == (4, "benchmark-bounds", 5)
    assert info.variance_kept == projection.variance_kept_2d
    assert layout.build_layout(representatives, "real_vector_sigma", params, seed=5) == (info, positions)


@pytest.mark.parametrize(
    ("encoding", "genomes", "method", "metric", "dimension"),
    [
        ("bitstring", [[0, 1, 1], [1, 1, 0]], "pca", "hamming", 3),
        ("permutation", [[0, 1, 2, 3], [0, 2, 1, 3]], "mds", "jaccard", 4),
        ("expression_tree", ["add(x,1)", "mul(x,2)"], "mds", "jaccard", None),
    ],
)
def test_discrete_layout_uses_the_existing_representation_feature_metric(encoding, genomes, method, metric, dimension) -> None:
    representatives = _representatives(encoding, genomes, {})
    info, positions = layout.build_layout(representatives, encoding, {}, seed=17)
    assert len(positions) == 2 and positions[0] != positions[1]
    assert np.isfinite(positions).all()
    assert (info.method, info.feature_metric, info.original_dimension, info.representation) == (method, metric, dimension, encoding)
    assert info.normalisation == "feature-adapter"


def test_projected_empty_single_and_identical_features_have_finite_layouts(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_fit(*args, **kwargs):
        pytest.fail("A layout without feature variation should skip the projection fit")

    monkeypatch.setattr(layout, "fit", unexpected_fit)
    info, positions = layout.build_layout([], "real_vector", {"dimension": 3}, seed=0)
    assert (info.method, info.original_dimension, info.normalisation, positions) == ("pca", 3, "raw-units", [])
    assert layout.build_layout([], "real_vector", {}, seed=0)[0].method == "none"

    representatives = _representatives("real_vector", [[1.0, 2.0, 3.0]], {})
    single, one = layout.build_layout(representatives, "real_vector", {}, seed=0)
    assert (single.method, single.representation, single.original_dimension, one) == ("pca", "real_vector", 3, [(0.0, 0.0)])

    # A rotated tour has a distinct decoded location and the same undirected edge features.
    representatives = _representatives("permutation", [[0, 1, 2, 3], [1, 2, 3, 0]], {})
    degenerate, two = layout.build_layout(representatives, "permutation", {}, seed=0)
    assert len(representatives) == 2
    assert two == [(0.0, 0.0), (0.0, 0.0)]
    for metadata in (info, single, degenerate):
        json.dumps(metadata.model_dump(), allow_nan=False)


def test_rank_one_projection_does_not_scale_roundoff_into_a_second_axis() -> None:
    representatives = _representatives("real_vector", [[-1.0, 0.0, 2.0], [1.0, 4.0, -6.0]], {})
    _, positions = layout.build_layout(representatives, "real_vector", {}, seed=0)
    assert {x for x, _ in positions} == {-1.0, 1.0}
    assert [y for _, y in positions] == [0.0, 0.0]
