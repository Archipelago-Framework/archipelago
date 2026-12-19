from __future__ import annotations

import numpy as np
import pytest
from conftest import SyntheticRun, apply_delta, make_run, new_view
from scipy.spatial.distance import cdist

from archipelago import ClusterStream, Result, cluster_run
from archipelago.encoding.features import PermutationAdapter
from archipelago.search import layout
from archipelago.search.layout import fit, transform
from archipelago.search.state import GraphState


def matrix(rows: int, columns: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(size=(rows, columns)) * np.array([3.0, 2.0, 1.0, 0.5, 0.2, 0.1][:columns])


def test_transform_reproduces_fit_and_stays_in_unit_cube() -> None:
    m = matrix(60, 5, seed=1)
    projection, coords = fit(m, seed=0)
    assert np.allclose(transform(projection, m), coords, atol=1e-12)
    # One factor for every axis: the widest spans exactly -1..1 and the others keep their proportions.
    raw = projection.raw(m)
    assert np.allclose(np.ptp(coords, axis=0), np.ptp(raw, axis=0) * 2 / np.ptp(raw, axis=0).max())
    assert np.isclose(np.ptp(coords, axis=0).max(), 2.0)
    # Rows far outside the fitted range are clipped.
    far = transform(projection, m[:3] * 100.0)
    assert far.min() >= -1.0 and far.max() <= 1.0 and np.abs(far).max() == 1.0


def tours() -> SyntheticRun:
    run = make_run(per_island=50, islands=3)
    rng = np.random.default_rng(34)
    for event in run.events:
        if event["type"] == "run_start":
            event["benchmark"] = "tsp"
        if event["type"] == "island_start":
            event.update(genome_encoding="permutation", benchmark_params={"num_cities": 8})
    for row in run.rows:
        tour = rng.permutation(8).tolist()
        row.update(genome_encoding="permutation", genome_repr=tour, genome_hash=str(tour))
    return run


def test_tsp_layout_uses_three_axes_in_node_order() -> None:
    run = tours()
    result = cluster_run(run.rows, run.events, {"birch": True})
    positions = result.search.layout.jaccard_mds
    assert positions is not None
    xyz = np.column_stack((positions.x, positions.y, positions.z))
    assert xyz.shape == (len(result.search.graph.nodes.id), 3)
    assert np.isfinite(xyz).all() and np.abs(xyz).max() == pytest.approx(1)
    assert np.ptp(xyz[:, 2]) > 0
    assert "jaccard_mds" not in result.search.model_dump()
    assert Result.model_validate_json(result.model_dump_json()).search.layout.jaccard_mds == positions
    legacy = result.model_dump(exclude={"search": {"layout": {"jaccard_mds"}}})
    assert Result.model_validate(legacy).search.layout.jaccard_mds is None


def test_live_tsp_positions_cover_every_update_and_match_the_final_layout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("archipelago.stream.WARMUP_ROWS", 40)
    run = tours()
    worker = ClusterStream({"birch": True})
    view = new_view()
    assert worker.cluster(run.rows[:10], run.start).search.layout is None
    for rows, events in [(run.rows[10:60], []), (run.rows[60:90], []), (run.rows[90:], run.end)]:
        update = worker.cluster(rows, events)
        apply_delta(view, update.search.graph)
        assert update.search.layout is not None
        positions = update.search.layout.jaccard_mds
        assert positions is not None
        assert len(positions.x) == len(positions.y) == len(positions.z) == len(view.nodes)
    final = worker.finish().search
    assert sorted(view.nodes) == final.graph.nodes.id
    assert final.layout.jaccard_mds == positions
    replay = ClusterStream({"birch": True})
    replay.cluster(run.rows, run.events)
    assert replay.finish().search.layout.jaccard_mds == positions


def test_non_tsp_runs_keep_the_original_layout() -> None:
    run = make_run(per_island=40, islands=2)
    assert cluster_run(run.rows, run.events, {"birch": True}).search.layout.jaccard_mds is None
    other = tours()
    next(event for event in other.events if event["type"] == "run_start")["benchmark"] = "scheduling"
    assert cluster_run(other.rows, other.events, {"birch": True}).search.layout.jaccard_mds is None


def test_directed_tours_do_not_get_an_undirected_map() -> None:
    run = tours()
    start = next(event for event in run.events if event["type"] == "run_start")
    distances = np.ones((8, 8)) - np.eye(8)
    start["datasets"]["problem"] = {"type": "tsp", "distances": distances.tolist()}
    assert cluster_run(run.rows, run.events, {"birch": True}).search.layout.jaccard_mds is not None
    start["datasets"]["problem"]["distances"][0][1] = 2
    assert cluster_run(run.rows, run.events, {"birch": True}).search.layout.jaccard_mds is None


def test_jaccard_includes_closing_road_and_ignores_orientation() -> None:
    encoder = PermutationAdapter(5, 0)
    sets = [encoder.encode(tour)[1] for tour in ([0, 1, 2, 3, 4], [2, 1, 0, 4, 3], [0, 1, 3, 2, 4])]
    np.testing.assert_allclose(layout._jaccard_distances(sets), [[0, 0, 4 / 7], [0, 0, 4 / 7], [4 / 7, 4 / 7, 0]])


def test_smacof_reduces_stress_from_the_classical_start(monkeypatch: pytest.MonkeyPatch) -> None:
    encoder = PermutationAdapter(10, 0)
    rng = np.random.default_rng(45)
    distances = layout._jaccard_distances([encoder.encode(rng.permutation(10))[1] for _ in range(16)])
    refined = layout._jaccard_embedding(distances)
    monkeypatch.setattr(layout, "SMACOF_STEPS", 0)
    initial = layout._jaccard_embedding(distances)
    assert np.linalg.norm(cdist(refined, refined) - distances) < np.linalg.norm(cdist(initial, initial) - distances)


def test_gaps_and_usable_rows_follow_the_graph_order() -> None:
    state = GraphState(False, False, rows=6, nodes=4, row_node=np.array([0, 2, 1, 2, 3, 2]), visits=np.array([1, 1, 3, 1]))
    matrix = np.array([[9], [10], [99], [5], [4], [4]])
    assert layout._representatives(state, [0, 2, 3], matrix) == [0, 3, 4]
    # In batch mode, unusable feature rows have no corresponding graph row.
    with_gap = np.insert(matrix, 1, 0, axis=0)
    assert layout._representatives(state, [0, 2, 3], with_gap, np.array([0, 2, 3, 4, 5, 6])) == [0, 4, 5]


def test_optional_fit_does_not_change_the_graph_or_fail_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    run = tours()
    expected = cluster_run(run.rows, run.events, {"birch": True})
    assert expected.search.layout.jaccard_mds is not None

    def failed(*args, **kwargs):
        raise np.linalg.LinAlgError("test failure")

    monkeypatch.setattr(layout, "eigh", failed)
    actual = cluster_run(run.rows, run.events, {"birch": True})
    assert actual.search.graph == expected.search.graph
    assert actual.search.layout.jaccard_mds is None


def test_large_and_identical_graphs_skip_the_solve(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected(*args):
        pytest.fail("unexpected eigensolve")

    monkeypatch.setattr(layout, "_jaccard_embedding", unexpected)
    run = tours()
    with monkeypatch.context() as context:
        context.setattr(layout, "JACCARD_MAX_NODES", 2)
        assert cluster_run(run.rows, run.events, {"birch": True}).search.layout.jaccard_mds is None
    for row in run.rows:
        row.update(genome_repr=list(range(8)), genome_hash="same")
    result = cluster_run(run.rows, run.events, {"birch": True})
    assert len(result.search.graph.nodes.id) == 3
    assert result.search.layout.jaccard_mds is None
