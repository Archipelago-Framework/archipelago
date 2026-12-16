import numpy as np
import pytest
from conftest import SyntheticRun, make_run
from scipy.spatial.distance import cdist

from archipelago import ClusterStream, Result, cluster_run
from archipelago.encoding.features import PermutationAdapter
from archipelago.graph import tsp
from archipelago.graph.state import GraphState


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


@pytest.mark.parametrize("stream", [False, True])
def test_tsp_layout_is_final_only_with_one_position_per_visible_node(stream: bool) -> None:
    run = tours()
    config = {"birch": True}
    if stream:
        worker = ClusterStream(config)
        update = worker.cluster(run.rows, run.events)
        assert "jaccard_mds" not in update.model_dump_json()
        result = worker.finish()
    else:
        result = cluster_run(run.rows, run.events, config)

    layout = result.jaccard_mds
    assert layout is not None
    xy = np.column_stack((layout.x, layout.y))
    assert xy.shape == (len(result.graph.nodes.id), 2)
    assert np.isfinite(xy).all() and np.abs(xy).max() == pytest.approx(1)
    assert Result.model_validate_json(result.model_dump_json()).jaccard_mds == layout
    assert Result.model_validate(result.model_dump(exclude={"jaccard_mds"})).jaccard_mds is None


def test_non_tsp_runs_keep_the_original_layout() -> None:
    run = make_run(per_island=40, islands=2)
    assert cluster_run(run.rows, run.events, {"birch": True}).jaccard_mds is None
    other = tours()
    next(event for event in other.events if event["type"] == "run_start")["benchmark"] = "scheduling"
    assert cluster_run(other.rows, other.events, {"birch": True}).jaccard_mds is None


def test_jaccard_includes_closing_road_and_ignores_orientation() -> None:
    encoder = PermutationAdapter(5, 0)
    sets = [encoder.encode(tour)[1] for tour in ([0, 1, 2, 3, 4], [2, 1, 0, 4, 3], [0, 1, 3, 2, 4])]
    np.testing.assert_allclose(tsp._distances(sets), [[0, 0, 4 / 7], [0, 0, 4 / 7], [4 / 7, 4 / 7, 0]])


def test_smacof_reduces_stress_from_the_classical_start(monkeypatch: pytest.MonkeyPatch) -> None:
    encoder = PermutationAdapter(10, 0)
    rng = np.random.default_rng(45)
    distances = tsp._distances([encoder.encode(rng.permutation(10))[1] for _ in range(16)])
    refined = tsp._embed(distances)
    monkeypatch.setattr(tsp, "MAX_STEPS", 0)
    initial = tsp._embed(distances)
    assert np.linalg.norm(cdist(refined, refined) - distances) < np.linalg.norm(cdist(initial, initial) - distances)


def test_gaps_and_usable_rows_follow_the_graph_order() -> None:
    state = GraphState(False, False, rows=6, nodes=4, row_node=np.array([0, 2, 1, 2, 3, 2]), visits=np.array([1, 1, 3, 1]))
    matrix = np.array([[9], [10], [99], [5], [4], [4]])
    assert tsp._representatives(state, [0, 2, 3], matrix) == [0, 3, 4]
    # In batch mode, unusable feature rows have no corresponding graph row.
    with_gap = np.insert(matrix, 1, 0, axis=0)
    assert tsp._representatives(state, [0, 2, 3], with_gap, np.array([0, 2, 3, 4, 5, 6])) == [0, 4, 5]


def test_optional_fit_does_not_change_the_graph_or_fail_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    run = tours()
    expected = cluster_run(run.rows, run.events, {"birch": True})
    assert expected.jaccard_mds is not None

    def failed(*args, **kwargs):
        raise np.linalg.LinAlgError("test failure")

    monkeypatch.setattr(tsp, "eigh", failed)
    actual = cluster_run(run.rows, run.events, {"birch": True})
    assert actual.graph == expected.graph
    assert actual.jaccard_mds is None


def test_large_and_identical_graphs_skip_the_solve(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected(*args):
        pytest.fail("unexpected eigensolve")

    monkeypatch.setattr(tsp, "_embed", unexpected)
    run = tours()
    with monkeypatch.context() as context:
        context.setattr(tsp, "MAX_NODES", 2)
        assert cluster_run(run.rows, run.events, {"birch": True}).jaccard_mds is None
    for row in run.rows:
        row.update(genome_repr=list(range(8)), genome_hash="same")
    result = cluster_run(run.rows, run.events, {"birch": True})
    assert len(result.graph.nodes.id) == 3
    assert result.jaccard_mds is None
