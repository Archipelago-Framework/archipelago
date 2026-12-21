from __future__ import annotations

import numpy as np
import pytest
from conftest import SyntheticRun, apply_delta, make_run, new_view

from archipelago import ClusterStream, cluster_run
from archipelago.encoding.features import PermutationAdapter
from archipelago.search import mds
from archipelago.search.layout import fit, transform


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


def trees() -> SyntheticRun:
    run = make_run(per_island=50, islands=3)
    rng = np.random.default_rng(35)
    leaves = ["x", "1", "2", "3"]
    for event in run.events:
        if event["type"] == "island_start":
            event.update(genome_encoding="expression_tree", benchmark_params={})
    for row in run.rows:
        a, b, c = rng.choice(leaves, 3)
        tree = f"{rng.choice(['add', 'mul', 'sub'])}({a},{rng.choice(['add', 'mul'])}({b},{c}))"
        row.update(genome_encoding="expression_tree", genome_repr=tree, genome_hash=tree)
    return run


@pytest.mark.parametrize("make", [tours, trees])
def test_tours_and_trees_get_the_jaccard_map_in_both_modes(make, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("archipelago.stream.WARMUP_ROWS", 40)
    run = make()
    stream = ClusterStream({"birch": True})
    stream.cluster(run.rows, run.events)
    for result in (cluster_run(run.rows, run.events, {"birch": True}), stream.finish()):
        info = result.search.layout
        assert info.method == "jaccard_mds"
        assert 0 <= info.stress_2d <= 1 and 0 <= info.stress_3d <= 1
        nodes_shown = len(result.search.graph.nodes.id)
        assert (info.neighbours_2d is None) == (nodes_shown <= 11)
        nodes = result.search.graph.nodes
        xyz = np.column_stack((nodes.x, nodes.y, nodes.z))
        assert np.isfinite(xyz).all() and np.abs(xyz).max() <= 1 + 1e-9
    vectors = make_run(per_island=40, islands=2)
    assert cluster_run(vectors.rows, vectors.events, {"birch": True}).search.layout.method == "pca"


def test_directed_tours_keep_pca() -> None:
    run = tours()
    start = next(event for event in run.events if event["type"] == "run_start")
    distances = np.ones((8, 8)) - np.eye(8)
    start["datasets"]["problem"] = {"type": "tsp", "distances": distances.tolist()}
    assert cluster_run(run.rows, run.events, {"birch": True}).search.layout.method == "jaccard_mds"
    start["datasets"]["problem"]["distances"][0][1] = 2
    assert cluster_run(run.rows, run.events, {"birch": True}).search.layout.method == "pca"


def test_live_clusters_only_move_at_refits_and_the_final_map_ignores_chunking(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("archipelago.stream.WARMUP_ROWS", 20)
    run = tours()
    stream = ClusterStream({"birch": True})
    view = new_view()
    stream.cluster(run.rows[:5], run.start)
    for i in range(5, len(run.rows), 7):
        update = stream.cluster(run.rows[i : i + 7], run.end if i + 7 >= len(run.rows) else [])
        graph = update.search.graph
        if update.search.layout is None:
            assert graph.positions is None
            changed = graph.updated_nodes
            # A node's position is the mean of its rows' coordinates, so only rounding can change it.
            for k, node in enumerate(changed.id):
                now = [changed.x[k], changed.y[k], changed.z[k]]
                assert now == pytest.approx([view.nodes[node][axis] for axis in ("x", "y", "z")], abs=1e-12)
        apply_delta(view, graph)
    final = stream.finish().search
    whole = ClusterStream({"birch": True})
    whole.cluster(run.rows, run.events)
    assert whole.finish().search.graph.nodes == final.graph.nodes


def test_jaccard_includes_closing_road_and_ignores_orientation() -> None:
    encoder = PermutationAdapter(5, 0)
    sets = [encoder.encode(tour)[1] for tour in ([0, 1, 2, 3, 4], [2, 1, 0, 4, 3], [0, 1, 3, 2, 4])]
    np.testing.assert_allclose(mds.jaccard(sets), [[0, 0, 4 / 7], [0, 0, 4 / 7], [4 / 7, 4 / 7, 0]])
    np.testing.assert_allclose(mds.jaccard(sets[:1], sets[1:]), [[0, 4 / 7]])


def random_tours(count: int, seed: int) -> list[np.ndarray]:
    encoder = PermutationAdapter(12, 0)
    rng = np.random.default_rng(seed)
    bases = [rng.permutation(12) for _ in range(6)]
    found = []
    for i in range(count):
        tour = bases[i % 6].copy()
        a, b = sorted(rng.choice(12, 2, replace=False))
        tour[a : b + 1] = tour[a : b + 1][::-1]
        found.append(encoder.encode(tour.tolist())[1])
    return found


def test_a_fitted_set_is_placed_where_the_fit_put_it_and_a_refit_stays_in_the_maps_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mds, "MDS_FIRST_FIT_STEPS", 2000)
    sets = random_tours(80, seed=3)
    fitted = mds.fit(sets)
    width = np.ptp(fitted.positions)
    assert np.abs(mds.place(fitted, sets[:10]) - fitted.positions[:10]).max() < 0.05 * width
    # A refit from a turned and mirrored copy of the map stays turned and mirrored.
    turn = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    previous = fitted.positions @ turn
    again = mds.fit(sets, previous=previous)
    assert np.median(np.linalg.norm(again.positions - previous, axis=1)) < 0.02 * width


def test_fits_above_the_limit_use_landmarks_and_tiny_fits_need_no_solve(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mds, "MDS_FULL_FIT", 30)
    monkeypatch.setattr(mds, "MDS_LANDMARKS", 20)
    sets = random_tours(90, seed=4)
    fitted = mds.fit(sets)
    assert len(fitted.anchors) == 20 and np.isfinite(fitted.positions).all()
    assert fitted.figures.stress_2d < 0.6

    def unexpected(*args):
        pytest.fail("unexpected eigensolve")

    monkeypatch.setattr(mds, "eigh", unexpected)
    same = mds.fit([sets[0]] * 4)
    assert np.array_equal(same.positions, np.zeros((4, 3)))
    two = mds.fit([sets[0], sets[1], sets[0]])
    assert two.positions[:, 0].tolist() == [-1.0, 1.0, -1.0]


def test_placement_depends_only_on_the_set() -> None:
    sets = random_tours(120, seed=5)
    fitted = mds.fit(sets[:80])
    together = mds.place(fitted, sets[80:])
    alone = np.vstack([mds.place(fitted, [s]) for s in sets[80:]])
    assert np.array_equal(together, alone)
    twice = mds.place(fitted, [sets[90], sets[90]])
    assert np.array_equal(twice[0], twice[1])
    assert np.array_equal(mds.place(fitted, fitted.anchors[:5]), fitted.anchor_positions[:5])


def test_figures_are_honest_for_collapsed_maps_ties_and_tiny_fits() -> None:
    d = 1 - np.eye(13)
    assert mds.figures(np.zeros((13, 3)), d).stress_2d == 1.0
    # With every distance tied, any 10 of the 12 others earn what a random pick would.
    assert mds.figures(np.random.default_rng(0).normal(size=(13, 3)), d).neighbours_2d == pytest.approx(10 / 12, abs=1e-6)
    assert mds.figures(np.random.default_rng(0).normal(size=(11, 3)), d[:11, :11]).neighbours_2d is None


def test_a_refit_with_every_landmark_still_shown_frees_some_for_other_clusters(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mds, "MDS_FULL_FIT", 30)
    monkeypatch.setattr(mds, "MDS_LANDMARKS", 20)
    sets = random_tours(90, seed=4)
    fitted = mds.fit(sets)
    landmarks = {anchor.tobytes() for anchor in fitted.anchors}
    keep = np.array([i for i, s in enumerate(sets) if s.tobytes() in landmarks])
    again = mds.fit(sets, previous=fitted.positions, keep=keep)
    kept = sum(anchor.tobytes() in landmarks for anchor in again.anchors)
    assert kept == int(mds.MDS_LANDMARK_KEEP * 20) and len(again.anchors) == 20


def test_a_warm_up_with_one_distinct_tour_still_grows_a_full_map(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("archipelago.stream.WARMUP_ROWS", 40)
    run = make_run(per_island=60, islands=3)
    rng = np.random.default_rng(7)
    families = [rng.permutation(20) for _ in range(8)]
    for event in run.events:
        if event["type"] == "island_start":
            event.update(genome_encoding="permutation", benchmark_params={"num_cities": 20})
    for i, row in enumerate(run.rows):
        tour = families[i % 8].copy()
        a, b = sorted(rng.choice(20, 2, replace=False))
        tour[a : b + 1] = tour[a : b + 1][::-1]
        # Every row up to and past warm-up is the same tour, so the first map is a single point.
        tour = (families[0] if i < 45 else tour).tolist()
        row.update(genome_encoding="permutation", genome_repr=tour, genome_hash=str(tour))
    stream = ClusterStream({"birch": True})
    stream.cluster(run.rows, run.events)
    nodes = stream.finish().search.graph.nodes
    xyz = np.column_stack((nodes.x, nodes.y, nodes.z))
    assert len(nodes.id) > 10 and (np.ptp(xyz, axis=0) > 0.1).all()
