from collections import Counter

import numpy as np
import pytest

from archipelago.escape_lon import TRIALS_PER_SOURCE, build_escape_lon, escape_operator
from archipelago.landscape import TourLandscape, canonical
from archipelago.models import IslandLon, LonNode


def test_escape_lon_requires_a_reproducible_improving_probe():
    # Points 0–2 are local optima under the fixture rule; point 3 descends to 1.
    values = [8.0, 3.0, 9.0, 11.0]
    operator = escape_operator(
        "Fixture perturbation",
        lambda identifier, _: int(identifier),
        lambda _source, rng: int(rng.integers(4)),
        lambda point: 1 if point == 3 else point,
        str,
        values.__getitem__,
    )
    graph = IslandLon(
        method="Recorded moves",
        nodes=[
            LonNode(id="0", fitness=8, x=0, y=0, strength=1, category="observed"),
            LonNode(id="3", fitness=11, x=0, y=0, strength=0, category="observed"),
        ],
        edges=[("3", "0", 1)],
        recorded_copies=0,
        projected_copies=0,
        same_basin_copies=0,
        migration_edges=[],
    )
    escape = build_escape_lon(graph, operator, False, None)
    assert escape == build_escape_lon(graph.model_copy(update={"nodes": list(reversed(graph.nodes))}), operator, False, None)
    assert escape is not None and escape.tested_sources == ["0"]
    origin, destinations = operator.sample("0", None, TRIALS_PER_SOURCE)
    assert origin.fitness == 8
    outcomes = Counter(basin.id for basin in destinations)
    assert escape.edges == [("0", "1", outcomes["1"])]
    assert escape.returned_to_source == outcomes["0"]
    assert escape.non_improving == outcomes["2"]
    assert next(node for node in escape.nodes if node.id == "1").category == "untested"
    assert sum(outcomes.values()) == TRIALS_PER_SOURCE


@pytest.mark.parametrize("n", [8, 14, 52])
def test_double_bridge_replaces_exactly_four_tour_edges(n):
    landscape = TourLandscape(np.zeros((n, n)))
    tour = tuple(range(n))
    rng = np.random.default_rng(93)

    def edges(point):
        return {frozenset((a, b)) for a, b in zip(point, point[1:] + point[:1], strict=True)}

    for _ in range(25):
        perturbed = landscape.perturb(tour, rng)
        assert sorted(perturbed) == list(tour)
        assert len(edges(tour) - edges(perturbed)) == len(edges(perturbed) - edges(tour)) == 4


@pytest.mark.parametrize(("n", "scale"), [(4, 1.0), (10, 1e-11), (52, 0.125), (100, 1.0)])
def test_tsp_climb_matches_exhaustive_best_improvement(n, scale):
    rng = np.random.default_rng(93)
    distances = np.triu(rng.integers(1, 200, (n, n)), k=1).astype(float)
    distances = (distances + distances.T) * scale
    landscape = TourLandscape(distances)

    def exhaustive_move(tour):
        best_gain, best = 1e-9, None
        for a in range(n - 2):
            for b in range(a + 2, n):
                if a == 0 and b == n - 1:
                    continue
                u, v = tour[a], tour[a + 1]
                x, y = tour[b], tour[(b + 1) % n]
                gain = distances[u, v] + distances[x, y] - distances[u, x] - distances[v, y]
                if gain > best_gain:
                    best_gain, best = gain, (a, b)
        return best

    for _ in range(4):
        start = tuple(rng.permutation(n).tolist())
        expected = start
        while (choice := exhaustive_move(expected)) is not None:
            a, b = choice
            expected = canonical((*expected[: a + 1], *reversed(expected[a + 1 : b + 1]), *expected[b + 1 :]))
        assert landscape.climb(start) == expected
        assert landscape.check(start) == (landscape.score(start), exhaustive_move(start) is None)


def test_tsp_best_move_keeps_first_of_equal_gains():
    distances = np.array([[0, 5, 1, 5], [5, 0, 5, 1], [1, 5, 0, 5], [5, 1, 5, 0]], dtype=float)
    landscape = TourLandscape(distances)
    assert landscape._move(np.array([0, 1, 2, 3, 0])) == (0, 2)
