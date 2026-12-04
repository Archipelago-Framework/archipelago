import numpy as np
import pytest

from archipelago.landscape import TourLandscape, canonical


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
