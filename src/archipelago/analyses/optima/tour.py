from functools import lru_cache
from math import isclose

import numpy as np

from ... import kernels
from ...encoding.features import DECODE_ERRORS
from ...encoding.genome import PERMUTATION, decode
from ...records import Evaluation
from .problems import STARTS, Problem


# The same cycle written one way: starting at city 0, in the direction whose second city is smaller.
def canonical(tour: tuple[int, ...]) -> tuple[int, ...]:
    start = tour.index(0)
    forward = tour[start:] + tour[:start]
    return min(forward, (0, *reversed(forward[1:])))


def tour_problem(definition: dict) -> Problem | None:
    try:
        distances = np.asarray(definition["distances"], dtype=np.float64)
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    if distances.ndim != 2 or distances.shape[0] < 4 or distances.shape[0] != distances.shape[1]:
        return None
    if not np.isfinite(distances).all() or (distances < 0).any() or not np.array_equal(distances, distances.T):
        return None
    # The Rust kernel misreads arrays whose rows aren't laid out in whole float64 steps.
    distances = np.require(distances, requirements=["C", "A"])
    n = len(distances)
    native_climb = getattr(kernels.native, "tour_climb", None)
    if native_climb is None:
        invalid_moves = np.tri(n, k=1, dtype=bool)
        # The first and last tour edges share a city.
        invalid_moves[0, -1] = True
    # A gain under 1e-15 of the edges it removes can be pure rounding error, and taking those can loop the climb forever.
    # With smaller distances than this, the 1e-9 cutoff in best_move already rules them out.
    large = distances.max() > 1e5

    def score(tour: tuple[int, ...]) -> float:
        vector = np.asarray(tour)
        return float(distances[vector, np.roll(vector, -1)].sum())

    # The best 2-opt move on a closed tour, or None at a local optimum.
    def best_move(closed: np.ndarray) -> tuple[int, int] | None:
        # Reorder the distance matrix along the tour once, so two overlapping views give every replacement edge.
        ordered = distances[:, closed][closed]
        old_edges = np.diag(ordered[:-1, 1:])
        gains = old_edges[:, None] + old_edges[None, :]
        smallest = 1e-15 * gains if large else None
        gains -= ordered[:-1, :-1]
        gains -= ordered[1:, 1:]
        gains[invalid_moves] = -np.inf
        if large:
            gains[~(gains > smallest)] = -np.inf
        best = int(gains.argmax())
        return divmod(best, n) if gains.flat[best] > 1e-9 else None

    @lru_cache(maxsize=4096)
    def climb(tour: tuple[int, ...]) -> tuple[int, ...]:
        if native_climb is not None:
            return tuple(native_climb(distances, tour))
        closed = np.asarray((*tour, tour[0]))
        while (move := best_move(closed)) is not None:
            a, b = move
            section = closed[a + 1 : b + 1]
            section[:] = section[::-1]
            if closed[0] != 0:
                closed = np.asarray((*canonical(tuple(closed[:-1].tolist())), 0))
            elif closed[1] > closed[-2]:
                closed = closed[::-1]
        return tuple(closed[:-1].tolist())

    def perturb(tour: tuple[int, ...], rng: np.random.Generator) -> tuple[int, ...]:
        if n < 8:
            # A double bridge needs two cities per segment, so small tours get two swaps instead.
            a, b, c, d = rng.choice(n, 4, replace=False)
            kicked = list(tour)
            kicked[a], kicked[b] = kicked[b], kicked[a]
            kicked[c], kicked[d] = kicked[d], kicked[c]
            return canonical(tuple(kicked))
        a, b, c, d = sorted(rng.choice(n, 4, replace=False))
        while min(b - a, c - b, d - c, n + a - d) < 2:
            a, b, c, d = sorted(rng.choice(n, 4, replace=False))
        # The double bridge: segments A, B, C, D reconnect as A, D, C, B.
        return canonical(tour[a:b] + tour[d:] + tour[:a] + tour[c:d] + tour[b:c])

    def nearest_neighbour(first: int) -> tuple[int, ...]:
        unvisited = set(range(n)) - {first}
        tour = [first]
        while unvisited:
            city = min(unvisited, key=lambda city: (distances[tour[-1], city], city))
            unvisited.remove(city)
            tour.append(city)
        return canonical(tuple(tour))

    # Odd chains start from a nearest-neighbour tour, even ones from a random tour.
    def start(rng: np.random.Generator, chain: int) -> tuple[int, ...]:
        if chain % 2:
            return nearest_neighbour(int(rng.integers(n)))
        return canonical(tuple(map(int, rng.permutation(n))))

    def locate(row: Evaluation) -> tuple[int, ...] | None:
        if row.genome_encoding != PERMUTATION:
            return None
        try:
            tour = tuple(decode(row.genome_repr, row.genome_repr_mode, row.genome_encoding))
        except DECODE_ERRORS:
            return None
        if len(tour) != n or any(type(city) is not int for city in tour) or set(tour) != set(range(n)):
            return None
        tour = canonical(tour)
        if not isclose(score(tour), row.fitness, rel_tol=1e-9, abs_tol=1e-9):
            return None
        return climb(tour)

    method = "Double bridge + best-improvement 2-opt" if n >= 8 else "Two swaps + best-improvement 2-opt"
    return Problem("TSP", method, False, STARTS, start, perturb, climb, score, lambda tour: "-".join(map(str, tour)), locate)
