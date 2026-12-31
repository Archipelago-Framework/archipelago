from math import cos, dist, isclose, pi, sin
from typing import Any

import numpy as np
import pytest

from archipelago.analyses.migration_outcomes import build_migration_outcomes
from archipelago.analyses.optima import build_optima
from archipelago.analyses.optima.tour import tour_problem
from archipelago.models import Optima, Unavailable
from archipelago.ordering import canonical_run

# Eight cities on a circle: the best tour walks the rim.
CITIES = [(cos(2 * pi * k / 8), sin(2 * pi * k / 8)) for k in range(8)]
DISTANCES = [[dist(a, b) for b in CITIES] for a in CITIES]
RIM = [0, 1, 2, 3, 4, 5, 6, 7]


def _length(tour: list[int]) -> float:
    return sum(DISTANCES[a][b] for a, b in zip(tour, tour[1:] + tour[:1], strict=True))


def _row(island: int, index: int, generation: int, name: str, fitness: float, genome: Any, encoding: str, parents: list[str]) -> dict[str, Any]:
    return {
        "island_id": island,
        "eval_index": index,
        "generation": generation,
        "seq": index,
        "t_wall": float(index),
        "individual_id": name,
        "parent_ids": parents,
        "fitness": fitness,
        "genome_encoding": encoding,
        "genome_hash": name,
        "genome_repr": genome,
        "genome_repr_mode": "full",
    }


def _tsp_run(scramble_offset: float = 0.0, problem: dict[str, Any] | None = None):
    scrambled = [0, 2, 4, 6, 1, 3, 5, 7]
    rows = [
        _row(0, 0, 0, "t0", _length(scrambled) + scramble_offset, scrambled, "permutation", []),
        _row(0, 1, 1, "t1", _length(RIM), RIM, "permutation", ["t0"]),
    ]
    events = [
        {
            "type": "run_start",
            "run_id": "tsp",
            "algorithm": "ga",
            "benchmark": "tsp",
            "datasets": {
                "maximising": False,
                "known_optimum": _length(RIM),
                "problem": problem or {"type": "tsp", "distances": DISTANCES},
            },
        },
        {"type": "island_start", "island_id": 0, "genome_encoding": "permutation"},
        *(
            {"type": "generation_end", "island_id": 0, "generation": g, "best_individual_id": row["individual_id"], "best_fitness": row["fitness"]}
            for g, row in enumerate(rows)
        ),
    ]
    return canonical_run(rows, events)


def test_lon_samples_the_tsp_reference_and_places_the_island_leaders_in_it() -> None:
    run = _tsp_run()
    lon = build_optima(run.meta, run.evaluations, run.meta.migrations)

    assert isinstance(lon, Optima)
    assert lon.problem == "TSP" and lon.target is not None and isclose(lon.target, _length(RIM))
    assert any(optimum.kind == "global" for optimum in lon.reference.optima)
    assert any(basin.is_global for basin in lon.paths.basins)
    [depth] = lon.depths
    assert depth.island == 0 and isclose(depth.fitness, _length(RIM))


def test_lon_is_unavailable_when_the_logged_scores_dont_match_the_instance() -> None:
    run = _tsp_run(scramble_offset=1.0)
    lon = build_optima(run.meta, run.evaluations, run.meta.migrations)

    assert isinstance(lon, Unavailable)
    assert "don't match" in lon.detail


@pytest.mark.parametrize(
    ("problem", "reason"),
    [
        ({"type": "function", "function": "rosenbrock", "lower": [-5.0], "upper": [5.0], "parameters": {}}, "no local search"),
        ({"type": "function", "function": "rastrigin", "lower": [-5.0], "upper": [5.0], "parameters": {}, "rotation": [[1.0]]}, "rotated"),
        ({"type": "tsp"}, "incomplete"),
    ],
)
def test_lon_says_why_it_cant_rebuild_the_logged_problem(problem: dict[str, Any], reason: str) -> None:
    run = _tsp_run(problem=problem)
    lon = build_optima(run.meta, run.evaluations, run.meta.migrations)

    assert isinstance(lon, Unavailable)
    assert reason in lon.detail


def test_a_descendant_counts_only_until_the_next_delivery_reaches_the_island() -> None:
    real = "real_vector"
    rows = [
        _row(0, 0, 0, "s0", 12.0, [0.0], real, []),
        _row(0, 1, 2, "s1", 7.5, [0.0], real, []),
        _row(1, 0, 0, "a0", 10.0, [0.0], real, []),
        _row(1, 1, 0, "a1", 9.0, [0.0], real, []),
        _row(1, 2, 1, "m1", 12.0, [0.0], real, []),
        _row(1, 3, 1, "c1", 11.0, [0.0], real, ["m1"]),
        _row(1, 4, 2, "c2", 8.0, [0.0], real, ["c1"]),
        _row(1, 5, 3, "m2", 7.5, [0.0], real, []),
        # Descends from m1, but only after m2's delivery, so it is credited to neither.
        _row(1, 6, 4, "c3", 5.0, [0.0], real, ["c2"]),
    ]
    events = [
        {"type": "run_start", "run_id": "window", "algorithm": "ga", "benchmark": "sphere", "datasets": {"maximising": False}},
        *({"type": "island_start", "island_id": island, "genome_encoding": real} for island in (0, 1)),
        *(
            {
                "type": "migration_arrive",
                "island_id": 1,
                "seq": seq,
                "t_wall": float(seq),
                "source_island": 0,
                "dest_island": 1,
                "dest_generation": generation,
                "source_generation": generation - 1,
                "origin_individual_ids": [origin],
                "arrived_individual_ids": [arrival],
            }
            for origin, arrival, generation, seq in (("s0", "m1", 1, 100), ("s1", "m2", 3, 101))
        ),
    ]
    run = canonical_run(rows, events)
    outcomes = build_migration_outcomes(run.meta, run.evaluations, run.meta.migrations)

    assert outcomes.migrant == [12.0, 7.5]
    assert outcomes.baseline == [9.0, 8.0]
    assert outcomes.baseline_kind[0] == "best_so_far"
    assert outcomes.descendant_before_next == [8.0, None]


# At 1e8 the rounding error of a gain is above 1e-9, so with a fixed cutoff the climb cycled between equal tours forever.
def test_the_tsp_climb_ends_when_rounding_errors_are_large() -> None:
    distances = np.full((4, 4), 0.01)
    distances[0, :] = distances[:, 0] = 1e8
    np.fill_diagonal(distances, 0)
    problem = tour_problem({"distances": distances})
    assert problem is not None
    for tour in ((0, 1, 2, 3), (0, 1, 3, 2), (0, 2, 1, 3)):
        assert sorted(problem.climb(tour)) == [0, 1, 2, 3]


# The cutoff for rounding errors must only look at the edges of a move, or one huge edge elsewhere hides real improvements.
def test_a_huge_edge_elsewhere_does_not_hide_a_tsp_improvement() -> None:
    distances = np.ones((5, 5))
    np.fill_diagonal(distances, 0)
    distances[0, 1] = distances[1, 0] = 2
    distances[1, 4] = distances[4, 1] = 1e14
    problem = tour_problem({"distances": distances})
    assert problem is not None
    assert problem.score(problem.climb((0, 1, 2, 3, 4))) == 5


# At 1e9 the smallest gain that counts is 2e-6, which the Python and Rust climbs must agree on.
@pytest.mark.parametrize(("gain", "climbed"), [(1e-6, (0, 1, 2, 3)), (2e-5, (0, 2, 1, 3))])
def test_the_tsp_climb_only_ignores_gains_as_small_as_rounding_errors(gain: float, climbed: tuple[int, ...]) -> None:
    distances = np.full((4, 4), 1e9)
    distances[0, 1] = distances[1, 0] = 1e9 + gain
    np.fill_diagonal(distances, 0)
    problem = tour_problem({"distances": distances})
    assert problem is not None
    assert problem.climb((0, 1, 2, 3)) == climbed
