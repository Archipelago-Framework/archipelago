from math import cos, dist, isclose, pi, sin
from typing import Any

from archipelago.explainability.migration_outcomes import build_migration_outcomes
from archipelago.explainability.optima import build_lon
from archipelago.models import ExplainabilityAnalysisUnavailable, LonAnalysis
from archipelago.records import parse_run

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


def _tsp_run(scramble_offset: float = 0.0):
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
                "landscape": {"neighborhood": "symmetric-2-opt", "distances": DISTANCES},
            },
        },
        {"type": "island_start", "island_id": 0, "genome_encoding": "permutation"},
        *(
            {"type": "generation_end", "island_id": 0, "generation": g, "best_individual_id": row["individual_id"], "best_fitness": row["fitness"]}
            for g, row in enumerate(rows)
        ),
    ]
    return parse_run(rows, events)


def test_lon_samples_the_tsp_reference_and_places_the_island_leaders_in_it() -> None:
    run = _tsp_run()
    lon = build_lon(run.meta, run.evaluations, run.meta.migrations)

    assert isinstance(lon, LonAnalysis)
    assert lon.problem == "TSP" and lon.target is not None and isclose(lon.target, _length(RIM))
    assert any(optimum.kind == "global" for optimum in lon.reference.optima)
    assert any(basin.is_global for basin in lon.paths.basins)
    [depth] = lon.depths
    assert depth.island == 0 and isclose(depth.fitness, _length(RIM))


def test_lon_is_unavailable_when_the_logged_scores_dont_match_the_instance() -> None:
    run = _tsp_run(scramble_offset=1.0)
    lon = build_lon(run.meta, run.evaluations, run.meta.migrations)

    assert isinstance(lon, ExplainabilityAnalysisUnavailable)
    assert "don't match" in lon.detail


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
                "source_island": 0,
                "dest_island": 1,
                "dest_generation": generation,
                "source_generation": generation - 1,
                "origin_individual_ids": [origin],
                "arrived_individual_ids": [arrival],
            }
            for origin, arrival, generation in (("s0", "m1", 1), ("s1", "m2", 3))
        ),
    ]
    run = parse_run(rows, events)
    first, second = build_migration_outcomes(run.meta, run.evaluations, run.meta.migrations).outcomes

    assert (first.migrant, first.baseline, first.baseline_kind, first.descendant_before_next) == (12.0, 9.0, "best_so_far", 8.0)
    assert (second.migrant, second.baseline, second.descendant_before_next) == (7.5, 8.0, None)
