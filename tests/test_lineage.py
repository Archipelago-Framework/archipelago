from collections import defaultdict
from typing import Any

import pytest

from archipelago import BestLineage, ClusterStream, ExplainabilityAnalysisUnavailable, LineageAttribution, Result, cluster_run
from archipelago.explainability.lineage import lineage_moments
from archipelago.records import Evaluation

CONFIG = {"birch": True}


def evaluation(
    identity: str, island: int, index: int, generation: int, fitness: float, operator: str, parents: list[str], source: int | None = None
) -> dict[str, Any]:
    return {
        "individual_id": identity,
        "island_id": island,
        "eval_index": index,
        "seq": index,
        "t_wall": index + island * 0.1,
        "generation": generation,
        "fitness": fitness,
        "operator": operator,
        "parent_ids": parents,
        "origin_island": source,
        "origin_individual_id": parents[0] if source is not None else None,
        "genome_encoding": "real_vector",
        "genome_repr_mode": "full",
        "genome_hash": identity,
        "genome_repr": [float(index), float(island)],
    }


# Island 1's best is a DE trial (cr 0.25) of its own founder and a migrant from island 0.
# That trial then migrates back and becomes island 0's best, while island 2 never takes part in a migration.
def run_logs() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = [
        evaluation("a", 0, 0, 0, 100, "init", []),
        evaluation("b", 1, 0, 0, 90, "init", []),
        evaluation("c", 2, 0, 0, 95, "init", []),
        evaluation("m", 1, 1, 2, 100, "migration_arrival", ["a"], 0),
        evaluation("t", 1, 2, 4, 20, "de_trial", ["b", "m"]),
        evaluation("back", 0, 1, 6, 20, "migration_arrival", ["t"], 1),
        evaluation("q", 0, 2, 6, 50, "mutation", ["a"]),
    ]
    events = [
        {"type": "run_start", "run_id": "lineage-test", "algorithm": "de", "benchmark": "sphere", "migration": {"topology": "ring"}},
        {"type": "island_start", "island_id": 0},
        {"type": "island_start", "island_id": 1, "algorithm_params": {"cr": 0.25}},
        {"type": "island_start", "island_id": 2},
    ]
    return rows, events


def lineage_of(result: Result, island: int) -> BestLineage:
    attribution = result.explainability.lineage
    assert isinstance(attribution, LineageAttribution)
    lineage = attribution.islands[island]
    assert isinstance(lineage, BestLineage)
    return lineage


def test_traces_each_islands_best_through_its_migrations() -> None:
    rows, events = run_logs()
    result = cluster_run(rows, events, CONFIG)
    back = lineage_of(result, 0)
    assert back.ancestry_size == 5
    assert [(share.island_id, share.share) for share in back.founders] == [(1, 0.75), (0, 0.25)]
    assert back.columns == [0, 1, 2, 3, 4, 5, 6]
    flows: dict[int, dict[tuple[int, int, int], float]] = defaultdict(dict)
    for flow in back.flows:
        flows[flow.step][(flow.source, flow.destination, flow.founder)] = flow.share
    # Island 0's founder share sits on island 0 until the first migration, then the trial carries all of it back.
    assert flows[0] == {(0, 0, 0): 0.25, (1, 1, 1): 0.75}
    assert flows[1] == {(0, 1, 0): 0.25, (1, 1, 1): 0.75}
    assert flows[3] == {(1, 1, 0): 0.25, (1, 1, 1): 0.75}
    assert flows[5] == {(1, 0, 0): 0.25, (1, 0, 1): 0.75}
    assert back.migration_count == 2
    assert back.cohort_foreign_shares == [0.0] and back.cohort_mean == 0.0
    # The trial improved on its target, and the migrant that carried it home is also the best.
    assert [step.moments for step in back.dominant_lineage] == [["founder"], ["improvement"], ["migration", "best"]]
    # The trial takes 1 - cr = 0.75 from its target on the dominant lineage and the rest from the migrant donor on island 1.
    steps = [
        (step.individual_id, step.island_id, step.share, [(other.island_id, other.share) for other in step.others]) for step in back.dominant_lineage
    ]
    assert steps == [("b", 1, 0.75, []), ("t", 1, 1.0, [(1, 0.25)]), ("back", 0, 1.0, [])]

    trial = lineage_of(result, 1)
    assert [(share.island_id, share.share) for share in trial.founders] == [(1, 0.75), (0, 0.25)]
    assert [step.individual_id for step in trial.dominant_lineage] == ["b", "t"]
    alone = lineage_of(result, 2)
    assert alone.migration_count == 0 and alone.columns == [0] and alone.cohort_mean is None
    assert [step.individual_id for step in alone.dominant_lineage] == ["c"]


def test_stream_matches_batch() -> None:
    rows, events = run_logs()
    stream = ClusterStream(CONFIG)
    stream.cluster(rows[:4], events)
    stream.cluster(rows[4:], [])
    assert stream.finish().explainability.lineage == cluster_run(rows, events, CONFIG).explainability.lineage


@pytest.mark.parametrize("origin", ["absent", "t"])
def test_unresolved_ancestry_only_affects_the_bests_descending_from_it(origin: str) -> None:
    rows, events = run_logs()
    rows[3]["parent_ids"] = [origin]
    rows[3]["origin_individual_id"] = origin
    attribution = cluster_run(rows, events, CONFIG).explainability.lineage
    assert isinstance(attribution, LineageAttribution)
    for island in (0, 1):
        lineage = attribution.islands[island]
        assert isinstance(lineage, ExplainabilityAnalysisUnavailable)
        assert "incomplete or cyclic" in lineage.detail
    assert attribution.islands[2].status == "ready"


def test_marks_the_largest_improvements_whichever_way_the_run_optimises() -> None:
    def step(fitness: float, operator: str = "crossover") -> Evaluation:
        return Evaluation(0, 0, 0, 0, 0.0, "x", (), fitness, "real_vector", "x", [0.0], "full", operator)

    # Falls of 40, 5, 35 and 2, then a migrant, then the best; the fall of 2 is the smallest of four improvements.
    line = [step(100, "init"), step(60), step(55), step(20), step(18), step(18, "migration_arrival"), step(10)]
    assert lineage_moments(line, maximising=False) == [["founder"], ["improvement"], ["improvement"], ["improvement"], [], ["migration"], ["best"]]
    # When higher is better, none of those falls is an improvement.
    assert lineage_moments(line, maximising=True) == [["founder"], [], [], [], [], ["migration"], ["best"]]
