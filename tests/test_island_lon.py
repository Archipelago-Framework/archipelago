from archipelago.island_lon import Basin, build_island_lon
from archipelago.records import Evaluation, parse_events


def ev(name, island, index, parents=()):
    return Evaluation(island, index, index, index, float(index), name, parents, float(index), "real_vector", name, [0.0], "full")


def test_island_lon_projects_population_leaders_and_actual_replacements():
    source = ev("source", 0, 0)
    resident = ev("resident", 1, 0)
    trial = ev("trial", 1, 1, ("resident",))
    arrival = ev("arrival", 1, 2, ("source",))
    appended = ev("appended", 1, 3)
    leaders = [(0, resident), (1, resident), (2, arrival), (3, arrival), (5, appended)]
    meta = parse_events(
        [
            {"type": "run_start", "run_id": "island-lon", "algorithm": "de", "benchmark": "rastrigin"},
            *[
                {
                    "type": "generation_end",
                    "island_id": 1,
                    "generation": generation,
                    "best_individual_id": row.individual_id,
                    "best_fitness": row.fitness,
                }
                for generation, row in leaders
            ],
            {
                "type": "migration_arrive",
                "origin_individual_ids": ["source", "source"],
                "arrived_individual_ids": ["arrival", "appended"],
                "replaced_individual_ids": ["resident"],
            },
        ]
    )
    basins = {
        "source": Basin("B", 1),
        "resident": Basin("A", 2),
        "trial": Basin("Rejected", 3),
        "arrival": Basin("B", 1),
        "appended": Basin("C", 4),
    }
    graph = build_island_lon([source, resident, trial, arrival, appended], meta.migrations, lambda row: basins[row.individual_id], 1, meta)
    assert graph is not None and graph.observations is not None
    assert graph.edges == [("A", "B", 2)]  # Once as a leader change and once as a replacement.
    assert graph.migration_edges == [("A", "B", 1)]
    assert graph.observations.leader_steps == graph.observations.projected_leader_steps == 3
    assert graph.observations.same_basin_leader_steps == 2
    assert graph.observations.replacements == graph.observations.projected_replacements == 1
    assert graph.same_basin_copies == 1 and graph.projected_copies == 2
    assert {node.id for node in graph.nodes} == {"A", "B", "C"}


def test_island_lon_does_not_use_trial_links_when_leader_evidence_is_missing():
    rows = [ev("parent", 0, 0), ev("child", 0, 1, ("parent",))]
    meta = parse_events([{"type": "run_start", "run_id": "legacy", "algorithm": "de", "benchmark": "rastrigin"}])
    assert build_island_lon(rows, [], lambda row: Basin(row.individual_id, row.eval_index), None, meta) is None
