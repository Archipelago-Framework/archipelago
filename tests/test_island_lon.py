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


def test_operator_lon_uses_selected_target_and_counts_other_basin_moves():
    target = ev("target", 0, 0)
    donor = ev("donor", 0, 1)._replace(generation=0)
    accepted = ev("accepted", 0, 2, ("target", "donor"))._replace(generation=1, operator="de_trial")
    rejected = ev("rejected", 0, 3, ("target", "donor"))._replace(generation=1, operator="de_trial")
    worse_basin = ev("worse-basin", 0, 4, ("accepted",))._replace(generation=2, operator="de_trial")
    same_basin = ev("same-basin", 0, 5, ("worse-basin",))._replace(generation=3, operator="de_trial")
    meta = parse_events(
        [
            {"type": "run_start", "run_id": "selected", "algorithm": "de", "benchmark": "rastrigin"},
            *[
                {"type": "generation_end", "island_id": 0, "generation": generation, "selected_offspring_ids": [row.individual_id]}
                for generation, row in ((1, accepted), (2, worse_basin), (3, same_basin))
            ],
        ]
    )
    basins = {
        "target": Basin("A", 2),
        "accepted": Basin("B", 1),
        "worse-basin": Basin("C", 3),
        "same-basin": Basin("C", 3),
    }
    graph = build_island_lon([target, donor, accepted, rejected, worse_basin, same_basin], (), lambda row: basins[row.individual_id], 1, meta)
    assert graph is not None and graph.operator is not None
    assert graph.operator.edges == [("A", "B", 1)]
    assert graph.operator.selected_generations == graph.operator.total_generations == 3
    assert graph.operator.projected_links == 3
    assert graph.operator.same_basin_links == graph.operator.non_improving_links == graph.operator.improving_links == 1
    assert {node.id: node.category for node in graph.operator.nodes} == {"A": "global_funnel", "B": "global", "C": "suboptimal_sink"}


def test_large_operator_lon_samples_each_window_and_keeps_migrant_evidence():
    origin = ev("origin", 0, 0)
    resident = ev("resident", 1, 0)
    migrant = ev("arrival", 1, 1, ("origin",))._replace(operator="migration_arrival")
    offspring = [
        ev(f"child-{generation}-{i}", 1, generation * 10 + i, ("arrival",) if i == 0 else ("resident",))._replace(
            generation=generation, operator="mutation"
        )
        for generation in (2, 6, 11)
        for i in range(10)
    ]
    meta = parse_events(
        [
            {
                "type": "run_start",
                "run_id": "sample",
                "algorithm": "ga",
                "benchmark": "tsp",
                "evaluation_budget_per_island": 2000,
            },
            *[{"type": "island_start", "island_id": island} for island in (0, 1)],
            {
                "type": "migration_arrive",
                "origin_individual_ids": ["origin"],
                "arrived_individual_ids": ["arrival"],
                "replaced_individual_ids": ["resident"],
            },
            *[
                {
                    "type": "generation_end",
                    "island_id": 1,
                    "generation": generation,
                    "selected_offspring_ids": [row.individual_id for row in offspring if row.generation == generation],
                }
                for generation in (2, 6, 11)
            ],
        ]
    )
    rows = [origin, resident, migrant, *offspring]
    values = {row.individual_id: 20 - row.generation for row in rows}
    values["origin"] = values["arrival"] = 10
    values["child-2-0"] = 1

    def project(row):
        return Basin("arrival" if row is origin else row.individual_id, values[row.individual_id])

    graph = build_island_lon(rows, meta.migrations, project, None, meta)
    assert graph is not None and graph.operator is not None
    operator = graph.operator
    assert operator.sampling is not None
    assert operator.sampling.recorded_offspring == 30
    assert operator.sampling.eligible_offspring == 30
    assert operator.sampling.ordinary_sample == 9
    comparison, ordinary = operator.sampling.discovery
    assert (comparison.percent, comparison.offspring, comparison.projected_offspring) == (20, 6, 6)
    assert (ordinary.percent, ordinary.offspring, ordinary.projected_offspring) == (25, 9, 9)
    assert comparison.basins <= ordinary.basins and comparison.improving_transitions <= ordinary.improving_transitions
    assert operator.sampling.arrivals_with_selected_child == 1
    assert operator.selected_generations == 3
    assert 9 <= operator.selected_offspring <= 10
    assert ("arrival", "child-2-0", 1) in operator.edges
    assert operator.migration_edges == [("resident", "arrival", 1)]
    assert graph.projected_copies == graph.observations.projected_replacements == 1
    assert build_island_lon(rows[::-1], meta.migrations, project, None, meta) == graph
