from dataclasses import replace

import numpy as np
import pytest

from archipelago import ClusterStream, Config, cluster_run
from archipelago.island_lon import Basin
from archipelago.landscape import assemble_reference, ils_transitions
from archipelago.lon_comparison import compare_lons, reference_topology
from archipelago.lon_experiments import summarize
from archipelago.models import LonCheckpoint, LonMigrationObservation, LonNode, LonReference
from archipelago.rastrigin import ShiftedRastrigin
from archipelago.records import Evaluation, MigrationCheckpoint, RunMeta
from archipelago.standard_lons import steepest
from archipelago.trajectory_lon import assemble_trajectory, build_trajectory


def node(key, fitness):
    return LonNode(id=key, fitness=fitness, x=0, y=0, strength=0, category="sampled")


def test_reference_compresses_only_connected_equal_optima_and_preserves_overlap():
    reference = LonReference(
        method="fixture",
        nodes=[node("a", 5), node("b", 5), node("unconnected", 5), node("middle", 3), node("global", 0), node("local", 1)],
        edges=[("a", "middle", 2), ("b", "middle", 3), ("middle", "global", 5), ("middle", "local", 1)],
        neutral_edges=[("a", "b", 1)],
    )
    topology = reference_topology(reference, 0, False, None)
    assert topology.aliases["a"] == topology.aliases["b"] == "a"
    assert topology.aliases["unconnected"] == "unconnected"
    assert topology.membership["a"].funnel_ids == ["global", "local"]
    assert topology.membership["global"].is_global
    assert topology.membership["unconnected"].funnel_ids == ["unconnected"]
    assert topology.metrics.funnel_count == 3
    assert topology.metrics.neutrality_ratio == pytest.approx(2 / 6)
    assert topology.metrics.global_funnel_incoming_strength == 5
    assert ("a", "middle", 5) in topology.graph.edges

    without_target = reference_topology(reference, None, False, 1e-7)
    assert without_target.aliases["b"] == "b"
    assert without_target.membership["global"].is_global is None
    assert without_target.metrics.best_sampled_sink_ids == ["global"]


def evaluation(identifier, generation, value, *, parents=(), operator=None, island=0, sequence=None):
    index = generation if sequence is None else sequence
    return Evaluation(
        island, index, generation, index, float(index), identifier, parents, value, "real_vector", identifier, [value], "full", operator
    )


def test_lineage_outcomes_are_censored_and_same_basin_dwell_is_separate():
    before = evaluation("before", 0, 4)
    migrant = evaluation("arrival", 1, 2)
    child = evaluation("child", 2, 0, parents=("arrival", "before"), operator="crossover")
    other = evaluation("other", 0, 2, island=1)
    second = evaluation("second", 4, 1)
    rows = {row.individual_id: row for row in [before, migrant, child, other, second]}
    checkpoints = {
        (0, 0): ("before", 4),
        (0, 1): ("before", 4),
        (0, 2): ("child", 0),
        (0, 3): ("child", 0),
        (0, 4): ("child", 0),
        (1, 0): ("other", 2),
    }
    meta = RunMeta(
        "fixture",
        "ga",
        "test",
        "ring",
        False,
        None,
        generation_leaders=checkpoints,
        configured_islands=2,
        migration_interval=6,
        migration_checkpoints={"arrival": MigrationCheckpoint("delivery", 1, 1, 0, "before")},
        leader_migrant_ancestors={(0, 2): frozenset({"arrival"}), (0, 4): frozenset({"arrival"})},
    )

    def project(row):
        return Basin(str(row.fitness), row.fitness, vector=(row.fitness,))

    def build(data):
        return build_trajectory(data, rows, [], project, lambda row: "", lambda identifier: 3, 0)

    trajectory, windows = build(meta)
    assert trajectory is not None
    assert trajectory.edges == [("4", "0", 1)]
    assert trajectory.migration_edges == [("4", "0", 1)]
    assert trajectory.migrations[0].response_window == 3
    assert trajectory.migrations[0].migrant_recombination_observed
    assert trajectory.migrations[0].migrant_ancestry_retained is True
    assert next(item for item in trajectory.nodes if item.id == "0").total_dwell_gens == 3
    assert windows[5][0].reason == "response_checkpoint_unavailable"
    ref = reference_topology(
        LonReference(method="fixture", nodes=[node("4", 4), node("2", 2), node("0", 0)], edges=[("4", "2", 1)], neutral_edges=[]), 0, False, None
    )
    result = compare_lons(trajectory, ref, windows, False, [(3, "0"), (3, "4"), (9, "unknown")])
    assert result.migration_outcomes["arrival"].subtype == "recombinant_discovery"
    assert result.metrics.bridge_ratio == 0.5
    assert result.metrics.synchronization_generation == 0
    assert result.metrics.active_funnels[-1].count is None
    assert result.cluster_funnels == {3: ["0", "2"], 9: []}
    assert result.window_sensitivity[5]["unresolved"] == 1

    next_delivery = MigrationCheckpoint("second-delivery", 4, 1, 0, "child")
    confounded, _ = build(replace(meta, migration_checkpoints={**meta.migration_checkpoints, "second": next_delivery}))
    assert confounded is not None and not confounded.migration_edges
    assert confounded.migrations[0].reason == "intervening_migration"

    concurrent, _ = build(replace(meta, migration_checkpoints={**meta.migration_checkpoints, "second": replace(next_delivery, generation=1)}))
    assert concurrent is not None and not concurrent.migration_edges
    assert concurrent.migrations[0].reason == "concurrent_deliveries"

    unknown, _ = build(replace(meta, leader_migrant_ancestors={}))
    assert unknown is not None and not unknown.migration_edges
    assert unknown.migrations[0].reason == "lineage_unavailable"

    absent, _ = build(replace(meta, leader_migrant_ancestors={(0, 4): frozenset()}))
    assert absent is not None and not absent.migration_edges
    assert absent.migrations[0].migrant_ancestry_retained is False

    native, _ = build(replace(meta, native_local_search=True))
    assert native is None
    certified, _ = build_trajectory(replace(meta, native_local_search=True), rows, [], project, lambda row: str(row.fitness), lambda _: None, 0)
    assert certified is not None and certified.mode == "native_local_search"


@pytest.mark.parametrize(
    ("algorithm", "copy_migrants", "parents", "expected"),
    [
        ("de", True, ("arrival", "before"), True),
        ("ga", True, ("arrival", "before"), True),
        ("de", True, ("before",), False),
        ("de", True, ("missing",), None),
        ("de", False, ("arrival", "before"), None),
        ("es", True, ("arrival", "before"), None),
        ("pso", True, ("arrival", "before"), None),
    ],
)
def test_receipt_checkpoint_can_use_logged_parents(algorithm, copy_migrants, parents, expected):
    before = evaluation("before", 0, 4)
    migrant = evaluation("arrival", 1, 2)
    child = evaluation("child", 2, 0, parents=parents, operator="crossover")
    rows = {row.individual_id: row for row in (before, migrant, child)}
    meta = RunMeta(
        "fixture",
        algorithm,
        "test",
        "ring",
        False,
        None,
        generation_leaders={(0, 0): ("before", 4), (0, 4): ("child", 0)},
        migration_interval=6,
        copy_migrants=copy_migrants,
        migration_checkpoints={"arrival": MigrationCheckpoint("delivery", 1, 1, 0, "before")},
    )
    trajectory, _ = build_trajectory(
        meta, rows, [], lambda row: Basin(str(row.fitness), row.fitness, vector=(row.fitness,)), lambda row: "", lambda identifier: None, 0
    )
    assert trajectory is not None
    response = trajectory.migrations[0]
    assert response.migrant_ancestry_retained is expected
    assert response.reason == ("lineage_unavailable" if expected is None else None)
    assert bool(trajectory.migration_edges) is (expected is True)
    assert response.migrant_recombination_observed is (algorithm == "ga" and expected is True)


def rastrigin_run_logs(*, migration_enabled=True):
    shift, lower, upper = (0.0,), (-4.0,), (4.0,)
    model = ShiftedRastrigin(shift, lower, upper)
    meta = {
        "type": "run_start",
        "run_id": "lon-trajectory-fixture",
        "algorithm": "de",
        "benchmark": "shifted_rotated",
        "migration": {"enabled": migration_enabled, "topology": "ring", "interval": 6, "num_migrants": 1},
        "num_islands": 2,
        "evaluation_budget_per_island": 25,
        "config": {"seed": 42, "population_size": 6, "num_islands": 2},
        "datasets": {
            "known_optimum": 0.0,
            "instance_sha256": "rastrigin-fixture",
            "landscape": {"neighborhood": "separable-rastrigin", "shift": shift, "lower": lower, "upper": upper},
        },
    }
    rows, events = [], [meta]
    for island in (0, 1):
        events.append({"type": "island_start", "island_id": island, "genome_encoding": "real_vector"})
        indices = 0
        for generation in range(7):
            value = 0.04 / (generation + 1) if island == 0 else 2.12
            if island == 1 and migration_enabled and generation >= 2:
                value = 0.02 / (generation - 1)
            key = f"{island}-{generation}"
            fitness = model.score(np.asarray([value]))
            rows.append(
                {
                    "individual_id": key,
                    "island_id": island,
                    "seq": indices,
                    "eval_index": generation,
                    "generation": generation,
                    "t_wall": float(generation) + island * 0.001,
                    "fitness": fitness,
                    "genome_encoding": "real_vector",
                    "genome_hash": str(value),
                    "genome_repr_mode": "full",
                    "genome_repr": [value],
                    "operator": "de_trial",
                    "parent_ids": ["0-1"]
                    if island == 1 and migration_enabled and generation == 2
                    else ([f"{island}-{generation - 1}"] if generation else []),
                }
            )
            indices += 1
            if island == 1 and migration_enabled and generation == 2:
                events.append(
                    {
                        "type": "migration_arrive",
                        "island_id": 1,
                        "seq": indices,
                        "t_wall": 2.002,
                        "migration_id": "delivery",
                        "source_island": 0,
                        "dest_island": 1,
                        "dest_generation": 2,
                        "origin_individual_ids": ["0-1"],
                        "arrived_individual_ids": [key],
                        "replaced_individual_ids": ["1-1"],
                        "pre_migration_best_individual_id": "1-1",
                    }
                )
                indices += 1
            events.append(
                {
                    "type": "generation_end",
                    "island_id": island,
                    "generation": generation,
                    "best_individual_id": key,
                    "seq": indices,
                    "t_wall": generation + 0.003 + island * 0.001,
                    "best_fitness": fitness,
                    "maximising": False,
                    "best_migrant_ancestor_ids": ["1-2"] if migration_enabled and island == 1 and generation >= 2 else [],
                    "population_changed_by_emigration": False,
                }
            )
            indices += 1
    return rows, events


@pytest.mark.parametrize("stream", [False, True])
def test_current_runner_schema_builds_reference_trajectory_and_comparison(stream, monkeypatch):
    def unexpected_legacy_layout(*_args, **_kwargs):
        pytest.fail("Current runner logs need only the trajectory layout")

    monkeypatch.setattr("archipelago.lon_analysis.build_island_lon", unexpected_legacy_layout)
    rows, events = rastrigin_run_logs()
    config = Config(birch=True, birch_threshold=0.2)
    if stream:
        processor = ClusterStream(config)
        processor.cluster(rows, events)
        result = processor.finish()
    else:
        result = cluster_run(rows, events, config)
    assert result.lon is not None and result.lon.reference is not None
    assert result.lon.island is None
    trajectory, comparison = result.lon.trajectory, result.lon.comparison
    assert trajectory is not None and comparison is not None
    assert trajectory.mode == "shadow_local_search"
    assert trajectory.expected_islands == [0, 1]
    assert len(trajectory.checkpoints) == 14
    assert trajectory.migrations[0].migrant_ancestry_retained
    assert trajectory.migrations[0].generation == 2
    assert len(trajectory.migration_edges) == 1
    assert comparison.metrics.migration_outcomes["exploitation"] == 1
    assert comparison.metrics.reference_coverage > 0
    assert comparison.window_sensitivity[5]["unresolved"] == 1
    assert result.lon.target_evaluations == 0


def test_experiment_summary_keeps_arms_separate_and_excludes_duplicate_seeds():
    config = Config(birch=True, birch_threshold=0.2)
    runs = []
    for arm, enabled in (("on", True), ("off", False)):
        rows, events = rastrigin_run_logs(migration_enabled=enabled)
        events[0]["run_id"] = arm
        runs.append(cluster_run(rows, events, config))
    study = summarize(runs)
    signatures = {summary["design"]["topology"]: summary for summary in study["instance_summaries"]}
    assert signatures["ring"]["migration_outcome_proportions"]["exploitation"] == 1
    assert signatures[None]["migration_outcome_proportions"]["exploitation"] is None
    assert signatures["ring"]["success_rate"] == 0
    assert all(cohort["instances"] == 1 for cohort in study["correlations"])

    repeated = runs[0].model_copy(update={"run": runs[0].run.model_copy(update={"run_id": "on-dup"})})
    study = summarize([*runs, repeated])
    assert set(study["excluded_runs"]) == {"on", "on-dup"}
    assert study["duplicate_seed_groups_excluded"] == 1
    assert len(study["instance_summaries"]) == 1


def test_experiment_summary_does_not_pool_legacy_and_split_absorption():
    rows, events = rastrigin_run_logs()
    current = cluster_run(rows, events, Config(birch=True))
    legacy = current.model_copy(deep=True)
    legacy.run.run_id = "legacy-outcomes"
    del legacy.lon.comparison.metrics.migration_outcomes["retained_same_basin"]
    study = summarize([legacy, current])
    assert study["excluded_runs"] == {}
    assert {summary["design"]["migration_outcome_version"] for summary in study["instance_summaries"]} == {1, 2}


def test_checkpoint_paths_preserve_worsening_moves_and_migration_boundaries():
    rows = {
        r.individual_id: r
        for r in (
            evaluation("start", 0, 9),
            evaluation("better-raw", 1, 8, sequence=2),
            evaluation("later", 2, 7, sequence=3),
            evaluation("arrival", 1, 20, sequence=1),
            evaluation("other", 0, 11, island=1),
        )
    }
    meta = RunMeta(
        "fixture",
        "pso",
        "test",
        "ring",
        False,
        None,
        generation_leaders={(0, 0): ("start", 9), (0, 1): ("better-raw", 8), (0, 2): ("later", 7), (1, 0): ("other", 11)},
        migration_interval=2,
        migration_checkpoints={"arrival": MigrationCheckpoint("transfer", 1, 1, 0, "start")},
        leader_migrant_ancestors={(0, 2): frozenset()},
    )
    scores = {"start": 2, "better-raw": 5, "later": 5, "arrival": 15, "other": 7}
    trajectory, windows = build_trajectory(
        meta,
        rows,
        [],
        lambda row: Basin(str(scores[row.individual_id]), scores[row.individual_id], vector=(row.fitness,)),
        lambda _: None,
        lambda _: None,
        0,
    )
    assert trajectory is not None
    assert trajectory.edges == [("2", "5", 1)]
    assert trajectory.migration_edges == []
    assert trajectory.receipt_only_basin_fitness == {"15": 15}
    assert windows[3][0].migrant_lo == "15"
    assert windows[3][0].response_window == 1
    assert trajectory.evolution_steps == 2
    assert trajectory.checkpoint_self_loops == 1
    assert trajectory.unresolved_checkpoint_pairs == 0
    assert {n.id: n.dwell_by_island for n in trajectory.nodes} == {"2": {0: 1}, "5": {0: 2}, "7": {1: 1}}


@pytest.mark.parametrize("maximising", [False, True])
def test_certified_dwell_counts_unmapped_checkpoints_and_sync_needs_every_island(maximising):
    sign = -1 if maximising else 1
    basins = {key: Basin(key, sign * score, vector=(score,)) for key, score in (("global", 0), ("unknown", 4), ("close", 5e-10))}
    checkpoints = {
        (0, 0): LonCheckpoint(island=0, generation=0, node_id="global", cluster_id=None),
        (1, 0): LonCheckpoint(island=1, generation=0, node_id="unknown", cluster_id=None),
        (0, 1): LonCheckpoint(island=0, generation=1, node_id="close", cluster_id=None),
        (1, 1): LonCheckpoint(island=1, generation=1, node_id=None, cluster_id=None),
        (0, 2): LonCheckpoint(island=0, generation=2, node_id="global", cluster_id=None),
        (1, 2): LonCheckpoint(island=1, generation=2, node_id="global", cluster_id=None),
    }
    trajectory = assemble_trajectory(
        checkpoints,
        basins,
        [],
        0,
        mode="shadow_local_search",
        expected_islands=[0, 1],
        migration_interval=None,
        migration_size=None,
    )
    assert trajectory is not None
    reference = LonReference(method="fixture", nodes=[node("global", 0)], edges=[])
    topology = reference_topology(reference, 0, maximising, 1e-7)
    result = compare_lons(trajectory, topology, {}, maximising, [])
    assert result.metrics.synchronization_generation == 2
    assert result.metrics.suboptimal_dwell_checkpoints == 1
    assert result.metrics.suboptimal_dwell_ratio == pytest.approx(1 / 5)
    assert result.metrics.mapped_basin_share == pytest.approx(1 / 3)
    assert result.metrics.bridge_ratio is None
    assert result.metrics.reference_comparable_edges == 0
    assert trajectory.unresolved_checkpoint_pairs == 2
    no_target = compare_lons(trajectory, reference_topology(reference, None, maximising, 1e-7), {}, maximising, [])
    assert no_target.metrics.suboptimal_dwell_ratio is None


def test_two_funnels_with_known_migration_responses():
    # Finite one-dimensional landscape with optima A, B, C, D. The sampled
    # perturbations A→B and D→C give precisely two reference funnels.
    points = {"B": 0, "A": 2, "C": 3, "D": 5}
    names = {(0,): "B", (2,): "A", (4,): "C", (6,): "D"}
    scores = (0, 8, 2, 8, 3, 8, 5)

    def descend(point):
        def step(location):
            index = location[0]
            best = min(range(max(0, index - 1), min(6, index + 1) + 1), key=scores.__getitem__)
            return (best,) if scores[best] < scores[index] else None

        return steepest(point, step)

    sampled, links = ils_transitions(
        names,
        lambda point: {(2,): (0,), (6,): (4,)}.get(point, point),
        descend,
        lambda point: scores[point[0]],
        1,
    )
    reference = assemble_reference(sampled, links, names.__getitem__, "known perturbations", 0)
    assert {node.id: node.fitness for node in reference.nodes} == points
    assert reference.edges == [("A", "B", 1), ("D", "C", 1)]
    topology = reference_topology(reference, 0, False, None)
    assert {key: membership.funnel_ids for key, membership in topology.membership.items()} == {
        "A": ["B"],
        "B": ["B"],
        "C": ["C"],
        "D": ["C"],
    }
    # Four independent observed receiver paths. One same-basin stay, one
    # improvement inside a funnel, and two crossings with distinct lineages.
    cases = [
        ("A", "D", "A", False, None, False),
        ("A", "B", "B", True, "child", False),
        ("D", "B", "B", True, "arrival-2", False),
        ("C", "A", "B", True, "recombinant", True),
    ]
    observations = []
    checkpoints = {}
    for i, (before, migrant, after, ancestry, child, mixed) in enumerate(cases):
        for g, basin in enumerate((before, after)):
            checkpoints[i, g] = LonCheckpoint(island=i, generation=g, node_id=basin, cluster_id=None)
        observations.append(
            LonMigrationObservation(
                event_id=f"arrival-{i}",
                transfer_id=f"transfer-{i}",
                generation=0,
                source_island=(i + 1) % 4,
                target_island=i,
                pre_node=before,
                migrant_lo=migrant,
                post_node=after,
                response_window=1,
                migrant_ancestry_retained=ancestry,
                post_individual_id=child,
                migrant_recombination_observed=mixed,
            )
        )
    basins = {key: Basin(key, score, vector=(score,)) for key, score in points.items()}
    trajectory = assemble_trajectory(
        checkpoints,
        basins,
        observations,
        0,
        mode="shadow_local_search",
        expected_islands=[0, 1, 2, 3],
        migration_interval=2,
        migration_size=1,
    )
    assert trajectory is not None
    result = compare_lons(trajectory, topology, {1: observations}, False, [])
    assert result.metrics.reference_coverage == result.metrics.funnel_coverage == 1
    assert result.metrics.suboptimal_dwell_checkpoints == 5
    assert result.metrics.suboptimal_dwell_ratio == pytest.approx(5 / 8)
    assert result.metrics.bridge_ratio == pytest.approx(2 / 4)
    assert result.metrics.synchronization_generation == 1
    assert result.metrics.observed_basin_change_responses == result.metrics.ancestry_backed_basin_change_responses == 3
    assert result.metrics.migration_outcomes == {
        "absorbed": 1,
        "retained_same_basin": 0,
        "exploitation": 1,
        "exploration": 2,
        "disruptive_or_neutral": 0,
        "unresolved": 0,
    }
    assert result.migration_outcomes["arrival-2"].subtype == "direct_takeover"
    assert result.migration_outcomes["arrival-3"].subtype == "recombinant_discovery"
    assert trajectory.checkpoint_self_loops == 1
    assert sum(e.weight for e in trajectory.evolution_edges) == 3


@pytest.mark.parametrize("leader", ["1-1", "0-1", None])
def test_copy_and_trajectory_share_the_validated_receiver_baseline(leader):
    rows, events = rastrigin_run_logs(migration_enabled=True)
    # A better previously evaluated individual was never the population leader.
    rejected = next(row for row in rows if row["individual_id"] == "1-0")
    rejected.update(fitness=0.0, genome_repr=[0.0])
    receipt = next(event for event in events if event["type"] == "migration_arrive")
    receipt["pre_migration_best_individual_id"] = leader
    result = cluster_run(rows, events, Config(birch=True))
    assert result.lon is not None and result.lon.trajectory is not None
    copy = result.lon.copies[0]
    response = result.lon.trajectory.migrations[0]
    if leader == "1-1":
        assert copy.before_source == "receiver_leader"
        assert copy.before is not None and copy.before.id == leader
        assert copy.before.basin == response.pre_node
    else:
        assert copy.before is None and copy.before_source is None and response.pre_node is None


@pytest.mark.parametrize("retained", [True, False])
def test_same_basin_responses_distinguish_retained_ancestry_from_absorption(retained):
    node_id = "same"
    basins = {node_id: Basin(node_id, 4, vector=(2,))}
    checkpoints = {(0, g): LonCheckpoint(island=0, generation=g, node_id=node_id, cluster_id=None) for g in (0, 1)}
    arrival = LonMigrationObservation(
        event_id="clone",
        transfer_id="transfer",
        generation=0,
        source_island=1,
        target_island=0,
        pre_node=node_id,
        migrant_lo=node_id,
        post_node=node_id,
        response_window=1,
        migrant_ancestry_retained=retained,
        post_individual_id="clone",
    )
    trajectory = assemble_trajectory(
        checkpoints,
        basins,
        [arrival],
        0,
        mode="shadow_local_search",
        expected_islands=[0],
        migration_interval=2,
        migration_size=1,
    )
    assert trajectory is not None
    result = compare_lons(
        trajectory, reference_topology(LonReference(method="sample", nodes=[], edges=[]), 0, False, None), {1: [arrival]}, False, []
    )
    assert result.metrics.migration_outcomes["absorbed"] == int(not retained)
    assert result.metrics.migration_outcomes["retained_same_basin"] == int(retained)
    assert result.migration_outcomes["clone"].outcome == ("retained_same_basin" if retained else "absorbed")
    assert result.window_sensitivity[1] == result.metrics.migration_outcomes
    assert trajectory.realized_migration_edges == []
    assert trajectory.checkpoint_self_loops == 1
