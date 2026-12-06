import json

import pytest

from archipelago import ClusterStream, Config, cluster_run
from archipelago.config import DEFAULT_TSP_REFERENCE, ReferenceSamplingConfig, TSPReferenceConfig
from archipelago.landscape import landscape_for
from archipelago.reference_instances import reference_instance
from archipelago.standard_lon_adapter import search_for
from archipelago.symbolic_lon import restore_constants

COST = [[min(abs(a - b), 6 - abs(a - b)) for b in range(6)] for a in range(6)]
BEST = [0, 1, 2, 3, 4, 5]
ROUGH = [0, 3, 1, 5, 2, 4]
MID = [0, 2, 1, 3, 4, 5]


@pytest.mark.parametrize("stream", [False, True])
def test_gp_lon_verifies_exact_constants_without_changing_the_search_network(stream):
    params = {"instance_seed": 1, "metric": "rmse"}
    algorithm = {"function_set": "koza", "max_depth": 17}
    instance = reference_instance("nguyen7", params, algorithm, None)
    assert instance is not None
    search = search_for(json.dumps(instance["snapshot"]))
    assert search is not None
    value = 0.3333333333333333
    evaluation = {
        "individual_id": "leader",
        "island_id": 0,
        "seq": 0,
        "eval_index": 0,
        "generation": 0,
        "t_wall": 0,
        "fitness": search.score(f"add(x,{value!r})"),
        "parent_ids": [],
        "genome_encoding": "expression_tree",
        "genome_repr_mode": "compact",
        "genome_repr": "add(x,0.333333)",
        "genome_hash": "leader",
    }
    events = [
        {
            "type": "run_start",
            "run_id": "gp-precision",
            "algorithm": "gp",
            "benchmark": "nguyen7",
            "config": {"benchmark_params": params, "algorithm_params": algorithm},
        },
        {"type": "generation_end", "island_id": 0, "generation": 0, "best_individual_id": "leader", "best_fitness": evaluation["fitness"]},
    ]
    config = Config(birch=True, reference_sampling=ReferenceSamplingConfig(starts=2, trials_per_start=2))

    def analyze(evaluation):
        if not stream:
            return cluster_run([evaluation], events, config)
        worker = ClusterStream(config)
        worker.cluster([evaluation], events)
        return worker.finish()

    legacy = analyze(evaluation)
    exact = analyze({**evaluation, "gp_exact_constants": [[0, value]]})
    assert legacy.graph.model_dump_json() == exact.graph.model_dump_json()
    assert legacy.lon is not None and legacy.lon.reference is None and legacy.lon.trajectory is None
    assert exact.lon is not None and exact.lon.reference is not None
    assert exact.lon.trajectory is not None and exact.lon.trajectory.checkpoints[0].node_id is not None


def test_restore_gp_constants_matches_numeric_leaves_in_prefix_order():
    point = "add(div(x1,0.333333),add(1.5,-1.23457e-11))"
    value = -1.234567890123e-11
    assert restore_constants(point, [[0, 1 / 3], [2, value]]) == f"add(div(x1,{1 / 3!r}),add(1.5,{value!r}))"
    assert restore_constants("0.333333", [[0, 1 / 3]]) == repr(1 / 3)
    assert restore_constants(point, None) == point


@pytest.mark.parametrize("corrections", [{}, [0], [[True, 1 / 3]], [[1, 1 / 3]], [[0, float("nan")]], [[0, 2]], [[0, 1 / 3], [0, 1 / 3]]])
def test_restore_gp_constants_rejects_malformed_corrections(corrections):
    with pytest.raises((TypeError, ValueError), match="GP constant"):
        restore_constants("add(x,0.333333)", corrections)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("matching_asset", [False, True])
def test_reference_uses_the_existing_tsp_run_records(stream, matching_asset):
    digest = "e103100c1cf31dfc06be95a9d04011b5a8753bb65a3339594ca34404e574bdf5"
    params = {"instance_file": "benchmarks/data/tsp/kroA100.tsp"}
    instance = reference_instance("tsp", params, {}, digest)
    assert instance is not None
    objective = landscape_for(instance["snapshot"], False)
    assert objective is not None
    tour = list(objective.nearest_neighbor(0))
    evaluation = {
        "individual_id": "leader",
        "island_id": 0,
        "seq": 0,
        "eval_index": 0,
        "generation": 0,
        "t_wall": 0,
        "fitness": objective.score(tuple(tour)),
        "parent_ids": [],
        "genome_encoding": "permutation",
        "genome_repr_mode": "full",
        "genome_repr": tour,
        "genome_hash": "leader",
    }
    events = [
        {
            "type": "run_start",
            "run_id": "original-runner",
            "algorithm": "ga",
            "benchmark": "tsp",
            "config": {"benchmark_params": params},
            "datasets": {"instance_sha256": digest if matching_asset else "0" * 64},
        },
        {"type": "generation_end", "island_id": 0, "generation": 0, "best_individual_id": "leader", "best_fitness": evaluation["fitness"]},
    ]
    config = Config(birch=True, tsp_reference=TSPReferenceConfig(random_starts=1, nearest_neighbor_starts=0, trials_per_start=1))
    if stream:
        worker = ClusterStream(config)
        worker.cluster([evaluation], events)
        result = worker.finish()
    else:
        result = cluster_run([evaluation], events, config)
    assert result.lon is not None
    if matching_asset:
        assert result.lon.target == 21282
        assert result.lon.reference is not None
        assert result.lon.trajectory is not None and result.lon.trajectory.checkpoints[0].node_id is not None
    else:
        assert result.lon.target is None
        assert result.lon.reference is None
        assert result.lon.trajectory is None


def row(identifier, island, index, seq, tour, parents=()):
    return {
        "individual_id": identifier,
        "island_id": island,
        "seq": seq,
        "eval_index": index,
        "generation": index,
        "t_wall": seq + island * 0.01,
        "fitness": sum(COST[a][b] for a, b in zip(tour, tour[1:] + tour[:1], strict=True)),
        "parent_ids": list(parents),
        "genome_encoding": "permutation",
        "genome_repr_mode": "full",
        "genome_repr": tour,
        "genome_hash": "-".join(map(str, tour)),
    }


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "reference_settings",
    [DEFAULT_TSP_REFERENCE, TSPReferenceConfig(random_starts=2, nearest_neighbor_starts=3, trials_per_start=4, seed=7, perturbations_per_trial=2)],
)
def test_lon_uses_raw_optima_and_exact_cluster_membership(stream, reference_settings):
    rows = [
        row("source", 0, 0, 0, MID),
        row("optimal-source", 0, 1, 1, BEST),
        row("receiver-before", 1, 0, 0, ROUGH),
        row("arrived", 1, 1, 1, MID, ("source",)),
        row("optimal-arrival", 1, 2, 2, BEST, ("optimal-source",)),
        row("best-follow", 1, 3, 4, BEST, ("arrived",)),
        row("worse-descendant", 1, 4, 5, ROUGH, ("best-follow",)),
    ]
    events = [
        {
            "type": "run_start",
            "run_id": "lon-local",
            "algorithm": "ga",
            "benchmark": "tsp",
            "datasets": {"known_optimum": 6, "landscape": {"neighborhood": "symmetric-2-opt", "distances": COST}},
        },
        {
            "type": "migration_arrive",
            "island_id": 1,
            "seq": 3,
            "t_wall": 3.01,
            "migration_id": "transfer",
            "source_island": 0,
            "dest_island": 1,
            "origin_individual_ids": ["source", "optimal-source"],
            "arrived_individual_ids": ["arrived", "optimal-arrival"],
            "replaced_individual_ids": ["receiver-before"],
        },
        {
            "type": "generation_end",
            "island_id": 1,
            "generation": 4,
            "best_individual_id": "worse-descendant",
            "best_fitness": rows[-1]["fitness"],
        },
    ]
    config = Config(birch=True, birch_threshold=10, tsp_reference=reference_settings)
    if stream:
        worker = ClusterStream(config)
        worker.cluster(rows, events)
        result = worker.finish()
    else:
        result = cluster_run(rows, events, config)
    lon = result.lon
    assert lon is not None
    assert lon.target == 6 and lon.best_fitness == 6
    assert lon.target_evaluations == 2 and lon.target_copy_evaluations == 1
    assert lon.local_checked == 5 and lon.local_evaluations == 2 and lon.local_optima == 1
    assert lon.target_clusters == result.graph.nodes.id
    assert result.graph.nodes.genome_hash == [rows[0]["genome_hash"], rows[2]["genome_hash"]]
    assert lon.reference is not None
    assert lon.tsp_reference == reference_settings
    plan = lon.reference.sampling_plan
    assert plan is not None
    assert plan.seed == reference_settings.seed
    assert plan.perturbations_per_trial == reference_settings.perturbations_per_trial
    assert plan.local_search_timing == "after_trial"
    assert (
        f"{reference_settings.random_starts} random and {reference_settings.nearest_neighbor_starts} nearest-neighbor starts" in lon.reference.method
    )
    assert f"{reference_settings.trials_per_start} trials per start" in lon.reference.method
    if reference_settings != DEFAULT_TSP_REFERENCE:
        assert f"seed {reference_settings.seed}" in lon.reference.method
    assert {node.fitness for node in lon.reference.nodes if node.category == "global"} == {6}
    assert lon.reference_optima_reached == 1
    assert lon.copy_count == 2
    assert lon.island is not None
    assert lon.island.recorded_copies == 2
    assert lon.island.projected_copies == lon.island.same_basin_copies == 2
    assert lon.island.observations.projected_replacements == 1
    assert lon.island.escape is not None
    assert lon.island.escape.tested_sources == [lon.island.nodes[0].id]
    assert lon.island.escape.returned_to_source + lon.island.escape.non_improving == lon.island.escape.trials_per_source
    first, second = lon.copies
    assert first.same_genome and second.same_genome
    assert first.before is not None and second.before is not None
    assert first.before.id == second.before.id == "receiver-before"
    assert first.before_source == second.before_source == "historical_best"
    assert first.arrival.target_hit is False and second.arrival.target_hit is True
    assert first.before.target_hit is False
    assert first.follow_up is not None and first.follow_up.id == "best-follow"
    assert first.follow_up.target_hit is True
    assert [point.id for point in first.path] == ["arrived", "best-follow"]
    assert first.follow_up.cluster in lon.local_clusters


@pytest.mark.parametrize("stream", [False, True])
def test_ackley_target_requires_the_origin_and_accepts_runner_roundoff(stream):
    encoded_origin = {"x": [0.0, 0.0], "velocity": [1.0, 0.0]}
    rows = [
        dict(row("origin", 0, 0, 0, BEST), genome_repr=encoded_origin, fitness=4.440892098500626e-16),
        dict(row("nearby", 1, 0, 0, BEST), genome_repr={"x": [1e-16, 0.0], "velocity": [0.0, 0.0]}, fitness=0.0),
        dict(row("arrival", 1, 1, 1, BEST), genome_repr=encoded_origin, fitness=4.440892098500626e-16, parent_ids=["origin"]),
    ]
    for evaluation in rows:
        evaluation["genome_encoding"] = "real_vector_velocity"
        evaluation["genome_hash"] = evaluation["individual_id"]
    events = [
        {
            "type": "run_start",
            "run_id": "ackley-target-hit",
            "algorithm": "pso",
            "benchmark": "ackley",
            "datasets": {"known_optimum": 0, "landscape": {"lower": [-32.0, -32.0]}},
        },
        {
            "type": "migration_arrive",
            "island_id": 1,
            "seq": 2,
            "t_wall": 2.0,
            "origin_individual_ids": ["origin"],
            "arrived_individual_ids": ["arrival"],
        },
    ]
    config = Config(birch=True)
    if stream:
        worker = ClusterStream(config)
        worker.cluster(rows, events)
        result = worker.finish()
    else:
        result = cluster_run(rows, events, config)
    assert result.lon is not None
    assert result.lon.best_fitness == 0.0
    assert result.lon.target_evaluations == result.lon.target_copy_evaluations == 1
    [copy] = result.lon.copies
    assert copy.arrival.target_hit is True
    assert copy.before is not None and copy.before.target_hit is False
    assert result.lon.target_clusters


def test_unsupported_landscape_keeps_only_certified_result_evidence():
    result = cluster_run(
        [row("best", 0, 0, 0, BEST)],
        [{"type": "run_start", "run_id": "old", "algorithm": "ga", "benchmark": "tsp", "datasets": {"known_optimum": 6}}],
        Config(birch=True),
    )
    assert result.lon is not None
    assert result.lon.target_evaluations == 1
    assert result.lon.reference is None
    assert result.lon.local_checked == 0


@pytest.mark.parametrize("stream", [False, True])
def test_rastrigin_reference_checks_evaluations_and_projects_copies(stream):
    from archipelago.rastrigin import model, rastrigin_id, rastrigin_key, sample_rastrigin

    metadata = {"neighborhood": "separable-rastrigin", "shift": [2.0, -3.0], "lower": [-8.0, -8.0], "upper": [8.0, 8.0]}
    key = rastrigin_key(metadata, False)
    assert key is not None
    landscape = model(*key)
    global_id = rastrigin_id(landscape.basin(landscape.shift * 0))

    def evaluation(identifier, island, index, point, parents=()):
        data = row(identifier, island, index, index, [0, 1], parents)
        return {
            **data,
            "fitness": landscape.score(point - landscape.shift),
            "genome_repr": point.tolist(),
            "genome_encoding": "real_vector",
        }

    near = landscape.shift + [0.2, -0.1]
    before = landscape.shift + [1.1, -1.2]
    evaluations = [
        evaluation("source", 0, 0, near),
        evaluation("before", 1, 0, before),
        evaluation("arrival", 1, 1, near, ("source",)),
        dict(evaluation("known", 1, 2, landscape.shift, ("arrival",)), seq=3, t_wall=3.01),
    ]
    events = [
        {
            "type": "run_start",
            "run_id": "rastrigin",
            "algorithm": "de",
            "benchmark": "shifted_rotated",
            "datasets": {"known_optimum": 0.0, "landscape": metadata, "instance_sha256": "fixed-instance"},
        },
        {
            "type": "migration_arrive",
            "migration_id": "copy",
            "island_id": 1,
            "seq": 2,
            "t_wall": 2.01,
            "source_island": 0,
            "dest_island": 1,
            "origin_individual_ids": ["source"],
            "arrived_individual_ids": ["arrival"],
        },
    ]
    sampling = ReferenceSamplingConfig(starts=5, trials_per_start=9, seed=917, perturbations_per_trial=3)
    config = Config(birch=True, reference_sampling=sampling)
    if stream:
        worker = ClusterStream(config)
        worker.cluster(evaluations, events)
        lon = worker.finish().lon
    else:
        lon = cluster_run(evaluations, events, config).lon
    assert lon is not None and lon.reference is not None
    plan = lon.reference.sampling_plan
    assert plan is not None and plan.seed == 917 and plan.perturbations_per_trial == 3
    assert plan.schedule_version == "v1"
    assert plan.local_search_timing == "after_each_move"
    assert sum(batch.starts for batch in plan.batches) == 5
    assert {batch.trials_per_start for batch in plan.batches} == {9}
    assert "seed 917" in lon.reference.method
    assert lon.local_checked == 3 and lon.local_optima == 1 and lon.reference_optima_reached == 1
    assert lon.copies[0].arrival.basin == global_id
    assert lon.copies[0].arrival.basin_fitness == 0
    assert lon.copies[0].arrival.fitness > 0
    assert lon.instance == "fixed-instance"
    reference = sample_rastrigin(key, 0)
    assert reference.edges
    nodes = {node.id: node for node in reference.nodes}
    assert nodes[global_id].category == "global"
    assert all(nodes[b].fitness < nodes[a].fitness and weight > 0 for a, b, weight in reference.edges)
    assert all(node.strength == sum(w for _, dest, w in reference.edges if dest == node.id) for node in reference.nodes)


def test_wide_rastrigin_reference_samples_intermediate_transitions():
    from archipelago.rastrigin import sample_rastrigin

    reference = sample_rastrigin(((0.0,) * 10, (-100.0,) * 10, (100.0,) * 10), 0.0)
    plan = reference.sampling_plan
    assert plan is not None and plan.schedule_version == "v1"
    assert [(batch.starts, batch.trials_per_start) for batch in plan.batches] == [(3, 512), (5, 384), (6, 256), (8, 192), (12, 128), (10, 64)]
    scores = {node.id: node.fitness for node in reference.nodes}
    for threshold in (100.0, 1000.0, 5000.0):
        assert any(scores[b] < threshold <= scores[a] for a, b, _ in reference.edges)
