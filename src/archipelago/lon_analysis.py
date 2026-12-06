"""Attach raw evaluation and copy evidence to the final STN membership."""

from collections.abc import Iterable, Iterator
from dataclasses import replace
from itertools import groupby
from math import isclose, isfinite
from typing import Literal

from .config import DEFAULT_REFERENCE_SAMPLING, DEFAULT_TSP_REFERENCE, ReferenceSamplingConfig, TSPReferenceConfig
from .encoding.features import DECODE_ERRORS
from .encoding.genome import REAL_VECTOR, REAL_VECTOR_SIGMA, REAL_VECTOR_VELOCITY, decode, position
from .escape_lon import build_escape_lon
from .graph.state import GraphState
from .island_lon import Basin, build_island_lon
from .lon_adapter import adapter_for
from .lon_comparison import compare_lons, reference_topology
from .models import LonAnalysis, LonCopy, LonExperiment, LonPoint
from .records import Evaluation, RunMeta, _config_id, pre_receipt_leader
from .reference_instances import reference_instance
from .trajectory_lon import build_trajectory

_EXHAUSTIVE_LOCAL_AUDIT_LIMIT = 2000


def _target_hit(meta: RunMeta, row: Evaluation, target: float | None) -> bool:
    if meta.benchmark.casefold() != "ackley" or target != 0:
        return row.fitness == target
    # The floating-point Ackley formula can return a nonzero residual even at the exact origin.
    if not isclose(row.fitness, 0.0, rel_tol=0.0, abs_tol=1e-12):
        return False
    if row.genome_encoding not in (REAL_VECTOR, REAL_VECTOR_VELOCITY, REAL_VECTOR_SIGMA):
        return False
    try:
        coordinates = position(decode(row.genome_repr, row.genome_repr_mode, row.genome_encoding), row.genome_encoding)
    except DECODE_ERRORS:
        return False
    bounds = meta.landscape.get("lower")
    return (
        isinstance(coordinates, list)
        and bool(coordinates)
        and (not isinstance(bounds, list) or len(coordinates) == len(bounds))
        and all(type(value) in (int, float) and value == 0 for value in coordinates)
    )


def _island_rows(
    rows: list[Evaluation], by_id: dict[str, Evaluation], migration: dict[str, str], sign: int
) -> Iterator[tuple[Evaluation, dict[str, tuple[Evaluation, str]]]]:
    recipients = {by_id[identifier].island_id for identifier in migration if identifier in by_id}
    for island, group in groupby(rows, key=lambda row: row.island_id):
        descendants: dict[str, tuple[Evaluation, str]] = {}
        if island not in recipients:
            for row in group:
                yield row, descendants
            continue
        island_rows = list(group)
        for row in reversed(island_rows):
            if row.individual_id in migration:
                continue
            best, _ = descendants.get(row.individual_id, (row, ""))
            if (sign * row.fitness, row.eval_index) <= (sign * best.fitness, best.eval_index):
                best = row
            for parent_id in row.parent_ids:
                parent = by_id.get(parent_id)
                if parent is None or parent.island_id != island or parent.eval_index >= row.eval_index:
                    continue
                current = descendants.get(parent_id)
                if current is None or (sign * best.fitness, best.eval_index) < (sign * current[0].fitness, current[0].eval_index):
                    descendants[parent_id] = best, row.individual_id
        for row in island_rows:
            yield row, descendants
        descendants.clear()


def build_lon(
    meta: RunMeta,
    evaluations: Iterable[Evaluation],
    state: GraphState,
    pairs: Iterable[tuple[str, str]],
    tsp_reference: TSPReferenceConfig = DEFAULT_TSP_REFERENCE,
    reference_sampling: ReferenceSamplingConfig = DEFAULT_REFERENCE_SAMPLING,
) -> LonAnalysis:
    sign = -1 if meta.maximising else 1
    # The stream supplies raw ordered arrival pairs separately from its finalized metadata.
    arrivals = tuple(dict.fromkeys(pairs))
    migration = {arrival: source for source, arrival in arrivals}
    rows = sorted(
        (row for row in evaluations if isfinite(row.fitness)),
        key=lambda row: (row.island_id, row.eval_index, row.seq),
    )
    recovered = None
    if not meta.landscape and meta.reference_benchmark_params is not None:
        recovered = reference_instance(meta.benchmark, meta.reference_benchmark_params, meta.reference_algorithm_params, meta.instance)
    if recovered is not None:
        snapshot = recovered["snapshot"]
        candidate = replace(meta, landscape=snapshot, known_optimum=recovered["target"], landscape_id=_config_id(snapshot, set()))
        adapter = adapter_for(candidate, tsp_reference, reference_sampling)
        # Some stock instances have no file digest in older logs. Check the recorded scores before using the snapshot.
        if adapter is not None and rows and all(adapter.exact(row) is not None for row in rows[:8]):
            meta = candidate
        else:
            adapter = None
            # A generic error floor is not a known optimum for real regression data.
            if recovered["target"] is None:
                meta = replace(meta, known_optimum=None)
    else:
        adapter = adapter_for(meta, tsp_reference, reference_sampling)
    target = meta.known_optimum
    if target is None or type(target) not in (int, float) or not isfinite(target):
        target = None
    audit_all_locals = bool(adapter and adapter.audit_all)
    if recovered is not None and len(rows) > _EXHAUSTIVE_LOCAL_AUDIT_LIMIT:
        audit_all_locals = False
    by_id = {row.individual_id: row for row in rows}

    def cluster(identifier: str) -> int | None:
        row_index = state.row_of.get(identifier)
        if row_index is None:
            return None
        node = int(state.row_node[row_index])
        return node if state.alive[node] else None

    projected: dict[str, Basin | None] = {}
    # The runner's hash rounds continuous locations. Require an exact representation and score match to reuse a basin.
    projection_cache: dict[tuple[str, str, str, float], tuple[Evaluation, Basin | None]] = {}

    def project_row(row: Evaluation) -> Basin | None:
        if adapter and row.individual_id not in projected:
            key = row.genome_encoding, row.genome_repr_mode, row.genome_hash, row.fitness
            previous = projection_cache.get(key)
            if previous is not None and previous[0].genome_repr == row.genome_repr and previous[0].gp_exact_constants == row.gp_exact_constants:
                basin = previous[1]
            else:
                basin = adapter.project(row)
                projection_cache[key] = row, basin
            projected[row.individual_id] = basin
        return projected.get(row.individual_id)

    def point(row: Evaluation, project: bool = False) -> LonPoint:
        basin = project_row(row) if project else None
        return LonPoint(
            id=row.individual_id,
            island=row.island_id,
            evaluation=row.eval_index + 1,
            generation=row.generation,
            fitness=row.fitness,
            cluster=cluster(row.individual_id),
            basin=basin.id if basin else None,
            basin_fitness=basin.fitness if basin else None,
            target_hit=_target_hit(meta, row, target) if project and target is not None else None,
        )

    best_by_island: dict[int, Evaluation] = {}
    best_before: dict[tuple[int, str], Evaluation | None] = {}
    hits, target_copies, local_hits, checked = 0, 0, 0, 0
    target_clusters, local_clusters = set(), set()
    local_optima: set[str] = set()
    copies = []
    for row, descendants in _island_rows(rows, by_id, migration, sign):
        identifier = row.individual_id
        node = cluster(identifier)
        if _target_hit(meta, row, target):
            if identifier in migration:
                target_copies += 1
            else:
                hits += 1
            if node is not None:
                target_clusters.add(node)
        if adapter and audit_all_locals and identifier not in migration and (local_id := adapter.exact(row)) is not None:
            checked += 1
            if local_id:
                local_hits += 1
                local_optima.add(local_id)
                if node is not None:
                    local_clusters.add(node)

        previous = best_by_island.get(row.island_id)
        if identifier in migration:
            source = by_id.get(migration[identifier])
            transfer = meta.migration_ids.get(identifier, identifier)
            before_source: Literal["receiver_leader", "historical_best"] | None = None
            receipt = meta.migration_checkpoints.get(identifier)
            if receipt and (receipt.pre_best_recorded or receipt.pre_best_id is not None):
                before = pre_receipt_leader(receipt, row, by_id)
                if before is not None:
                    before_source = "receiver_leader"
            else:
                before = best_before.setdefault((row.island_id, transfer), previous)
                if before is not None:
                    before_source = "historical_best"
            follow = descendants.get(identifier)
            path = [point(row)]
            cursor = identifier
            while follow is not None and cursor != follow[0].individual_id and cursor in descendants and len(path) < 32:
                cursor = descendants[cursor][1]
                next_point = point(by_id[cursor])
                if next_point.cluster != path[-1].cluster or (follow is not None and cursor == follow[0].individual_id):
                    path.append(next_point)
            same_genome = None
            if source is not None and row.genome_encoding == source.genome_encoding:
                try:

                    def location(evaluation: Evaluation):
                        return position(
                            decode(evaluation.genome_repr, evaluation.genome_repr_mode, evaluation.genome_encoding), evaluation.genome_encoding
                        )

                    same_genome = location(source) == location(row)
                except DECODE_ERRORS:
                    pass
            copies.append(
                LonCopy(
                    id=identifier,
                    transfer=transfer,
                    source=point(source, True) if source else None,
                    arrival=point(row, True),
                    before=point(before, True) if before else None,
                    before_source=before_source,
                    follow_up=point(follow[0], True) if follow else None,
                    path=path,
                    same_genome=same_genome,
                )
            )
        if previous is None or sign * row.fitness < sign * previous.fitness:
            best_by_island[row.island_id] = row
    best = min(rows, key=lambda row: sign * row.fitness, default=None)
    reference = island = trajectory = comparison = topology = None
    if adapter is not None:
        trajectory, windows = build_trajectory(meta, by_id, arrivals, project_row, cluster, target)
        if trajectory is None or (recovered is None and not meta.leader_migrant_ancestors):
            island = build_island_lon(rows, arrivals, project_row, target, meta)
            if island is not None:
                expressions = {basin.id: basin.expression for basin in projected.values() if basin and basin.expression is not None}
                island.escape = build_escape_lon(island, adapter.escape, meta.maximising, target, expressions)
        topology = reference_topology(adapter.reference(target), target, meta.maximising, adapter.coordinate_epsilon)
        reference = topology.graph
        if trajectory is not None:
            cluster_basins = (
                (node, basin.id) for identifier, basin in projected.items() if basin is not None and (node := cluster(identifier)) is not None
            )
            comparison = compare_lons(trajectory, topology, windows, meta.maximising, cluster_basins)
    if adapter and not audit_all_locals:
        for identifier, basin in projected.items():
            if basin is None or identifier in migration:
                continue
            checked += 1
            row = by_id[identifier]
            if local_id := adapter.exact(row):
                local_hits += 1
                local_optima.add(local_id)
                if (node := cluster(identifier)) is not None:
                    local_clusters.add(node)
    return LonAnalysis(
        target=target,
        best_fitness=best.fitness if best else None,
        best_cluster=cluster(best.individual_id) if best else None,
        target_evaluations=hits,
        target_copy_evaluations=target_copies,
        target_clusters=sorted(target_clusters),
        local_checked=checked,
        local_audit_sampled=bool(adapter and not audit_all_locals),
        local_evaluations=local_hits,
        local_optima=len(local_optima),
        local_clusters=sorted(local_clusters),
        reference=reference,
        tsp_reference=adapter.tsp_reference if adapter else None,
        island=island,
        reference_optima_reached=len({topology.aliases[node] for node in local_optima if node in topology.aliases}) if topology and checked else None,
        copies=copies,
        copy_count=len(migration),
        instance=meta.instance,
        trajectory=trajectory,
        comparison=comparison,
        experiment=LonExperiment(
            seed=meta.experiment_seed,
            search_config_id=meta.search_config_id,
            migration_config_id=meta.migration_config_id,
            landscape_id=meta.landscape_id,
        )
        if trajectory is not None
        else None,
    )
