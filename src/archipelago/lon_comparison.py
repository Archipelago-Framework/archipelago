"""Reference topology and comparison metrics. Neither depends on how the island graph was sampled."""

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

from .landscape import assemble_reference
from .models import (
    ActiveLonFunnels,
    LonBasinAlignment,
    LonComparison,
    LonComparisonMetrics,
    LonMigrationObservation,
    LonMigrationOutcome,
    LonReference,
    LonReferenceMembership,
    LonReferenceMetrics,
    TrajectoryLon,
    TrajectoryLonEdge,
)


@dataclass(frozen=True)
class ReferenceTopology:
    graph: LonReference
    aliases: dict[str, str]
    membership: dict[str, LonReferenceMembership]
    metrics: LonReferenceMetrics
    neutral_evidence: list[tuple[str, str, int]] | None
    target: float | None


def _neutral_aliases(nodes: Iterable[str], edges: list[tuple[str, str, int]], compress: bool) -> dict[str, str]:
    parent = {node: node for node in nodes}

    def root(node: str) -> str:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    if compress:
        for a, b, _ in edges:
            left, right = sorted((root(a), root(b)))
            parent[right] = left
    return {node: root(node) for node in parent}


def reference_topology(graph: LonReference, target: float | None, maximising: bool, coordinate_epsilon: float | None) -> ReferenceTopology:
    scores = {node.id: node.fitness for node in graph.nodes}
    neutral = [
        (a, b, weight)
        for a, b, weight in graph.neutral_edges or ()
        if a != b and a in scores and b in scores and scores[a] == scores[b] and weight > 0
    ]
    compress = coordinate_epsilon is None
    aliases = _neutral_aliases(scores, neutral, compress)
    components = {aliases[key]: value for key, value in scores.items()}
    direction = 1 if maximising else -1
    improving: Counter[tuple[str, str]] = Counter()
    for a, b, weight in graph.edges:
        if a in scores and b in scores and direction * (scores[b] - scores[a]) > 0:
            improving[aliases[a], aliases[b]] += weight
    sinks = components.keys() - {source for source, _ in improving}
    predecessors: dict[str, set[str]] = defaultdict(set)
    for a, b in improving:
        predecessors[b].add(a)
    if not compress:
        for a, b, _ in neutral:
            predecessors[b].add(a)

    memberships: dict[str, set[str]] = defaultdict(set)
    for sink in sorted(sinks):
        pending = [sink]
        while pending:
            node = pending.pop()
            if sink in memberships[node]:
                continue
            memberships[node].add(sink)
            pending.extend(predecessors[node])
    members = {
        node: LonReferenceMembership(
            is_sink=node in sinks, is_global=None if target is None else score == target, funnel_ids=sorted(memberships[node])
        )
        for node, score in components.items()
    }

    if len(components) < len(scores):
        graph = assemble_reference(
            components,
            improving,
            str,
            graph.method + " · sampled neutral optima compressed",
            target,
            neutral=Counter(),
            sampling_plan=graph.sampling_plan,
        )
    # Keep the display category consistent with the reachability of the sampled reference edges.
    global_sinks = {sink for sink in sinks if members[sink].is_global}
    updated = [
        node.model_copy(update={"category": "global_funnel"})
        if node.category != "global" and global_sinks.intersection(members[node.id].funnel_ids)
        else node
        for node in graph.nodes
    ]
    graph = graph.model_copy(update={"nodes": updated})
    neutral_nodes = len({node for a, b, _ in neutral for node in (a, b)})
    best_sink = max((direction * components[sink] for sink in sinks), default=None)
    return ReferenceTopology(
        graph,
        aliases,
        members,
        LonReferenceMetrics(
            node_count=len(components),
            funnel_count=len(sinks),
            global_funnel_incoming_strength=sum(weight for (_, destination), weight in improving.items() if destination in global_sinks),
            neutrality_ratio=neutral_nodes / len(scores) if graph.neutral_edges is not None and scores else None,
            identity_rule="canonical_discrete_optimum" if coordinate_epsilon is None else "canonical_continuous_optimum",
            neutral_compression=compress,
            coordinate_epsilon=coordinate_epsilon,
            neutral_nodes=neutral_nodes if graph.neutral_edges is not None else None,
            precompression_node_count=len(scores),
            best_sampled_sink_ids=sorted(sink for sink in sinks if direction * components[sink] == best_sink),
        ),
        neutral if graph.neutral_edges is not None else None,
        target,
    )


def _single_funnel(alignment: dict[str, LonBasinAlignment], node: str | None) -> str | None:
    mapped = alignment.get(node) if node is not None else None
    return mapped.funnel_ids[0] if mapped is not None and len(mapped.funnel_ids) == 1 else None


def _migration_outcome(
    record: LonMigrationObservation, alignment: dict[str, LonBasinAlignment], fitness: dict[str, float], maximising: bool
) -> LonMigrationOutcome:
    before, after = record.pre_node, record.post_node
    if record.reason or record.migrant_ancestry_retained is None or before is None or after is None:
        return LonMigrationOutcome(outcome="unresolved")
    if not record.migrant_ancestry_retained:
        return LonMigrationOutcome(outcome="absorbed")
    if before == after:
        return LonMigrationOutcome(outcome="retained_same_basin")
    old, new = _single_funnel(alignment, before), _single_funnel(alignment, after)
    if old is None or new is None:
        return LonMigrationOutcome(outcome="unresolved")
    if old != new:
        if record.post_individual_id == record.event_id and after == record.migrant_lo:
            subtype = "direct_takeover"
        elif record.migrant_recombination_observed and after != record.migrant_lo:
            subtype = "recombinant_discovery"
        else:
            subtype = "descendant_discovery"
        return LonMigrationOutcome(outcome="exploration", subtype=subtype)
    better = fitness[after] > fitness[before] if maximising else fitness[after] < fitness[before]
    return LonMigrationOutcome(outcome="exploitation" if better else "disruptive_or_neutral")


def _outcome_counts(outcomes: Iterable[LonMigrationOutcome]) -> dict[str, int]:
    counts: dict[str, int] = dict.fromkeys(
        ("absorbed", "retained_same_basin", "exploitation", "exploration", "disruptive_or_neutral", "unresolved"), 0
    )
    for outcome in outcomes:
        counts[outcome.outcome] += 1
    return counts


def _active_funnels(trajectory: TrajectoryLon, alignment: dict[str, LonBasinAlignment], reference: ReferenceTopology) -> list[ActiveLonFunnels]:
    samples: dict[int, dict[int, str | None]] = defaultdict(dict)
    for checkpoint in trajectory.checkpoints:
        samples[checkpoint.generation][checkpoint.island] = _single_funnel(alignment, checkpoint.node_id)
    active = []
    for generation, islands in sorted(samples.items()):
        known = [islands.get(island) for island in trajectory.expected_islands]
        mapped = [value for value in known if value is not None]
        distinct = set(mapped)
        complete = len(mapped) == len(known)
        common = next(iter(distinct)) if complete and len(distinct) == 1 else None
        global_sink = reference.membership[common].is_global if common is not None else None
        active.append(
            ActiveLonFunnels(
                generation=generation,
                count=len(distinct) if complete else None,
                mapped_islands=len(mapped),
                total_islands=len(known),
                common_funnel_id=common,
                suboptimal_synchronization=(not global_sink if global_sink is not None else None),
            )
        )
    return active


def _crossings(edges: list[TrajectoryLonEdge], alignment: dict[str, LonBasinAlignment]) -> tuple[int, int, int]:
    crossing, unmapped = 0, 0
    # The metric counts distinct typed transitions per island pair. Different migrants can support the same transition.
    distinct = {(edge.src_node, edge.dst_node, edge.island_src, edge.island_dst) for edge in edges}
    for source, target, _, _ in distinct:
        a, b = _single_funnel(alignment, source), _single_funnel(alignment, target)
        if a is None or b is None:
            unmapped += 1
        elif a != b:
            crossing += 1
    return crossing, unmapped, len(distinct) - unmapped


def compare_lons(
    trajectory: TrajectoryLon,
    reference: ReferenceTopology,
    windows: dict[int, list[LonMigrationObservation]],
    maximising: bool,
    cluster_basins: Iterable[tuple[int, str]],
) -> LonComparison:
    fitness = {**(trajectory.receipt_only_basin_fitness or {}), **{node.id: node.fitness for node in trajectory.nodes}}
    alignment = {}
    for key in fitness:
        alias = reference.aliases.get(key)
        match = reference.membership.get(alias) if alias is not None else None
        alignment[key] = LonBasinAlignment(
            in_ref_lon=match is not None,
            ref_node_id=alias,
            funnel_ids=match.funnel_ids if match else [],
            is_global=match.is_global if match else None,
        )

    outcomes = {record.event_id: _migration_outcome(record, alignment, fitness, maximising) for record in trajectory.migrations}
    outcome_counts = _outcome_counts(outcomes.values())
    evo, unknown_evo, comparable_evo = _crossings(trajectory.evolution_edges, alignment)
    mig, unknown_mig, comparable_mig = _crossings(trajectory.realized_migration_edges, alignment)
    active = _active_funnels(trajectory, alignment, reference)
    graph_alignment = {node.id: alignment[node.id] for node in trajectory.nodes}
    covered_nodes = {item.ref_node_id for item in graph_alignment.values() if item.in_ref_lon}
    covered_funnels = {sink for item in graph_alignment.values() for sink in item.funnel_ids}
    mapped_nodes = sum(item.in_ref_lon for item in graph_alignment.values())
    target = reference.target
    dwell = [fitness[point.node_id] for point in trajectory.checkpoints if point.node_id is not None and target is not None]
    direction = 1 if maximising else -1
    target_tolerance = 1e-9
    suboptimal = sum(direction * (target - score) > target_tolerance for score in dwell) if target is not None else 0
    response_changes = [
        record
        for record in trajectory.migrations
        if record.reason is None
        and record.migrant_ancestry_retained is not None
        and record.pre_node is not None
        and record.post_node is not None
        and record.pre_node != record.post_node
    ]
    clusters: dict[int, set[str]] = defaultdict(set)
    for cluster, basin in cluster_basins:
        funnels = clusters[cluster]
        ref_id = reference.aliases.get(basin)
        if ref_id is not None:
            funnels.update(reference.membership[ref_id].funnel_ids)
    return LonComparison(
        reference=reference.metrics,
        reference_membership=reference.membership,
        alignment=alignment,
        metrics=LonComparisonMetrics(
            reference_coverage=len(covered_nodes) / reference.metrics.node_count if reference.metrics.node_count else None,
            funnel_coverage=len(covered_funnels) / reference.metrics.funnel_count if reference.metrics.funnel_count else None,
            suboptimal_dwell_ratio=suboptimal / len(dwell) if dwell else None,
            bridge_ratio=mig / (evo + mig) if evo + mig else None,
            synchronization_generation=next((row.generation for row in active if row.common_funnel_id is not None), None),
            active_funnels=active,
            migration_outcomes=outcome_counts,
            comparable_dwell_steps=len(dwell),
            suboptimal_dwell_checkpoints=suboptimal if dwell else None,
            mapped_basin_share=mapped_nodes / len(graph_alignment) if graph_alignment else None,
            reference_comparable_edges=comparable_evo + comparable_mig,
            observed_basin_change_responses=len(response_changes),
            ancestry_backed_basin_change_responses=sum(record.migrant_ancestry_retained is True for record in response_changes),
            crossing_evolution_edges=evo,
            crossing_migration_edges=mig,
            unmapped_bridge_edges=unknown_evo + unknown_mig,
        ),
        migration_outcomes=outcomes,
        cluster_funnels={cluster: sorted(funnels) for cluster, funnels in sorted(clusters.items())},
        window_sensitivity={
            window: _outcome_counts(_migration_outcome(record, alignment, fitness, maximising) for record in records)
            for window, records in windows.items()
        },
        reference_aliases=reference.aliases,
        reference_neutral_evidence=reference.neutral_evidence,
    )
