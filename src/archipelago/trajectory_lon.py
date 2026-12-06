"""Build a basin-projected or native island trajectory from checkpoints and receipt evidence."""

from bisect import bisect_right
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Literal

from .island_lon import Basin
from .landscape import assemble_reference
from .models import LonCheckpoint, LonMigrationObservation, TrajectoryLon, TrajectoryLonEdge, TrajectoryLonNode
from .records import Evaluation, MigrationCheckpoint, RunMeta, pre_receipt_leader

NOMINAL_WINDOW = 3
SENSITIVITY_WINDOWS = (1, 3, 5)


@dataclass
class BasinVisits:
    basin: Basin
    first_seen: int
    islands: set[int] = field(default_factory=set)
    dwell: Counter[int] = field(default_factory=Counter)

    def visit(self, generation: int, island: int) -> None:
        self.first_seen = min(self.first_seen, generation)
        self.islands.add(island)


def _receipts(meta: RunMeta, rows: dict[str, Evaluation], pairs: Iterable[tuple[str, str]]) -> dict[str, MigrationCheckpoint]:
    receipts = dict(meta.migration_checkpoints)
    for source_id, arrival_id in pairs:
        if arrival_id in receipts:
            continue
        source, arrival = rows.get(source_id), rows.get(arrival_id)
        if source and arrival and source.island_id != arrival.island_id:
            receipts[arrival_id] = MigrationCheckpoint(
                meta.migration_ids.get(arrival_id, arrival_id), arrival.generation, source.island_id, arrival.island_id, None
            )
    return receipts


def _response(
    arrival_id: str,
    receipt: MigrationCheckpoint,
    nominal_window: int,
    meta: RunMeta,
    leaders: dict[tuple[int, int], Evaluation],
    checkpoints: dict[tuple[int, int], LonCheckpoint],
    initial: str | None,
    delivered: str | None,
    receipt_batches: dict[tuple[int, int], set[str]],
    interventions: dict[int, list[int]],
    rows: dict[str, Evaluation],
) -> LonMigrationObservation:
    generation, island = receipt.generation, receipt.target_island
    interval = meta.migration_interval
    window = min(nominal_window, interval - 1) if interval is not None and interval > 1 else None
    later = leaders.get((island, generation + window)) if window is not None else None
    checkpoint = checkpoints.get((island, generation + window)) if window is not None else None
    following = checkpoint.node_id if checkpoint is not None else None
    ancestry: bool | None = None
    recombined = False
    reason: str | None = None
    if window is None:
        reason = "response_window_unavailable"
    elif len(receipt_batches[island, generation]) > 1:
        reason = "concurrent_deliveries"
    else:
        changes = interventions[island]
        next_index = bisect_right(changes, generation)
        if next_index < len(changes) and changes[next_index] <= generation + window:
            reason = "intervening_migration"
        elif later is None:
            reason = "response_checkpoint_unavailable"
        elif initial is None or delivered is None or following is None:
            reason = "basin_evidence_unavailable"
        else:
            ancestors = meta.leader_migrant_ancestors.get((island, generation + window))
            arrival = rows.get(arrival_id)
            if ancestors is not None:
                ancestry = arrival_id in ancestors
                if ancestry and arrival is not None and meta.algorithm in {"ga", "gp"}:
                    _, recombined = _logged_lineage(arrival, later, rows)
            elif meta.copy_migrants is True and arrival is not None:
                if later.individual_id == arrival_id:
                    ancestry = True
                elif later.eval_index < arrival.eval_index:
                    ancestry = False
                elif meta.algorithm in {"ga", "de", "gp"}:
                    # ES can log unused selected parents. PSO logs its current peer instead of the historical best it used.
                    ancestry, recombined = _logged_lineage(arrival, later, rows)
            if ancestry is None:
                reason = "lineage_unavailable"
    return LonMigrationObservation(
        event_id=arrival_id,
        transfer_id=receipt.transfer_id,
        generation=generation,
        source_island=receipt.source_island,
        target_island=island,
        pre_node=initial,
        migrant_lo=delivered,
        post_node=following,
        response_window=window,
        migrant_ancestry_retained=ancestry,
        post_individual_id=later.individual_id if later and reason is None else None,
        migrant_recombination_observed=ancestry is True and meta.algorithm in {"ga", "gp"} and recombined,
        reason=reason,
    )


def _logged_lineage(arrival: Evaluation, leader: Evaluation, rows: dict[str, Evaluation]) -> tuple[bool | None, bool]:
    """Trace recorded same-island parents and check for crossover with an unrelated parent."""
    if arrival.island_id != leader.island_id:
        return None, False
    # A parent evaluated before receipt cannot carry this receiver-side token.
    relevant: dict[str, Evaluation] = {}
    pending = [leader]
    while pending:
        row = pending.pop()
        if row.individual_id in relevant or row.eval_index <= arrival.eval_index:
            continue
        relevant[row.individual_id] = row
        for identifier in row.parent_ids:
            parent = rows.get(identifier)
            if parent and parent.island_id == row.island_id and parent.eval_index < row.eval_index:
                pending.append(parent)

    lineage: dict[str, bool | None] = {arrival.individual_id: True}
    crossed: set[str] = set()
    for row in sorted(relevant.values(), key=lambda item: item.eval_index):
        origins: list[bool | None] = []
        inherited = False
        for identifier in row.parent_ids:
            parent = rows.get(identifier)
            if parent is None or parent.island_id != row.island_id or parent.eval_index >= row.eval_index:
                origins.append(None)
                continue
            origins.append(False if parent.eval_index < arrival.eval_index else lineage.get(identifier))
            inherited |= identifier in crossed
        if True in origins:
            lineage[row.individual_id] = True
        elif None in origins or (not origins and row.operator != "init"):
            lineage[row.individual_id] = None
        else:
            lineage[row.individual_id] = False
        mixed = row.operator in {"crossover", "crossover_mutation"} and True in origins and False in origins
        if mixed or inherited:
            crossed.add(row.individual_id)
    return lineage.get(leader.individual_id), leader.individual_id in crossed


def _edges(observations: dict[tuple[int, int, str, str, str | None], list[int]], edge_type: Literal["evo", "mig"]) -> list[TrajectoryLonEdge]:
    return [
        TrajectoryLonEdge(
            src_node=source,
            dst_node=target,
            edge_type=edge_type,
            weight=len(generations),
            island_src=src_island,
            island_dst=dst_island,
            migrant_lo=migrant,
            gen_timestamps=sorted(generations),
        )
        for (src_island, dst_island, source, target, migrant), generations in sorted(observations.items())
    ]


def build_trajectory(
    meta: RunMeta,
    rows: dict[str, Evaluation],
    pairs: Iterable[tuple[str, str]],
    project: Callable[[Evaluation], Basin | None],
    exact: Callable[[Evaluation], str | None],
    cluster: Callable[[str], int | None],
    target: float | None,
) -> tuple[TrajectoryLon | None, dict[int, list[LonMigrationObservation]]]:
    if not meta.generation_leaders:
        return None, {}

    basins: dict[str, Basin] = {}
    verified: dict[str, Basin | None] = {}

    def project_basin(row: Evaluation | None) -> str | None:
        if row is None:
            return None
        if row.individual_id not in verified:
            basin = project(row)
            if basin is not None and meta.native_local_search and exact(row) != basin.id:
                basin = None
            verified[row.individual_id] = basin
        basin = verified[row.individual_id]
        if basin is None or (basin.vector is None and basin.expression is None):
            return None
        basins.setdefault(basin.id, basin)
        return basin.id

    receipts = _receipts(meta, rows, pairs)
    receipt_batches: dict[tuple[int, int], set[str]] = defaultdict(set)
    for receipt in receipts.values():
        receipt_batches[receipt.target_island, receipt.generation].add(receipt.transfer_id)
    change_points: dict[int, set[int]] = defaultdict(set)
    for island, generation in receipt_batches.keys() | meta.emigration_changes:
        change_points[island].add(generation)
    interventions = {island: sorted(generations) for island, generations in change_points.items()}

    leaders: dict[tuple[int, int], Evaluation] = {}
    checkpoints: dict[tuple[int, int], LonCheckpoint] = {}
    for island, generation in sorted(meta.generation_summaries.keys() | meta.generation_leaders.keys()):
        row = None
        if sample := meta.generation_leaders.get((island, generation)):
            leader = rows.get(sample[0])
            if leader and leader.island_id == island and leader.generation <= generation and leader.fitness == sample[1]:
                row = leader
                leaders[island, generation] = row
        checkpoints[island, generation] = LonCheckpoint(
            island=island,
            generation=generation,
            node_id=project_basin(row),
            cluster_id=cluster(row.individual_id) if row else None,
        )

    # Compare fixed windows on the same logged checkpoints. Only the primary window contributes graph edges.
    windows: dict[int, list[LonMigrationObservation]] = {window: [] for window in SENSITIVITY_WINDOWS}
    for arrival_id, receipt in sorted(receipts.items(), key=lambda item: (item[1].target_island, item[1].generation, item[0])):
        arrival = rows.get(arrival_id)
        if arrival and (arrival.island_id != receipt.target_island or arrival.generation != receipt.generation):
            arrival = None
        before = pre_receipt_leader(receipt, arrival, rows)

        initial, delivered = project_basin(before), project_basin(arrival)
        for window, observations in windows.items():
            observations.append(
                _response(arrival_id, receipt, window, meta, leaders, checkpoints, initial, delivered, receipt_batches, interventions, rows)
            )

    return assemble_trajectory(
        checkpoints,
        basins,
        windows[NOMINAL_WINDOW],
        target,
        mode="native_local_search" if meta.native_local_search else "shadow_local_search",
        expected_islands=sorted(set(range(meta.configured_islands or 0)) | set(meta.started_islands) | {island for island, _ in checkpoints}),
        migration_interval=meta.migration_interval,
        migration_size=meta.migration_size,
    ), windows


def assemble_trajectory(
    checkpoints: dict[tuple[int, int], LonCheckpoint],
    basins: dict[str, Basin],
    observations: list[LonMigrationObservation],
    target: float | None,
    *,
    mode: Literal["native_local_search", "shadow_local_search"],
    expected_islands: list[int],
    migration_interval: int | None,
    migration_size: int | None,
) -> TrajectoryLon | None:
    """Build the graph from projected evidence, without re-running the optimiser."""
    visited: dict[str, BasinVisits] = {}
    evolution: dict[tuple[int, int, str, str, str | None], list[int]] = defaultdict(list)
    migration: dict[tuple[int, int, str, str, str | None], list[int]] = defaultdict(list)
    evolution_steps = self_loops = missing_steps = 0
    previous: dict[int, LonCheckpoint] = {}
    for (island, generation), checkpoint in sorted(checkpoints.items()):
        node = checkpoint.node_id
        last = previous.get(island)
        previous[island] = checkpoint
        if node is not None:
            record = visited.setdefault(node, BasinVisits(basins[node], generation))
            record.visit(generation, island)
            record.dwell[island] += 1
        if last is None:
            continue
        if generation != last.generation + 1 or last.node_id is None or node is None:
            missing_steps += 1
            continue
        evolution_steps += 1
        if last.node_id == node:
            self_loops += 1
        else:
            evolution[island, island, last.node_id, node, None].append(generation)

    for observation in observations:
        before, after = observation.pre_node, observation.post_node
        if before is None or after is None or before == after or observation.migrant_ancestry_retained is not True:
            continue
        if observation.reason is not None or observation.response_window is None or after not in visited:
            continue
        destination = observation.target_island
        generation = observation.generation + observation.response_window
        # The pre-receipt leader is real evidence even if it falls between sampled checkpoints.
        record = visited.setdefault(before, BasinVisits(basins[before], observation.generation))
        record.visit(observation.generation, destination)
        migration[observation.source_island, destination, before, after, observation.migrant_lo].append(generation)

    def aggregate(edges: dict[tuple[int, int, str, str, str | None], list[int]]) -> Counter[tuple[str, str]]:
        counts: Counter[tuple[str, str]] = Counter()
        for (_, _, source, destination, _), generations in edges.items():
            counts[source, destination] += len(generations)
        return counts

    if not visited:
        return None
    evolution_counts = aggregate(evolution)
    migration_counts = aggregate(migration)
    method = "Logged native local-search leaders" if mode == "native_local_search" else "Island generation leaders projected by shadow local search"
    graph = assemble_reference(
        {key: entry.basin.fitness for key, entry in visited.items()}, evolution_counts + migration_counts, str, method, target, observed=True
    )
    nodes = []
    for node in graph.nodes:
        entry = visited[node.id]
        vector = list(entry.basin.vector) if entry.basin.vector is not None else entry.basin.expression
        assert vector is not None
        nodes.append(
            TrajectoryLonNode(
                **node.model_dump(),
                lo_vector=vector,
                first_seen_gen=entry.first_seen,
                visiting_islands=sorted(entry.islands),
                total_dwell_gens=sum(entry.dwell.values()),
                dwell_by_island=dict(sorted(entry.dwell.items())),
            )
        )
    return TrajectoryLon(
        method=method,
        nodes=nodes,
        edges=[(a, b, weight) for (a, b), weight in sorted(evolution_counts.items())],
        mode=mode,
        checkpoints=list(checkpoints.values()),
        evolution_edges=_edges(evolution, "evo"),
        realized_migration_edges=_edges(migration, "mig"),
        migration_edges=[(a, b, weight) for (a, b), weight in sorted(migration_counts.items())],
        migrations=observations,
        evolution_steps=evolution_steps,
        checkpoint_self_loops=self_loops,
        unresolved_checkpoint_pairs=missing_steps,
        receipt_only_basin_fitness={key: basin.fitness for key, basin in basins.items() if key not in visited},
        expected_islands=expected_islands,
        nominal_response_window=NOMINAL_WINDOW,
        migration_interval=migration_interval,
        migration_size=migration_size,
    )
