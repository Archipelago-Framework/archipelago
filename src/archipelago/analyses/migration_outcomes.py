from bisect import bisect_right
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import groupby
from math import isfinite

from ..errors import AnalysisError
from ..models import MigrationOutcomes, UnknownReason
from ..records import Evaluation, RunMeta, pre_receipt_leader

# Generations after an arrival at which the receiving island's leader is checked for the migrant's genes.
LEADER_WINDOW = 3


@dataclass(frozen=True)
class LeaderResponse:
    # The receiving population's leader just before the delivery, when the runner logged it.
    before: Evaluation | None
    # The island's logged leader LEADER_WINDOW generations later (fewer when migrations come sooner).
    after: Evaluation | None
    reached: bool | None
    reason: UnknownReason | None


def _better(maximising: bool) -> Callable[[float, float], bool]:
    return (lambda a, b: a > b) if maximising else (lambda a, b: a < b)


# Traces same-island parents back from the leader and reports whether the arrival is among its ancestors.
# None means a parent record is missing, so the lineage can't be settled.
def _in_lineage(arrival: Evaluation, leader: Evaluation, rows: dict[str, Evaluation]) -> bool | None:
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
    for row in sorted(relevant.values(), key=lambda item: item.eval_index):
        origins: list[bool | None] = []
        for identifier in row.parent_ids:
            parent = rows.get(identifier)
            if parent is None or parent.island_id != row.island_id or parent.eval_index >= row.eval_index:
                origins.append(None)
            else:
                origins.append(False if parent.eval_index < arrival.eval_index else lineage.get(identifier))
        if True in origins:
            lineage[row.individual_id] = True
        elif None in origins or (not origins and row.operator != "init"):
            lineage[row.individual_id] = None
        else:
            lineage[row.individual_id] = False
    return lineage.get(leader.individual_id)


def leader_responses(meta: RunMeta, rows: list[Evaluation], pairs: Iterable[tuple[str, str]]) -> dict[str, LeaderResponse]:
    by_id = {row.individual_id: row for row in rows}
    arrivals = [by_id[arrival] for source, arrival in dict.fromkeys(pairs) if arrival in by_id and source != arrival]
    interval = meta.migration_interval
    window = min(LEADER_WINDOW, interval - 1) if interval is not None and interval > 1 else None
    deliveries: dict[tuple[int, int], set[str]] = defaultdict(set)
    for row in arrivals:
        deliveries[row.island_id, row.generation].add(meta.migration_ids.get(row.individual_id, row.individual_id))
    delivery_generations: dict[int, list[int]] = defaultdict(list)
    for island, generation in sorted(deliveries):
        delivery_generations[island].append(generation)

    def leader(island: int, generation: int) -> Evaluation | None:
        logged = meta.generation_leaders.get((island, generation))
        row = by_id.get(logged[0]) if logged else None
        return row if row and row.island_id == island and row.fitness == logged[1] else None

    responses = {}
    for row in arrivals:
        island, generation = row.island_id, row.generation
        receipt = meta.migration_checkpoints.get(row.individual_id)
        before = pre_receipt_leader(receipt, row, by_id) if receipt else None
        after = leader(island, generation + window) if window is not None else None
        later = delivery_generations[island]
        following = later[bisect_right(later, generation)] if bisect_right(later, generation) < len(later) else None
        reached: bool | None = None
        reason: UnknownReason | None = None
        if window is None:
            reason = "no_window"
        elif len(deliveries[island, generation]) > 1:
            reason = "several_deliveries"
        elif following is not None and following <= generation + window:
            reason = "another_migration"
        elif after is None:
            reason = "no_leader"
        elif meta.copy_migrants is True and after.individual_id == row.individual_id:
            reached = True
        elif meta.copy_migrants is True and after.eval_index < row.eval_index:
            reached = False
        elif meta.copy_migrants is True and meta.algorithm in {"ga", "de", "gp"}:
            # ES can log unused selected parents and PSO logs its current peer, so only these three trace lineage.
            reached = _in_lineage(row, after, by_id)
        if reason is None and reached is None:
            reason = "no_lineage"
        responses[row.individual_id] = LeaderResponse(before, after if reason is None else None, reached, reason)
    return responses


# For every migrant: the receiving island's baseline (its leader just before the delivery, else its best so far),
# its best descendant there until the next delivery, and whether its genes reached the leader a few generations on.
def build_migration_outcomes(meta: RunMeta, evaluations: Iterable[Evaluation], pairs: Iterable[tuple[str, str]]) -> MigrationOutcomes:
    pairs = tuple(dict.fromkeys(pairs))
    rows = sorted((row for row in evaluations if isfinite(row.fitness)), key=lambda row: (row.island_id, row.eval_index, row.seq))
    better = _better(bool(meta.maximising))
    sources = {arrival: source for source, arrival in pairs}
    by_id = {row.individual_id: row for row in rows}
    responses = leader_responses(meta, rows, pairs)
    best_so_far: dict[str, float | None] = {}
    until_next: dict[str, float] = {}

    for _, group in groupby(rows, key=lambda row: row.island_id):
        island_rows = list(group)
        best: float | None = None
        batch: set[str] = set()
        batch_generation: int | None = None
        batch_best: float | None = None
        carried: dict[str, frozenset[str]] = {}
        for row in island_rows:
            if row.individual_id in sources:
                if row.generation != batch_generation:
                    batch, carried, batch_generation, batch_best = set(), {}, row.generation, best
                batch.add(row.individual_id)
                best_so_far[row.individual_id] = batch_best
            elif batch:
                lineage = frozenset().union(*(carried.get(parent, frozenset()) | ({parent} & batch) for parent in row.parent_ids))
                if lineage:
                    carried[row.individual_id] = lineage
                    for arrival in lineage:
                        if arrival not in until_next or better(row.fitness, until_next[arrival]):
                            until_next[arrival] = row.fitness
            if best is None or better(row.fitness, best):
                best = row.fitness

    outcomes = []
    for source_id, arrival_id in pairs:
        row, source = by_id.get(arrival_id), by_id.get(source_id)
        if row is None or source is None or arrival_id not in best_so_far:
            continue
        response = responses.get(arrival_id)
        leader = response.before if response else None
        outcomes.append(
            (
                row.generation,
                row.island_id,
                source.island_id,
                row.fitness,
                leader.fitness if leader else best_so_far[arrival_id],
                "leader" if leader else "best_so_far",
                until_next.get(arrival_id),
                response.reached if response else None,
                response.reason if response else "no_lineage",
                response.after.fitness if response and response.after else None,
            )
        )
    if not outcomes and pairs:
        raise AnalysisError("None of the logged migrants can be found among the evaluations, so there are no migration outcomes.")
    if not outcomes and meta.arrival_events:
        raise AnalysisError("The logs record migrations but not which individuals moved, so there are no migration outcomes.")
    if not outcomes and meta.skipped_arrivals:
        raise AnalysisError("The run's migration_arrive events have no seq, island_id or t_wall, so there are no migration outcomes.")
    outcomes.sort(key=lambda outcome: outcome[:3])
    names = (
        "generation",
        "target",
        "source",
        "migrant",
        "baseline",
        "baseline_kind",
        "descendant_before_next",
        "reached_leader",
        "unknown_reason",
        "leader_after",
    )
    return MigrationOutcomes.model_construct(**{name: [outcome[i] for outcome in outcomes] for i, name in enumerate(names)})
