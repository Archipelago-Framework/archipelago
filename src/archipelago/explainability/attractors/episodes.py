from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from math import isfinite

from ...config import AttractorConfig
from ...models import AttractorCoverage, AttractorEpisode, AttractorIslandIssue, IslandEnd
from ...records import Evaluation, RunMeta

MAX_EPISODES = 5_000  # Bounds the size of the episode, node and edge tables.


@dataclass(frozen=True)
class Stall:
    episode: AttractorEpisode
    incumbent: Evaluation


def _prefix_issue(rows: list[Evaluation]) -> str | None:
    # Evaluation indices are contiguous. Sequence numbers also include non-evaluation events.
    previous_seq = None
    for expected, row in enumerate(rows):
        if row.eval_index != expected:
            return f"Expected evaluation index {expected}, found {row.eval_index}"
        if previous_seq is not None and row.seq <= previous_seq:
            return f"Evaluation sequence is out of order at index {row.eval_index}"
        if not isfinite(row.fitness):
            return f"Non-finite fitness at evaluation index {row.eval_index}"
        previous_seq = row.seq
    return None


def _stall(
    incumbent: Evaluation,
    ordinal: int,
    endpoint: Evaluation,
    completed: bool,
    end: IslandEnd | None = None,
) -> Stall:
    reason = end.termination_reason if end is not None else None
    return Stall(
        AttractorEpisode(
            id=f"attractor-episode-{incumbent.island_id}-{ordinal}",
            island_id=incumbent.island_id,
            improvement_ordinal=ordinal,
            incumbent_id=incumbent.individual_id,
            incumbent_genome_hash=incumbent.genome_hash,
            incumbent_fitness=incumbent.fitness,
            node_id=None,
            location_status="unavailable",
            start_eval=incumbent.eval_index + 1,
            end_eval=endpoint.eval_index + 1,
            gap_evaluations=endpoint.eval_index - incumbent.eval_index,
            start_generation=incumbent.generation,
            end_generation=endpoint.generation,
            status="completed" if completed else "censored",
            escape_id=endpoint.individual_id if completed else None,
            escape_fitness=endpoint.fitness if completed else None,
            termination_reason=reason,
        ),
        incumbent,
    )


def _stalls(rows: list[Evaluation], maximising: bool, threshold: int, end: IslandEnd | None) -> Iterator[Stall]:
    if not rows:
        return
    incumbent = rows[0]
    ordinal = 0
    for i in range(1, len(rows)):
        row = rows[i]
        improved = row.fitness > incumbent.fitness if maximising else row.fitness < incumbent.fitness
        if improved:
            if row.eval_index - incumbent.eval_index >= threshold:
                yield _stall(incumbent, ordinal, row, completed=True)
            incumbent = row
            ordinal += 1
    last = rows[-1]
    if last.eval_index - incumbent.eval_index >= threshold:
        yield _stall(incumbent, ordinal, last, completed=False, end=end)


def detect_episodes(
    evaluations: Sequence[Evaluation],
    meta: RunMeta,
    settings: AttractorConfig,
) -> tuple[list[Stall], AttractorCoverage]:
    # Batch input can hold redelivered rows, so only each row's first delivery counts.
    rows_by_island: dict[int, list[Evaluation]] = defaultdict(list)
    seen: set[tuple[int, int]] = set()
    for row in evaluations:
        if (row.island_id, row.seq) not in seen:
            seen.add((row.island_id, row.seq))
            rows_by_island[row.island_id].append(row)

    stalls: list[Stall] = []
    included: list[int] = []
    excluded: list[AttractorIslandIssue] = []
    tail_warnings: list[AttractorIslandIssue] = []
    islands = sorted(set(rows_by_island) | set(meta.started_islands) | set(meta.island_ends))
    for island in islands:
        rows = rows_by_island[island]
        rows.sort(key=lambda row: row.eval_index)
        end = meta.island_ends.get(island)
        if not rows and (end is None or end.evaluations_total != 0):
            issue = "No evaluation records were observed"
        else:
            issue = _prefix_issue(rows)
        if issue is not None:
            excluded.append(AttractorIslandIssue(island_id=island, reason=issue))
            continue

        included.append(island)
        if end is None:
            tail_warnings.append(AttractorIslandIssue(island_id=island, reason="Island end was not recorded"))
        elif end.evaluations_total > len(rows):
            missing = end.evaluations_total - len(rows)
            tail_warnings.append(AttractorIslandIssue(island_id=island, reason=f"Missing {missing} trailing evaluations"))
        elif end.evaluations_total < len(rows):
            reason = f"Island end reports {end.evaluations_total} evaluations but {len(rows)} were observed"
            tail_warnings.append(AttractorIslandIssue(island_id=island, reason=reason))
            end = None
        for stall in _stalls(rows, meta.maximising, settings.min_stall_evaluations, end):
            if len(stalls) >= MAX_EPISODES:
                raise ValueError(f"More than {MAX_EPISODES:,} stall episodes qualified. Increase the minimum stall evaluations and rerun.")
            stalls.append(stall)

    return stalls, AttractorCoverage(
        included_islands=included,
        excluded_islands=excluded,
        tail_warnings=tail_warnings,
        unlocated_episodes=0,
        complete=bool(included) and not excluded and not tail_warnings,
    )
