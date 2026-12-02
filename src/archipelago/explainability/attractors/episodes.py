from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from math import isfinite

from ...config import AttractorConfig
from ...models import AttractorCoverage, AttractorEpisode, AttractorIslandIssue, IslandEnd
from ...records import Evaluation, RunMeta

MAX_EPISODES = 5_000  # Bounds the size of the episode, node and edge tables.


@dataclass
class EvaluationDeliveries:
    """Track payloads before streaming drops repeat delivery keys."""

    first: dict[tuple[int, int], bytes] = field(default_factory=dict)
    conflicts: dict[tuple[int, int], set[bytes]] = field(default_factory=dict)
    elapsed_seconds: float = 0.0
    error: str | None = None

    def observe(self, row: Evaluation) -> bool:
        key = (row.island_id, row.seq)
        payload = json.dumps(row, sort_keys=True, separators=(",", ":")).encode()
        fingerprint = hashlib.blake2b(payload, digest_size=16).digest()
        first = self.first.get(key)
        if first is None:
            self.first[key] = fingerprint
            return True
        if first != fingerprint:
            self.conflicts.setdefault(key, set()).add(fingerprint)
        return False

    def observe_streamed(self, row: Evaluation) -> None:
        if self.error is not None:
            return
        started = time.perf_counter()
        try:
            self.observe(row)
        except Exception as error:  # noqa: BLE001 - analysis diagnostics must not interrupt clustering
            self.error = f"could not check streamed evaluation deliveries: {error}"
            self.first.clear()
            self.conflicts.clear()
        finally:
            self.elapsed_seconds += time.perf_counter() - started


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
            target_reached=True if reason == "target_fitness_reached" else None,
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
    deliveries: EvaluationDeliveries | None = None,
) -> tuple[list[Stall], AttractorCoverage]:
    rows_by_island: dict[int, list[Evaluation]] = defaultdict(list)
    if deliveries is None:
        deliveries = EvaluationDeliveries()
        for row in evaluations:
            if deliveries.observe(row):
                rows_by_island[row.island_id].append(row)
    else:
        # The stream already passed only the first delivery of each evaluation key.
        for row in evaluations:
            rows_by_island[row.island_id].append(row)

    conflicts: dict[int, int] = {}
    for island, seq in sorted(deliveries.conflicts):
        conflicts.setdefault(island, seq)

    stalls: list[Stall] = []
    included: list[int] = []
    excluded: list[AttractorIslandIssue] = []
    tail_warnings: list[AttractorIslandIssue] = []
    islands = sorted(set(rows_by_island) | set(meta.started_islands) | set(meta.island_ends))
    for island in islands:
        rows = rows_by_island[island]
        rows.sort(key=lambda row: row.eval_index)
        end = meta.island_ends.get(island)
        if island in conflicts:
            issue = f"Conflicting deliveries for sequence {conflicts[island]}"
        elif not rows and (end is None or end.evaluations_total != 0):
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

    unique = len(deliveries.first)
    return stalls, AttractorCoverage(
        observed_evaluations=unique + sum(map(len, deliveries.conflicts.values())),
        unique_evaluations=unique,
        included_islands=included,
        excluded_islands=excluded,
        tail_warnings=tail_warnings,
        unlocated_episodes=0,
        complete=bool(included) and not excluded and not tail_warnings,
    )
