from __future__ import annotations

import heapq
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from .encoding import genome as genome_mod
from .errors import SchemaError, UnsupportedEncoding
from .records import (
    Evaluation,
    EventLog,
    Run,
    Seen,
    apply_event,
    arrival_position,
    count_migrants,
    first_event,
    first_row,
    migration_pairs,
    optional_count,
    parse_row,
    run_meta,
)


# One record waiting to be released: an evaluation row or a migration_arrive event.
@dataclass(frozen=True, order=True)
class Item:
    seq: int
    island: int = field(compare=False)
    t_wall: float = field(compare=False)
    row: Evaluation | None = field(default=None, compare=False)
    event: Mapping[str, Any] | None = field(default=None, compare=False)


# Per-island queues, merged into one order that depends only on the logs: an island's records
# leave in seq order, and across islands the head with the smallest clock-corrected t_wall goes
# first. A live island with nothing queued holds everything back, because its next record
# could still be the earliest.
@dataclass
class Order:
    queues: dict[int, deque[Item]] = field(default_factory=dict)
    released_seq: dict[int, int] = field(default_factory=dict)
    # Islands with a record queued out of seq order; release sorts them once.
    unsorted: set[int] = field(default_factory=set)


# Redelivered records are dropped before they get here (records.first_row, first_event).
def enqueue(order: Order, item: Item) -> None:
    if item.seq <= order.released_seq.get(item.island, -1):
        raise SchemaError(f"Island {item.island}'s record {item.seq} arrived after later records were already processed.")
    queue = order.queues.setdefault(item.island, deque())
    if queue and queue[-1].seq >= item.seq:
        order.unsorted.add(item.island)
    queue.append(item)


# Rows are encoded with the first island_start's settings (bounds, tour length), so nothing is released before it.
def _ready(log: EventLog) -> bool:
    if log.start is None or log.first_island is None:
        return False
    expected = optional_count(log.start.get("num_islands"))
    return expected is None or len(set(log.started_islands)) >= expected


def _blocked(order: Order, log: EventLog, island: int) -> bool:
    started = island in log.clock_offsets or island in log.started_islands
    return started and island not in log.ended_islands and not order.queues.get(island)


# Pop every record that is safe to process now, in canonical order. With final=True, nothing
# blocks: the run is over and every queued record is released.
def release(order: Order, log: EventLog, final: bool) -> list[Item]:
    if not final and not _ready(log):
        return []
    # sorted is stable, so records with the same seq keep their arrival order.
    for island in order.unsorted:
        order.queues[island] = deque(sorted(order.queues[island]))
    order.unsorted.clear()
    offsets = log.clock_offsets
    heads = [(queue[0].t_wall + offsets.get(island, 0.0), island, queue[0].seq) for island, queue in order.queues.items() if queue]
    heapq.heapify(heads)
    started = set(log.started_islands)
    out: list[Item] = []
    while heads:
        if not final and any(_blocked(order, log, island) for island in started):
            break
        _, island, _ = heapq.heappop(heads)
        queue = order.queues[island]
        item = queue.popleft()
        order.released_seq[island] = item.seq
        out.append(item)
        if queue:
            heapq.heappush(heads, (queue[0].t_wall + offsets.get(island, 0.0), island, queue[0].seq))
    return out


# Fold one batch of logs in: events into the log, rows and migration_arrive events into the per-island queues.
# rows_seen numbers the rows for error messages; the new count is returned.
def ingest(order: Order, log: EventLog, seen: Seen, rows: Sequence[Mapping[str, Any]], events: Sequence[Mapping[str, Any]], rows_seen: int) -> int:
    for event in events:
        if not first_event(seen, event):
            continue
        if event.get("type") != "migration_arrive":
            apply_event(log, event)
        elif position := arrival_position(log, event):
            count_migrants(log, event)
            seq, island, t_wall = position
            enqueue(order, Item(seq=seq, island=island, t_wall=t_wall, event=event))
    for row in rows:
        ev = parse_row(row, rows_seen)
        rows_seen += 1
        if first_row(seen, ev):
            enqueue(order, Item(seq=ev.seq, island=ev.island_id, t_wall=ev.t_wall, row=ev))
    return rows_seen


# A finished run's logs, with its rows and migrant pairs in canonical order: the order a stream releases them in.
def canonical_run(rows: Sequence[Mapping[str, Any]], events: Sequence[Mapping[str, Any]]) -> Run:
    order, log, seen = Order(), EventLog(), Seen()
    ingest(order, log, seen, rows, events, 0)
    evaluations: list[Evaluation] = []
    for item in release(order, log, final=True):
        if item.row is not None:
            evaluations.append(item.row)
        else:
            assert item.event is not None
            log.migrations.extend(migration_pairs(item.event))
    meta = run_meta(log)

    # With no island_start events the encoding falls back to the first row's.
    encoding = meta.genome_encoding
    if encoding is None and evaluations:
        encoding = evaluations[0].genome_encoding
        meta = replace(meta, genome_encoding=encoding)
    if encoding is not None and encoding not in genome_mod.ENCODINGS:
        raise UnsupportedEncoding(f"The genome encoding {encoding!r} isn't supported.")
    for ev in evaluations:
        if ev.genome_encoding != encoding:
            raise SchemaError(f"Evaluation {ev.individual_id} uses the genome encoding {ev.genome_encoding!r}, but the run uses {encoding!r}.")

    islands = sorted(set(meta.started_islands) | {ev.island_id for ev in evaluations})
    return Run(meta=meta, evaluations=evaluations, islands=islands, conflicts=tuple(seen.conflicts))
