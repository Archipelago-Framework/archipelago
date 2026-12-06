from bisect import bisect_left
from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from math import fsum
from typing import Any

from ..models import (
    BestLineage,
    ExplainabilityAnalysisUnavailable,
    IslandBest,
    IslandLineage,
    LineageAttribution,
    LineageFlow,
    LineageMoment,
    LineageShare,
    LineageStep,
)
from .lineage import LineageRow, Node, build_graph

MAX_ROWS = 300_000  # bounds analysis time
COLUMNS = 10  # generations the flows are sampled at, the best's own included
MAX_COHORT = 500  # cohort shares kept per best, sampled evenly beyond that

# (parent id, share of the child it passed on) per parent.
type Links = tuple[tuple[str, float], ...]
# Share per founder island.
type Mix = dict[int, float]


# How much of an individual each parent passed on, from the pedigree alone, or None when a parent can't be resolved.
# A migrant is all its origin, a DE trial is 1 - cr its target and cr its donor's contributors, and a PSO move is all the particle that moved.
# Any other operator splits evenly between its parents.
def parent_links(row: LineageRow, node: Node, params: Mapping[str, Any]) -> Links | None:
    if not node.complete:
        return None
    if node.founder:
        return ()
    if row.operator == "migration_arrival":
        assert row.origin_individual_id is not None
        return ((row.origin_individual_id, 1.0),)
    parents = row.parent_ids
    cr = params.get("cr")
    if row.operator == "de_trial" and len(parents) > 1 and isinstance(cr, int | float) and 0 <= cr <= 1:
        weights = [1 - cr] + [cr / (len(parents) - 1)] * (len(parents) - 1)
    elif row.operator == "pso_move":
        weights = [1.0] + [0.0] * (len(parents) - 1)
    else:
        weights = [1 / len(parents)] * len(parents)
    return tuple((parent, weight) for parent, weight in zip(parents, weights) if weight > 0)


# Every individual whose whole ancestry resolves, parents before children; parent cycles never become ready.
def pedigree(rows: Sequence[LineageRow], nodes: Mapping[str, Node], params: Mapping[int, Mapping[str, Any]]) -> tuple[dict[str, Links], list[str]]:
    links = {}
    for row in rows:
        resolved = parent_links(row, nodes[row.individual_id], params.get(row.island_id, {}))
        if resolved is not None:
            links[row.individual_id] = resolved
    children: dict[str, list[str]] = defaultdict(list)
    waiting = {}
    for node_id, parents in links.items():
        distinct = {parent for parent, _ in parents}
        waiting[node_id] = len(distinct)
        for parent in distinct:
            children[parent].append(node_id)
    ready = deque(node_id for node_id, left in waiting.items() if not left)
    order = []
    while ready:
        node_id = ready.popleft()
        order.append(node_id)
        for child in children[node_id]:
            waiting[child] -= 1
            if not waiting[child]:
                ready.append(child)
    return links, order


def founder_mixes(order: Sequence[str], links: Mapping[str, Links], rows: Mapping[str, LineageRow]) -> dict[str, Mix]:
    mixes: dict[str, Mix] = {}
    for node_id in order:
        if not links[node_id]:
            mixes[node_id] = {rows[node_id].island_id: 1.0}
            continue
        mix: Mix = defaultdict(float)
        for parent, weight in links[node_id]:
            for island, share in mixes[parent].items():
                mix[island] += weight * share
        mixes[node_id] = dict(mix)
    return mixes


def sample_columns(generation: int) -> list[int]:
    steps = min(COLUMNS - 1, generation)
    return [round(i * generation / steps) for i in range(steps + 1)] if steps else [0]


def attribute_lineage(
    rows: Sequence[LineageRow], bests: Sequence[IslandBest], params: Mapping[int, Mapping[str, Any]], maximising: bool
) -> LineageAttribution:
    if not rows or len(rows) > MAX_ROWS:
        raise ValueError(f"Expected between 1 and {MAX_ROWS:,} evaluation records.")
    by_id = {row.individual_id: row for row in rows}
    links, order = pedigree(rows, build_graph(rows), params)
    mixes = founder_mixes(order, links, by_id)
    position = {node_id: i for i, node_id in enumerate(order)}
    cohorts: dict[tuple[int, int | None], list[str]] = defaultdict(list)
    for row in rows:
        cohorts[(row.island_id, row.generation)].append(row.individual_id)

    islands: dict[int, IslandLineage] = {}
    for best in bests:
        try:
            if best.individual_id not in mixes:
                raise ValueError("the best's ancestry is incomplete or cyclic.")
            cohort = [node_id for node_id in cohorts[(best.island_id, best.generation)] if node_id != best.individual_id]
            islands[best.island_id] = trace_best(by_id[best.individual_id], by_id, links, position, mixes, cohort, maximising)
        except ValueError as error:
            islands[best.island_id] = ExplainabilityAnalysisUnavailable(detail=f"Island {best.island_id}: {error}")
    return LineageAttribution(islands=islands)


def trace_best(
    best: LineageRow,
    rows: Mapping[str, LineageRow],
    links: Mapping[str, Links],
    position: Mapping[str, int],
    mixes: Mapping[str, Mix],
    cohort: Sequence[str],
    maximising: bool,
) -> BestLineage:
    ancestry = {best.individual_id}
    pending = [best.individual_id]
    while pending:
        for parent, _ in links[pending.pop()]:
            if parent not in ancestry:
                ancestry.add(parent)
                pending.append(parent)
    if any(rows[node_id].generation is None for node_id in ancestry):
        raise ValueError("an evaluation in the best's ancestry has no generation.")

    columns = sample_columns(best.generation or 0)
    last = len(columns) - 1
    # Each node's share of the best, split by (island at the next column not yet filled, that column's index).
    states: dict[str, dict[tuple[int, int], float]] = {best.individual_id: {(best.island_id, last): 1.0}}
    flows: dict[tuple[int, int, int, int], float] = defaultdict(float)
    migration_count = 0
    carried: dict[str, float] = {}

    # Fills the columns from `low` up to the state's column with `island`, splitting the share by founder island.
    def settle(target: dict[tuple[int, int], float], island: int, low: int, mix: Mix, state: tuple[int, int], share: float) -> None:
        later, column = state
        if low >= column:
            target[state] = target.get(state, 0.0) + share
            return
        for step in range(low, column):
            destination = later if step == column - 1 else island
            for founder, part in mix.items():
                flows[(step, island, destination, founder)] += share * part
        target[(island, low)] = target.get((island, low), 0.0) + share

    for node_id in sorted(ancestry, key=position.__getitem__, reverse=True):
        row = rows[node_id]
        assert row.generation is not None
        held = states.pop(node_id)
        carried[node_id] = fsum(held.values())
        migration_count += row.operator == "migration_arrival"
        if not links[node_id]:
            for state, share in held.items():
                settle({}, row.island_id, 0, mixes[node_id], state, share)
        for parent, weight in links[node_id]:
            island = rows[parent].island_id
            generation = rows[parent].generation
            assert generation is not None
            target = states.setdefault(parent, {})
            for state, share in held.items():
                settle(target, island, bisect_left(columns, generation), mixes[parent], state, share * weight)

    mix = mixes[best.individual_id]
    shares = sorted(1 - mixes[node_id].get(best.island_id, 0.0) for node_id in cohort if node_id in mixes)
    cohort_mean = fsum(shares) / len(shares) if shares else None
    if len(shares) > MAX_COHORT:
        shares = [shares[round(i * (len(shares) - 1) / (MAX_COHORT - 1))] for i in range(MAX_COHORT)]
    # The dominant lineage steps to the parent that carries the most of the best.
    lineage = [best.individual_id]
    while links[lineage[-1]]:
        lineage.append(max((parent for parent, _ in links[lineage[-1]]), key=lambda parent: (carried[parent], parent)))
    lineage.reverse()
    marked = lineage_moments([rows[node_id] for node_id in lineage], maximising)
    return BestLineage(
        island_id=best.island_id,
        ancestry_size=len(ancestry),
        founders=[LineageShare(island_id=island, share=share) for island, share in sorted(mix.items(), key=lambda item: (-item[1], item[0]))],
        columns=columns,
        flows=[
            LineageFlow(step=step, source=source, destination=destination, founder=founder, share=share)
            for (step, source, destination, founder), share in sorted(flows.items())
            if share > 1e-9
        ],
        migration_count=migration_count,
        cohort_foreign_shares=shares,
        cohort_mean=cohort_mean,
        dominant_lineage=[
            LineageStep(
                individual_id=node_id,
                island_id=rows[node_id].island_id,
                generation=rows[node_id].generation or 0,
                fitness=rows[node_id].fitness,
                operator=rows[node_id].operator,
                share=carried[node_id],
                others=other_parents(node_id, lineage[i - 1] if i else None, links, rows, carried[node_id]),
                moments=marked[i],
            )
            for i, node_id in enumerate(lineage)
        ],
    )


# What the parents of `node_id` other than its parent on the dominant lineage passed on of the best, by their island.
def other_parents(node_id: str, chosen: str | None, links: Mapping[str, Links], rows: Mapping[str, LineageRow], share: float) -> list[LineageShare]:
    by_island: dict[int, float] = defaultdict(float)
    for parent, weight in links[node_id]:
        if parent != chosen:
            by_island[rows[parent].island_id] += share * weight
    return [LineageShare(island_id=island, share=part) for island, part in sorted(by_island.items(), key=lambda item: (-item[1], item[0]))]


# Improvements are measured in the run's direction, so higher is better when maximising.
def lineage_moments(steps: Sequence[LineageRow], maximising: bool) -> list[list[LineageMoment]]:
    moments: list[list[LineageMoment]] = [[] for _ in steps]
    moments[0].append("founder")
    sign = -1 if maximising else 1
    gains = {i: sign * (steps[i - 1].fitness - step.fitness) for i, step in enumerate(steps[:-1]) if i and step.operator != "migration_arrival"}
    for i in sorted((i for i, gain in gains.items() if gain > 0), key=lambda i: (-gains[i], i))[:3]:
        moments[i].append("improvement")
    for i, step in enumerate(steps):
        if i and step.operator == "migration_arrival":
            moments[i].append("migration")
    if len(steps) > 1:
        moments[-1].append("best")
    return moments
