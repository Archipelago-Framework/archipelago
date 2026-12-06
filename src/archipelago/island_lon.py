"""Project recorded island population moves and replacements onto local optima."""

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .landscape import assemble_reference
from .models import IslandLon, IslandLonObservations
from .records import Evaluation, RunMeta


@dataclass(frozen=True)
class Basin:
    id: str
    fitness: float
    # Tree basin IDs are hashes. Keep the canonical expression while processing the logs.
    expression: str | None = None
    vector: tuple[int | float, ...] | None = None


def build_island_lon(
    rows: Sequence[Evaluation],
    migrations: Sequence[tuple[str, str]],
    project: Callable[[Evaluation], Basin | None],
    target: float | None,
    meta: RunMeta,
) -> IslandLon | None:
    by_id = {row.individual_id: row for row in rows}
    scores: dict[str, float] = {}
    leader_edges: Counter[tuple[str, str]] = Counter()
    migration_edges: Counter[tuple[str, str]] = Counter()

    def basin(row: Evaluation | None) -> Basin | None:
        found = project(row) if row is not None else None
        if found is not None:
            scores[found.id] = found.fitness
        return found

    def record(left: Basin, right: Basin, edges: Counter[tuple[str, str]]) -> int:
        if left.id == right.id:
            return 1
        edges[left.id, right.id] += 1
        return 0

    leader_basins: dict[tuple[int, int], Basin] = {}
    leader_steps = sum((island, generation - 1) in meta.generation_summaries for island, generation in meta.generation_summaries)
    projected_leader_steps = same_leader = 0
    for (island, generation), (identifier, fitness) in sorted(meta.generation_leaders.items()):
        row = by_id.get(identifier)
        if row and row.island_id == island and row.generation <= generation and row.fitness == fitness:
            current = basin(row)
            if current is not None:
                leader_basins[island, generation] = current
        previous = island, generation - 1
        if previous in leader_basins and (island, generation) in leader_basins:
            projected_leader_steps += 1
            same_leader += record(leader_basins[previous], leader_basins[island, generation], leader_edges)

    projected_copies = same_copy = projected_replacements = same_replacement = 0
    for origin_id, arrival_id in migrations:
        origin, arrival = by_id.get(origin_id), by_id.get(arrival_id)
        if arrival is None or (origin is not None and origin.island_id == arrival.island_id):
            continue
        delivered = basin(arrival)
        source = project(origin) if origin is not None else None
        if delivered is not None and source is not None:
            projected_copies += 1
            same_copy += int(source.id == delivered.id)
        replaced = by_id.get(meta.migration_replacements.get(arrival_id, ""))
        if replaced is None or replaced.island_id != arrival.island_id or replaced.eval_index >= arrival.eval_index:
            continue
        resident = basin(replaced)
        if delivered is not None and resident is not None:
            projected_replacements += 1
            same_replacement += record(resident, delivered, migration_edges)

    if not scores:
        return None
    graph = assemble_reference(
        scores,
        leader_edges + migration_edges,
        str,
        "Generation-end population leaders and recorded migrant replacements projected with the reference local search",
        target,
        observed=True,
    )
    return IslandLon(
        **graph.model_dump(),
        observations=IslandLonObservations(
            leader_steps=leader_steps,
            projected_leader_steps=projected_leader_steps,
            same_basin_leader_steps=same_leader,
            replacements=len(meta.migration_replacements),
            projected_replacements=projected_replacements,
            same_basin_replacements=same_replacement,
        ),
        recorded_copies=len(migrations),
        projected_copies=projected_copies,
        same_basin_copies=same_copy,
        migration_edges=[(a, b, weight) for (a, b), weight in sorted(migration_edges.items())],
    )
