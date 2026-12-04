"""Project recorded island population moves and replacements onto local optima."""

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from random import Random

from .landscape import assemble_reference
from .models import IslandLon, IslandLonObservations, OperatorLon, OperatorLonSampling, OperatorSampleDiscovery
from .records import Evaluation, RunMeta

# Use the configured budget so matched runs use the same protocol even if they terminate early.
EXHAUSTIVE_OPERATOR_BUDGET = 2000
WINDOW_GENERATIONS = 5
COMPARISON_SAMPLE_PERCENT = 20
OPERATOR_SAMPLE_PERCENT = 25
OPERATOR_SAMPLE_SEED = 831


def uses_operator_sample(meta: RunMeta) -> bool:
    if not meta.selected_offspring:
        return False
    islands = set(meta.started_islands) or {island for island, _ in meta.selected_offspring}
    budget = meta.budget_per_island * len(islands) if meta.budget_per_island is not None else sum(map(len, meta.selected_offspring.values()))
    return budget > EXHAUSTIVE_OPERATOR_BUDGET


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
    *,
    include_operator: bool = True,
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

    operator = build_operator_lon(by_id, migrations, project, target, meta, scores, migration_edges) if include_operator else None
    if not scores and (operator is None or not operator.nodes):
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
        operator=operator,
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


def recorded_offspring(by_id: dict[str, Evaluation], meta: RunMeta, arrivals: set[str]) -> Iterable[Evaluation]:
    for (island, generation), identifiers in sorted(meta.selected_offspring.items()):
        for identifier in identifiers:
            child = by_id.get(identifier)
            if (
                child is not None
                and identifier not in arrivals
                and child.island_id == island
                and child.generation == generation
                and child.operator
                and child.operator != "elite_copy"
            ):
                yield child


def operator_parents(child: Evaluation, by_id: dict[str, Evaluation]) -> Iterable[Evaluation]:
    # DE records the old target first, and PSO records the moving particle first.
    candidates = child.parent_ids[:1] if child.operator in {"de_trial", "pso_move"} else child.parent_ids
    for identifier in dict.fromkeys(candidates):
        parent = by_id.get(identifier)
        if (
            parent is not None
            and parent.island_id == child.island_id
            and parent.eval_index < child.eval_index
            and parent.generation < child.generation
        ):
            yield parent


@dataclass
class OffspringSample:
    rows: list[Evaluation]
    ordinary: set[str]
    comparison: set[str]
    eligible: int
    arrivals_with_child: int


def sample_operator_offspring(offspring: Iterable[Evaluation], by_id: dict[str, Evaluation], arrivals: set[str]) -> OffspringSample:
    windows: dict[tuple[int, int], list[Evaluation]] = defaultdict(list)
    first_child: dict[str, Evaluation] = {}
    for child in offspring:
        parents = tuple(operator_parents(child, by_id))
        if not parents:
            continue
        windows[child.island_id, (child.generation - 1) // WINDOW_GENERATIONS].append(child)
        for parent in parents:
            if parent.individual_id in arrivals:
                previous = first_child.get(parent.individual_id)
                if previous is None or child.eval_index < previous.eval_index:
                    first_child[parent.individual_id] = child

    rng = Random(OPERATOR_SAMPLE_SEED)
    ordinary: dict[str, Evaluation] = {}
    comparison: set[str] = set()
    eligible = 0
    for _, candidates in sorted(windows.items()):
        ordered = sorted(candidates, key=lambda row: (row.eval_index, row.individual_id))
        size = len(ordered)
        eligible += size
        # The prefix gives a nested 20% sample from the same random draw.
        draw = rng.sample(ordered, (OPERATOR_SAMPLE_PERCENT * size + 99) // 100)
        ordinary.update((child.individual_id, child) for child in draw)
        comparison.update(child.individual_id for child in draw[: (COMPARISON_SAMPLE_PERCENT * size + 99) // 100])
    selected = ordinary | {child.individual_id: child for child in first_child.values()}
    return OffspringSample(list(selected.values()), set(ordinary), comparison, eligible, len(first_child))


@dataclass
class Discovery:
    offspring: int
    projected: int
    basins: set[str]
    edges: set[tuple[str, str]]

    def counts(self, percent: int) -> OperatorSampleDiscovery:
        return OperatorSampleDiscovery(
            percent=percent,
            offspring=self.offspring,
            projected_offspring=self.projected,
            basins=len(self.basins),
            improving_transitions=len(self.edges),
        )


def build_operator_lon(
    by_id: dict[str, Evaluation],
    migrations: Sequence[tuple[str, str]],
    project: Callable[[Evaluation], Basin | None],
    target: float | None,
    meta: RunMeta,
    observed_scores: dict[str, float],
    replacements: Counter[tuple[str, str]],
) -> OperatorLon | None:
    if not meta.selected_offspring:
        return None

    # Replacements connect two receiver states. Source → copy usually stays in one basin.
    scores = {endpoint: observed_scores[endpoint] for edge in replacements for endpoint in edge}
    arrivals = {identifier for _, identifier in migrations}
    offspring = recorded_offspring(by_id, meta, arrivals)
    selected = sum(map(len, meta.selected_offspring.values()))
    selected_generations = len(meta.selected_offspring)
    recorded_count = selected
    sample = None
    if uses_operator_sample(meta):
        sample = sample_operator_offspring(offspring, by_id, arrivals)
        offspring = sample.rows
        selected = len(sample.rows)
        selected_generations = len({(row.island_id, row.generation) for row in sample.rows})

    comparison = Discovery(len(sample.comparison) if sample else 0, 0, set(), set())
    ordinary = Discovery(len(sample.ordinary) if sample else 0, 0, set(), set())
    improvements: Counter[tuple[str, str]] = Counter()
    projected = same = non_improving = 0
    direction = -1 if meta.maximising else 1
    for child in offspring:
        discovery = ()
        if sample and child.individual_id in sample.ordinary:
            discovery = (comparison, ordinary) if child.individual_id in sample.comparison else (ordinary,)
        child_projected = False
        for parent in operator_parents(child, by_id):
            source, destination = project(parent), project(child)
            if source is None or destination is None:
                continue
            scores[source.id] = source.fitness
            scores[destination.id] = destination.fitness
            projected += 1
            child_projected = True
            for counts in discovery:
                counts.basins.update((source.id, destination.id))
            if source.id == destination.id:
                same += 1
            elif direction * destination.fitness < direction * source.fitness:
                edge = source.id, destination.id
                improvements[edge] += 1
                for counts in discovery:
                    counts.edges.add(edge)
            else:
                non_improving += 1
        if child_projected:
            for counts in discovery:
                counts.projected += 1

    graph = assemble_reference(
        scores, improvements, str, f"{meta.algorithm} selected parent-to-offspring moves projected by the reference local search", target
    )
    # Replacement arcs are evidence of transfers. Funnel classification uses the operator arcs only.
    return OperatorLon(
        **graph.model_dump(),
        sampling=OperatorLonSampling(
            recorded_offspring=recorded_count,
            eligible_offspring=sample.eligible,
            ordinary_sample=ordinary.offspring,
            arrivals_with_selected_child=sample.arrivals_with_child,
            discovery=[comparison.counts(COMPARISON_SAMPLE_PERCENT), ordinary.counts(OPERATOR_SAMPLE_PERCENT)],
        )
        if sample
        else None,
        selected_generations=selected_generations,
        total_generations=sum(generation > 0 for _, generation in meta.generation_summaries),
        selected_offspring=selected,
        projected_links=projected,
        same_basin_links=same,
        non_improving_links=non_improving,
        improving_links=sum(improvements.values()),
        migration_edges=[(a, b, weight) for (a, b), weight in sorted(replacements.items())],
    )
