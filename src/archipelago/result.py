from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from .analyses import run_analyses
from .analyses.optima import known_optimum
from .config import Config
from .encoding.features import Unusable
from .models import (
    Counts,
    Deliveries,
    Divergence,
    History,
    Island,
    IslandBest,
    IslandEnd,
    Issues,
    Migration,
    MigrationRoute,
    Pipeline,
    Resolved,
    Result,
    RunInfo,
    Search,
)
from .records import Evaluation, GenerationEndEvent, RunMeta
from .search.state import GraphState

# How many malformed individual ids a warning names before it truncates.
WARNING_ID_LIMIT = 5


# Cast numpy scalars to Python types and non-finite floats to None.
def _clean(value: Any) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def clean_values(values: Mapping[str, Any]) -> dict[str, Any]:
    return {key: _clean(value) for key, value in values.items()}


def _named(items: Sequence[str]) -> str:
    more = ", ..." if len(items) > WARNING_ID_LIMIT else ""
    return ", ".join(items[:WARNING_ID_LIMIT]) + more


def row_warnings(unusable: Unusable, total: int) -> list[str]:
    warnings = []
    if unusable.malformed:
        named = _named(unusable.malformed)
        warnings.append(f"{len(unusable.malformed)} of {total} evaluations have a malformed genome and are left out of the graph: {named}")
    if unusable.non_finite:
        named = _named(unusable.non_finite)
        warnings.append(f"{len(unusable.non_finite)} of {total} evaluations have a fitness that isn't a finite number and are left out: {named}")
    return warnings


# Everything the logs got wrong without stopping the run.
# islands is given only for the final result, where an island run_start announced but the logs never had gets a warning.
def build_issues(
    meta: RunMeta | None,
    unusable: Unusable,
    total: int,
    conflicts: Sequence[tuple[int, int]],
    islands: Sequence[int] | None = None,
) -> Issues:
    warnings = row_warnings(unusable, total) + list(meta.warnings if meta else ())
    if conflicts:
        named = _named([f"island {island} record {seq}" for island, seq in conflicts])
        warnings.append(f"{len(conflicts)} records arrived twice with different contents; the first copy of each was kept: {named}")
    if meta is not None and islands is not None and meta.num_islands is not None and meta.num_islands > len(islands):
        warnings.append(f"run_start says the run has {meta.num_islands} islands, but the logs only have {len(islands)}.")
    # Only the final result says what never arrived; while a run is live, an island_start may just not be here yet.
    if meta is not None and islands is not None:
        unstarted = sorted(set(islands) - set(meta.started_islands))
        if not meta.started_islands:
            warnings.append(
                "The logs have no island_start events, so the genome encoding came from the rows and no benchmark_params (such as bounds) were used."
            )
        elif unstarted:
            named = ", ".join(str(island) for island in unstarted)
            warnings.append(
                f"Island {named} has evaluations but no island_start event, so its clock offset was taken as 0."
                if len(unstarted) == 1
                else f"Islands {named} have evaluations but no island_start events, so their clock offsets were taken as 0."
            )
    return Issues(malformed_rows=len(unusable), warnings=warnings)


def migration_routes(route_migrants: Mapping[tuple[int, int], int]) -> list[MigrationRoute]:
    return [MigrationRoute(source=source, target=target, migrants=count) for (source, target), count in sorted(route_migrants.items())]


def pipeline(
    stages: list[str], counts: Counts, resolved: Mapping[str, Any], diagnostics: Mapping[str, Mapping[str, Any]], elapsed: float
) -> Pipeline:
    return Pipeline(
        stages=stages,
        counts=counts,
        resolved=Resolved(**clean_values(resolved)),
        # Leaves out the stage values that resolved already reports.
        diagnostics={
            stage: {
                key: _clean(value)
                for key, value in values.items()
                if (stage, key) not in {("birch", "threshold"), ("denstream", "epsilon"), ("denstream", "half_life"), ("lsh", "bucket_width")}
            }
            for stage, values in diagnostics.items()
        },
        elapsed_seconds=elapsed,
    )


# By island, from the best rows columns() picked, plus the island holding the run best; evaluations[r] is graph row r.
def island_bests(
    state: GraphState, cols: Mapping[str, Any], evaluations: Sequence[Evaluation], summaries: Mapping[tuple[int, int], GenerationEndEvent]
) -> tuple[dict[int, IslandBest], int | None]:
    bests = {}
    for island, row in sorted(cols["best_rows"].items()):
        ev = evaluations[row]
        summary = summaries.get((island, ev.generation))
        bests[island] = IslandBest(
            fitness=float(state.row_fitness[row]),
            individual_id=ev.individual_id,
            generation=ev.generation,
            evaluations=summary.evaluations_total if summary else None,
        )
    run_best = cols["run_best_row"]
    return bests, evaluations[run_best].island_id if run_best is not None else None


def history_columns(summaries: Mapping[tuple[int, int], GenerationEndEvent]) -> History:
    rows = [summary for _, summary in sorted(summaries.items())]
    return History.model_construct(
        island=[s.island_id for s in rows],
        generation=[s.generation for s in rows],
        evaluations=[s.evaluations_total for s in rows],
        best=[s.best_fitness for s in rows],
        best_so_far=[s.best_so_far_fitness for s in rows],
        mean=[s.mean_fitness for s in rows],
        std=[s.std_fitness for s in rows],
        diversity=[s.diversity for s in rows],
        diversity_sample_size=[s.diversity_sample_size for s in rows],
        diversity_metric=next((s.diversity_metric for s in rows if s.diversity_metric is not None), None),
    )


# Each arrival tuple is in Deliveries' field order.
def _deliveries(arrivals: Sequence[tuple[int, int, int, int, int]]) -> Deliveries:
    columns = list(zip(*sorted(arrivals))) or [()] * 5
    return Deliveries.model_construct(**{name: list(values) for name, values in zip(Deliveries.model_fields, columns)})


# What both modes share; they differ only in how they build the search graph.
# evaluations are every row the run logged, not only the graph's usable ones.
def run_info(meta: RunMeta, islands: Iterable[int], best_island: int | None) -> RunInfo:
    return RunInfo(
        run_id=meta.run_id,
        algorithm=meta.algorithm,
        benchmark=meta.benchmark,
        migration_topology=meta.migration_topology,
        islands=sorted(set(islands) | set(meta.island_ends)),
        maximising=meta.maximising,
        budget_per_island=meta.budget_per_island,
        stagnation_generations=meta.stagnation_generations,
        known_optimum=known_optimum(meta),
        best_island=best_island,
    )


def island_entries(meta: RunMeta, islands: Sequence[int], bests: Mapping[int, IslandBest]) -> list[Island]:
    ends = {
        island: IslandEnd(
            reason=end.termination_reason,
            generations=end.generations_completed,
            evaluations=end.evaluations_total,
            since_improvement=end.generations_since_improvement,
        )
        for island, end in meta.island_ends.items()
    }
    return [Island(island=island, best=bests.get(island), end=ends.get(island)) for island in islands]


def build_result(
    meta: RunMeta,
    islands: Sequence[int],
    search: Search,
    bests: dict[int, IslandBest],
    best_island: int | None,
    evaluations: Sequence[Evaluation],
    pairs: Sequence[tuple[str, str]],
    divergence: Callable[[], Divergence],
    config: Config,
    issues: Issues,
) -> Result:
    run = run_info(meta, islands, best_island)
    # A row whose fitness isn't a finite number is left out everywhere, not only from the graph.
    evaluations = [ev for ev in evaluations if math.isfinite(ev.fitness)]
    return Result(
        run=run,
        islands=island_entries(meta, run.islands, bests),
        history=history_columns(meta.generation_summaries),
        migration=Migration(routes=migration_routes(meta.route_migrants), deliveries=_deliveries(meta.arrivals)),
        search=search,
        analyses=run_analyses(run, evaluations, meta, config, bests, pairs, divergence),
        issues=issues,
    )
