from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from .analyses.divergence import island_divergence
from .config import Config
from .encoding.features import FeatureSet, Unusable, build_features
from .errors import SchemaError
from .models import Counts, Result, Search
from .ordering import canonical_run
from .records import Run
from .result import build_issues, build_result, island_bests, pipeline
from .search.grouping import majority_labels
from .search.layout import JaccardMap, fit, jaccard_info, layout_info, refit_map, row_coords, uses_jaccard_map
from .search.stages import run_stages
from .search.state import GraphState, add_edges, add_migrations, add_rows, columns, set_coords, shown_nodes, to_graph


# Batch mode: cluster a finished run's logs in one go, with whole-run calibration.
# on_analysing is called once, when clustering is done and the analyses start.
def cluster_run(
    evaluations: Sequence[Mapping[str, Any]],
    events: Sequence[Mapping[str, Any]],
    config: Config | Mapping[str, Any] | None = None,
    on_analysing: Callable[[], None] | None = None,
) -> Result:
    result, _ = _cluster_run(evaluations, events, config, on_analysing, trace=False)
    return result


# cluster_run, also returning a trace of the per-row labels, node labels and layout
# coordinates, so the verification scripts can rebuild the graph independently.
def _cluster_run(
    evaluations: Sequence[Mapping[str, Any]],
    events: Sequence[Mapping[str, Any]],
    config: Config | Mapping[str, Any] | None = None,
    on_analysing: Callable[[], None] | None = None,
    trace: bool = True,
) -> tuple[Result, dict[str, Any] | None]:
    started = time.perf_counter()
    config = config if isinstance(config, Config) else Config.model_validate(config or {})
    run = canonical_run(evaluations, events)
    if run.meta.genome_encoding is None:
        raise SchemaError("The logs have no island_start events and no evaluations, so the genome encoding is unknown.")
    features, unusable = build_features(run, config.seed)
    return final_result(run, features, unusable, config, started, on_analysing, trace)


# The Result of a run in canonical order from its features, for both cluster_run and ClusterStream.finish().
# trace also returns what the verification scripts need.
def final_result(
    run: Run,
    features: FeatureSet,
    unusable: Unusable,
    config: Config,
    started: float,
    on_analysing: Callable[[], None] | None,
    trace: bool,
) -> tuple[Result, dict[str, Any] | None]:
    total = len(run.evaluations)
    usable = features.usable
    issues = build_issues(run.meta, unusable, total, run.conflicts, run.islands)

    assignment = run_stages(features, config)
    labels = assignment.labels
    hashes = [features.hashes[i] for i in usable.tolist()]
    node_labels, conflicts = majority_labels(features.islands[usable], hashes, labels[usable])
    if conflicts:
        issues.warnings.append(f"{conflicts} location(s) received more than one cluster label; the majority label was used.")

    jmap = JaccardMap() if uses_jaccard_map(run.meta, features.metric) else None
    projection, coords = (None, np.zeros((usable.size, 3))) if jmap is not None else fit(features.matrix[usable], config.seed)
    used = [run.evaluations[i] for i in usable.tolist()]
    state = GraphState(maximising=run.meta.maximising, weighted=assignment.row_weights is not None)
    add_rows(
        state,
        [ev.individual_id for ev in used],
        features.islands[usable],
        node_labels,
        np.array([ev.eval_index for ev in used], dtype=np.int64),
        np.array([ev.fitness for ev in used], dtype=np.float64),
        hashes,
        coords,
        np.array([ev.operator == "migration_arrival" for ev in used], dtype=bool),
    )
    # Parents on another island are migrated copies; migrations cover those.
    lineage = [
        (parent, child)
        for child, ev in enumerate(used)
        for parent in (state.row_of.get(parent_id) for parent_id in ev.parent_ids)
        if parent is not None and used[parent].island_id == ev.island_id
    ]
    add_edges(state, lineage)
    migrant_pairs = [(origin, arrived) for origin, arrived in run.meta.migrations if origin in state.row_of and arrived in state.row_of]
    add_migrations(state, [(state.row_of[origin], state.row_of[arrived]) for origin, arrived in migrant_pairs])
    dead: list[int] = []
    if assignment.row_weights is not None:
        np.maximum.at(state.weight, state.row_node[: state.rows], assignment.row_weights[usable])
        # A node fades when DenStream pruned the micro-cluster of every one of its rows by the
        # end of the run: those rows carry weight 0.
        dead = np.flatnonzero(state.weight[: state.nodes] <= 0).tolist()
        state.alive[dead] = False

    if jmap is not None:
        assert features.sets is not None
        refit_map(jmap, state, shown_nodes(state), features.sets, usable)
        coords = row_coords(jmap, state)
        set_coords(state, coords)

    span: dict[int, int] = {}
    for ev in run.evaluations:
        span[ev.island_id] = max(span.get(ev.island_id, 0), ev.eval_index + 1)
    cols = columns(state, span)
    graph = to_graph(cols)
    bests, best_island = island_bests(state, cols, used, run.meta.generation_summaries)
    elapsed = time.perf_counter() - started
    if on_analysing is not None:
        on_analysing()
    result = build_result(
        meta=run.meta,
        islands=run.islands,
        search=Search(
            graph=graph,
            layout=jaccard_info(jmap) if jmap is not None else layout_info(projection),
            pipeline=pipeline(
                config.stages,
                Counts(
                    evaluations=total,
                    rows_clustered=int(usable.size),
                    nodes=len(graph.nodes.id),
                    faded_nodes=len(dead) - int(cols["faded"].sum()) if assignment.row_weights is not None else None,
                ),
                assignment.resolved,
                assignment.diagnostics,
                elapsed,
            ),
        ),
        bests=bests,
        best_island=best_island,
        evaluations=run.evaluations,
        pairs=run.meta.migrations,
        divergence=lambda: island_divergence(
            features.matrix[usable],
            features.islands[usable],
            features.generations[usable],
            np.array([ev.seq for ev in used], dtype=np.int64),
            config.seed,
        ),
        config=config,
        issues=issues,
    )
    if not trace:
        return result, None
    node_label_of = dict(zip(usable.tolist(), node_labels.tolist()))
    return result, {
        "labels": labels,
        "row_weights": assignment.row_weights,
        "rows": [
            {
                "individual_id": ev.individual_id,
                "island_id": ev.island_id,
                "seq": ev.seq,
                "eval_index": ev.eval_index,
                "generation": ev.generation,
                "fitness": ev.fitness,
                "genome_hash": ev.genome_hash,
                "parent_ids": list(ev.parent_ids),
                "usable": bool(features.mask[i]),
                "stage_label": int(labels[i]) if features.mask[i] else None,
                "label": node_label_of.get(i),
            }
            for i, ev in enumerate(run.evaluations)
        ],
        "coords": coords,
        "dead_nodes": dead,
        "migration_pairs": migrant_pairs,
        "maximising": run.meta.maximising,
        "budget_per_island": run.meta.budget_per_island,
        "config": config,
    }
