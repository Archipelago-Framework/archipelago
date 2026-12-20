from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

import numpy as np

from archipelago.analyses.attractors.episodes import detect_episodes
from archipelago.analyses.attractors.locations import Representative, assign_locations, with_location
from archipelago.config import DRIFT_TOLERANCE, WEIGHT_TOLERANCE, AttractorConfig
from archipelago.models import AttractorEpisode, Graph, GraphDelta, Result
from archipelago.records import Evaluation, IslandEndEvent, RunMeta
from archipelago.search.state import GraphState, add_rows

# island, label, eval_index, fitness, genome hash
SpecRow = tuple[int, int, int, float, str]


# Add rows to a state. Default coords of row g (its global index) are (g, 2g, -g).
def add_spec(state: GraphState, rows: list[SpecRow], coords: np.ndarray | None = None, arrival: list[bool] | None = None) -> None:
    start = state.rows
    if coords is None:
        index = np.arange(start, start + len(rows), dtype=np.float64)
        coords = np.stack([index, 2 * index, -index], axis=1)
    add_rows(
        state,
        [f"r{start + i}" for i in range(len(rows))],
        np.array([r[0] for r in rows], dtype=np.int64),
        np.array([r[1] for r in rows], dtype=np.int64),
        np.array([r[2] for r in rows], dtype=np.int64),
        np.array([r[3] for r in rows], dtype=np.float64),
        [r[4] for r in rows],
        coords,
        None if arrival is None else np.array(arrival, dtype=bool),
    )


# A Result without its clustering time, the one field two runs of the same logs may differ in.
def scrubbed(result: Result) -> dict[str, Any]:
    dump = result.model_dump()
    dump["search"]["pipeline"]["elapsed_seconds"] = 0.0
    return dump


# A minimal viewer: holds what the deltas have told it, in the order GraphDelta documents.
@dataclass
class View:
    nodes: dict[int, dict[str, Any]]
    edges: dict[int, tuple[int, int, int]]
    migrations: dict[int, tuple[int, int, int]]
    island_best: set[int]
    overall_best: int | None = None
    overlap: float = 0.0


def new_view() -> View:
    return View({}, {}, {}, set())


def _columns_of(model: Any, skip: tuple[str, ...] = ()) -> dict[str, list]:
    return {name: getattr(model, name) for name in type(model).model_fields if name not in skip}


def _overwrite(view: View, model: Any) -> None:
    columns = _columns_of(model, skip=("id",))
    for position, node in enumerate(model.id):
        for name, values in columns.items():
            view.nodes[node][name] = values[position]


def apply_delta(view: View, delta: GraphDelta) -> None:
    columns = _columns_of(delta.new_nodes, skip=("id",))
    for position, node in enumerate(delta.new_nodes.id):
        assert node not in view.nodes
        view.nodes[node] = {name: values[position] for name, values in columns.items() if values is not None}
    _overwrite(view, delta.updated_nodes)
    _overwrite(view, delta.percentiles)
    if delta.weights is not None:
        _overwrite(view, delta.weights)
    if delta.positions is not None:
        _overwrite(view, delta.positions)
    gone = set(delta.removed_nodes)
    for node in gone:
        del view.nodes[node]
    for table in (view.edges, view.migrations):
        for key in [k for k, (s, t, _) in table.items() if s in gone or t in gone]:
            del table[key]
    for table, new, update, total in (
        (view.edges, delta.new_edges, delta.edge_updates, "weight"),
        (view.migrations, delta.new_migrations, delta.migration_updates, "count"),
    ):
        for i, key in enumerate(new.id):
            table[key] = (new.source[i], new.target[i], getattr(new, total)[i])
        for i, key in enumerate(update.id):
            source, target, _ = table[key]
            table[key] = (source, target, getattr(update, total)[i])
    view.island_best = set(delta.island_best)
    view.overall_best = delta.overall_best
    view.overlap = delta.overlap


EXACT_NODE_FIELDS = (
    "island",
    "x",
    "y",
    "z",
    "visits",
    "members",
    "mean_fitness",
    "best_fitness",
    "progress",
    "first_eval",
    "last_eval",
    "islands_sharing",
    "faded",
    "genome_hash",
)


# The viewer must equal the exact graph on every exact field; the percentile and weight may lag
# by the tolerances the module promises.
def assert_view_matches(view: View, graph: Graph, skip: tuple[str, ...] = ()) -> None:
    nodes = graph.nodes
    assert sorted(view.nodes) == nodes.id
    for position, node in enumerate(nodes.id):
        seen = view.nodes[node]
        for name in EXACT_NODE_FIELDS:
            if name not in skip:
                assert seen[name] == getattr(nodes, name)[position], (node, name)
        assert abs(seen["fitness_percentile"] - nodes.fitness_percentile[position]) <= DRIFT_TOLERANCE, node
        if nodes.weight is not None:
            assert abs(seen["weight"] - nodes.weight[position]) <= WEIGHT_TOLERANCE * abs(seen["weight"]) + 1e-15, node
    assert view.island_best == set(graph.island_best)
    assert view.overall_best == graph.overall_best
    edges = graph.edges
    assert view.edges == {i: (s, t, w) for i, s, t, w in zip(edges.id, edges.source, edges.target, edges.weight)}
    moves = graph.migrations
    assert view.migrations == {i: (s, t, c) for i, s, t, c in zip(moves.id, moves.source, moves.target, moves.count)}
    assert view.overlap == graph.overlap


# --- a small synthetic run of real-vector genomes ---


@dataclass
class SyntheticRun:
    rows: list[dict[str, Any]]
    events: list[dict[str, Any]]
    # Per island, its rows and migration_arrive events in seq order.
    records: dict[int, list[tuple[str, dict[str, Any]]]]
    start: list[dict[str, Any]]
    end: list[dict[str, Any]]


DIMENSION = 4


# Each island random-walks from its own start, every child has the previous individual as parent
# (every fifth also the one before), every seventh child repeats its parent's genome exactly.
# Times are laid out so the clock-corrected time is 0.5 * k + 0.1 * island.
# Migrants also keep their local parents, which only lineage analyses (not clustering) read.
def make_run(per_island: int = 100, islands: int = 3, seed: int = 1) -> SyntheticRun:
    rng = np.random.default_rng(seed)
    ids = {island: [f"i{island}-{k}" for k in range(per_island)] for island in range(islands)}
    records: dict[int, list[tuple[str, dict[str, Any]]]] = {}
    for island in range(islands):
        genome = np.full(DIMENSION, (island - 1) * 2.0)
        records[island] = []
        previous = genome
        for k in range(per_island):
            if k % 7 == 6:
                genome = previous
            else:
                genome = np.clip(np.round(previous + 0.3 * rng.normal(size=DIMENSION), 6), -5.0, 5.0)
            text = json.dumps(genome.tolist())
            parents = [ids[island][k - 1]] if k else []
            if k % 5 == 0 and k >= 2:
                parents.append(ids[island][k - 2])
            row = {
                "island_id": island,
                "eval_index": k,
                "generation": k // 10,
                "seq": 0,
                "t_wall": 1000.0 * island + 0.5 * k + 0.1 * island,
                "individual_id": ids[island][k],
                "parent_ids": parents,
                "fitness": float((genome**2).sum()),
                "genome_encoding": "real_vector",
                "genome_hash": hashlib.sha1(text.encode()).hexdigest()[:12],
                "genome_repr": genome.tolist(),
                "genome_repr_mode": "full",
                "operator": "trial" if k else "init",
            }
            records[island].append(("row", row))
            previous = genome
            if k in (50, 80):
                origin = ids[(island + 1) % islands][k - 20]
                row.update(operator="migration_arrival", origin_island=(island + 1) % islands, origin_individual_id=origin)
                event = {
                    "type": "migration_arrive",
                    "island_id": island,
                    "source_island": (island + 1) % islands,
                    "dest_island": island,
                    "dest_generation": k // 10,
                    "source_generation": k // 10 - 1,
                    "seq": 0,
                    "t_wall": 1000.0 * island + 0.5 * k + 0.1 * island + 0.01,
                    "origin_individual_ids": [origin],
                    "arrived_individual_ids": [ids[island][k]],
                }
                records[island].append(("event", event))
        for seq, (_, record) in enumerate(records[island]):
            record["seq"] = seq

    start = [
        {
            "type": "run_start",
            "run_id": "synthetic",
            "algorithm": "ga",
            "benchmark": "sphere",
            "num_islands": islands,
            "evaluation_budget": islands * per_island,
            "evaluation_budget_per_island": per_island,
            "datasets": {"maximising": False},
            "migration": {"topology": "ring"},
        },
        *(
            {
                "type": "island_start",
                "island_id": island,
                "genome_encoding": "real_vector",
                "benchmark_params": {"dimension": DIMENSION, "lower": -5.0, "upper": 5.0},
                "clock_offset_ns": int(-1000 * island * 10**9),
            }
            for island in range(islands)
        ),
    ]
    end = [
        *(
            {"type": "generation_end", "island_id": island, "generation": (per_island - 1) // 10, "maximising": False, "best_fitness": float(island)}
            for island in range(islands)
        ),
        *(
            {
                "type": "island_end",
                "island_id": island,
                "termination_reason": "stagnation",
                "generations_completed": per_island // 10,
                "evaluations_total": per_island,
                "generations_since_improvement": island,
            }
            for island in range(islands)
        ),
        {"type": "run_end"},
    ]
    events = [*start, *end, *(r for recs in records.values() for kind, r in recs if kind == "event")]
    rows = [r for recs in records.values() for kind, r in recs if kind == "row"]
    # The file order of a log: by clock-corrected time.
    rows.sort(key=lambda r: r["t_wall"] - 1000.0 * r["island_id"])
    return SyntheticRun(rows, events, records, start, end)


# --- evaluation histories for attractor tests ---


def attractor_history(*fitnesses: float, island: int = 0) -> list[Evaluation]:
    return [
        Evaluation(
            island_id=island,
            eval_index=i,
            generation=i // 10,
            seq=2 * i + 1,
            t_wall=float(i),
            individual_id=f"i{island}-{i + 1}",
            parent_ids=(),
            fitness=fitness,
            genome_encoding="real_vector",
            genome_hash=f"hash-{island}-{i + 1}",
            genome_repr=[float(i), 0.0],
            genome_repr_mode="full",
        )
        for i, fitness in enumerate(fitnesses)
    ]


def attractor_metadata(*sizes: int, maximising: bool = False) -> RunMeta:
    return RunMeta(
        "attractors",
        "test",
        "sphere",
        None,
        maximising,
        "real_vector",
        started_islands=tuple(range(len(sizes))),
        island_ends={
            island: IslandEndEvent(island_id=island, termination_reason="max_evaluations", generations_completed=0, evaluations_total=size)
            for island, size in enumerate(sizes)
        },
    )


def match_attractor_locations(
    *incumbents: Evaluation, epsilon: float = 1.0, params: dict[str, Any] | None = None
) -> tuple[list[Representative], list[AttractorEpisode]]:
    evaluations = []
    for island, incumbent in enumerate(incumbents):
        evaluations.extend((incumbent, attractor_history(9, 9, island=island)[1]))
    meta = attractor_metadata(*([2] * len(incumbents)))
    stalls, _ = detect_episodes(evaluations, meta, AttractorConfig(min_stall_evaluations=1))
    representatives, nodes = assign_locations(list(reversed(stalls)), params or {}, epsilon)
    return representatives, [with_location(stall.episode, nodes) for stall in stalls]
