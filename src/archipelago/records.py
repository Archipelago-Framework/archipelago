from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from hashlib import sha256
from json import dumps
from math import isfinite
from typing import Any, NamedTuple

from pydantic import ValidationError

from .encoding import genome as genome_mod
from .errors import SchemaError, UnsupportedEncoding
from .models import GenerationSummary, IslandEnd


class Evaluation(NamedTuple):
    island_id: int
    eval_index: int
    generation: int
    # Per-island record counter shared with the event stream; orders an island's records.
    seq: int
    t_wall: float
    individual_id: str
    parent_ids: tuple[str, ...]
    fitness: float
    genome_encoding: str
    genome_hash: str
    genome_repr: str | list[Any] | dict[str, Any]
    genome_repr_mode: str
    operator: str | None = None


@dataclass(frozen=True)
class MigrationCheckpoint:
    transfer_id: str
    generation: int
    source_island: int
    target_island: int
    pre_best_id: str | None
    pre_best_recorded: bool = False


def pre_receipt_leader(receipt: MigrationCheckpoint, arrival: Evaluation | None, rows: Mapping[str, Evaluation]) -> Evaluation | None:
    if arrival is None or arrival.island_id != receipt.target_island or arrival.generation != receipt.generation:
        return None
    before = rows.get(receipt.pre_best_id) if receipt.pre_best_id else None
    if before is not None and (
        before.island_id == receipt.target_island and before.eval_index < arrival.eval_index and before.generation <= receipt.generation
    ):
        return before
    return None


@dataclass(frozen=True)
class RunMeta:
    run_id: str
    algorithm: str
    benchmark: str
    # None when the run has migration switched off.
    migration_topology: str | None
    maximising: bool
    genome_encoding: str | None
    budget_per_island: int | None = None
    benchmark_params: dict[str, Any] = field(default_factory=dict)
    clock_offsets: dict[int, float] = field(default_factory=dict)
    # Island ids announced by island_start events.
    started_islands: tuple[int, ...] = ()
    # (origin individual id, arrived individual id), in event order.
    migrations: tuple[tuple[str, str], ...] = ()
    # Migrants per (source island, destination island).
    route_migrants: dict[tuple[int, int], int] = field(default_factory=dict)
    # (destination generation, source island, destination island, migrants, source generation) per migration
    arrivals: tuple[tuple[int, int, int, int, int], ...] = ()
    # First generation_end summary per (island id, generation).
    generation_summaries: dict[tuple[int, int], GenerationSummary] = field(default_factory=dict)
    island_ends: dict[int, IslandEnd] = field(default_factory=dict)
    stagnation_generations: int | None = None
    objective_direction_recorded: bool = False
    reference_benchmark_params: dict[str, Any] | None = None
    reference_algorithm_params: dict[str, Any] = field(default_factory=dict)
    landscape: dict[str, Any] = field(default_factory=dict)
    known_optimum: float | None = None
    instance: str | None = None
    migration_ids: dict[str, str] = field(default_factory=dict)
    generation_leaders: dict[tuple[int, int], tuple[str, float]] = field(default_factory=dict)
    selected_offspring: dict[tuple[int, int], tuple[str, ...]] = field(default_factory=dict)
    migration_replacements: dict[str, str] = field(default_factory=dict)
    migration_checkpoints: dict[str, MigrationCheckpoint] = field(default_factory=dict)
    leader_migrant_ancestors: dict[tuple[int, int], frozenset[str]] = field(default_factory=dict)
    emigration_changes: frozenset[tuple[int, int]] = frozenset()
    migration_interval: int | None = None
    migration_size: int | None = None
    copy_migrants: bool | None = None
    native_local_search: bool = False
    configured_islands: int | None = None
    experiment_seed: int | None = None
    search_config_id: str | None = None
    migration_config_id: str | None = None
    landscape_id: str | None = None


@dataclass(frozen=True)
class Run:
    meta: RunMeta
    evaluations: list[Evaluation]
    islands: list[int]

    def corrected_time(self, ev: Evaluation) -> float:
        return ev.t_wall + self.meta.clock_offsets.get(ev.island_id, 0.0)


def _field[T](row: Mapping[str, Any], index: int, name: str, convert: Callable[[Any], T]) -> T:
    value = row.get(name)
    if value is None:
        raise SchemaError(f"evaluation row {index}: missing required field {name!r}")
    try:
        return convert(value)
    except (TypeError, ValueError) as exc:
        raise SchemaError(f"evaluation row {index}: cannot parse field {name!r} ({value!r})") from exc


def _int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(value)
    return value


# A float field can arrive as a JSON int.
def _float(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(value)
    return float(value)


def _str(value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError(value)
    return value


def _parents(value: Any) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise TypeError(value)
    return tuple(_str(v) for v in value)


# A string (compact or expression), a list (full) or an object (composite encodings); never empty.
def _genome_repr(value: Any) -> str | list[Any] | dict[str, Any]:
    if not isinstance(value, (str, list, dict)) or not value:
        raise ValueError(value)
    return value


def parse_row(row: Mapping[str, Any], index: int) -> Evaluation:
    return Evaluation(
        island_id=_field(row, index, "island_id", _int),
        eval_index=_field(row, index, "eval_index", _int),
        generation=_field(row, index, "generation", _int),
        seq=_field(row, index, "seq", _int),
        t_wall=_field(row, index, "t_wall", _float),
        individual_id=_field(row, index, "individual_id", _str),
        parent_ids=_field(row, index, "parent_ids", _parents),
        fitness=_field(row, index, "fitness", _float),
        genome_encoding=_field(row, index, "genome_encoding", _str),
        genome_hash=_field(row, index, "genome_hash", _str),
        genome_repr=_field(row, index, "genome_repr", _genome_repr),
        genome_repr_mode=_field(row, index, "genome_repr_mode", _str),
        operator=row["operator"] if isinstance(row.get("operator"), str) else None,
    )


def parse_evaluations(rows: Sequence[Mapping[str, Any]]) -> list[Evaluation]:
    return [parse_row(row, i) for i, row in enumerate(rows)]


def _optional_int(value: Any) -> int | None:
    return None if value is None else int(value)


def _require(event: Mapping[str, Any], key: str) -> Any:
    value = event.get(key)
    if value is None:
        raise SchemaError(f"{event.get('type')} event: missing required field {key!r}")
    return value


# What the events have said so far. Batch folds every event at once; streaming folds them as
# they arrive (migration_arrive events go through the stream's ordering instead).
@dataclass
class EventLog:
    start: Mapping[str, Any] | None = None
    first_island: Mapping[str, Any] | None = None
    clock_offsets: dict[int, float] = field(default_factory=dict)
    started_islands: list[int] = field(default_factory=list)
    ended_islands: set[int] = field(default_factory=set)
    maximising: bool | None = None
    migrations: list[tuple[str, str]] = field(default_factory=list)
    migration_ids: dict[str, str] = field(default_factory=dict)
    generation_leaders: dict[tuple[int, int], tuple[str, float]] = field(default_factory=dict)
    selected_offspring: dict[tuple[int, int], tuple[str, ...]] = field(default_factory=dict)
    migration_replacements: dict[str, str] = field(default_factory=dict)
    migration_checkpoints: dict[str, MigrationCheckpoint] = field(default_factory=dict)
    leader_migrant_ancestors: dict[tuple[int, int], frozenset[str]] = field(default_factory=dict)
    emigration_changes: set[tuple[int, int]] = field(default_factory=set)
    route_migrants: dict[tuple[int, int], int] = field(default_factory=dict)
    arrivals: list[tuple[int, int, int, int, int]] = field(default_factory=list)
    generation_summaries: dict[tuple[int, int], GenerationSummary] = field(default_factory=dict)
    island_ends: dict[int, IslandEnd] = field(default_factory=dict)


def migration_pairs(event: Mapping[str, Any]) -> list[tuple[str, str]]:
    origins = event.get("origin_individual_ids") or ()
    arrived = event.get("arrived_individual_ids") or ()
    return [(str(o), str(a)) for o, a in zip(origins, arrived)]


# Adds a migration_arrive event's migrants to its route, and records when they arrived
def count_migrants(log: EventLog, event: Mapping[str, Any]) -> None:
    transfer = event.get("migration_id")
    if isinstance(transfer, str):
        for _, arrived in migration_pairs(event):
            log.migration_ids[arrived] = transfer
    # The runner fills the selected replacement slots with the first arrivals in order.
    for arrived, replaced in zip(event.get("arrived_individual_ids") or (), event.get("replaced_individual_ids") or ()):
        if isinstance(arrived, str) and isinstance(replaced, str):
            log.migration_replacements.setdefault(arrived, replaced)
    source, destination = event.get("source_island"), event.get("dest_island")
    arrivals = event.get("arrived_individual_ids") or ()
    migrants = len(arrivals)
    generation = event.get("dest_generation")
    if (
        isinstance(transfer, str)
        and type(source) is int
        and type(destination) is int
        and type(generation) is int
        and min(source, destination, generation) >= 0
    ):
        before = event.get("pre_migration_best_individual_id")
        checkpoint = MigrationCheckpoint(
            transfer, generation, source, destination, before if isinstance(before, str) else None, "pre_migration_best_individual_id" in event
        )
        for arrival in arrivals:
            if isinstance(arrival, str):
                log.migration_checkpoints.setdefault(arrival, checkpoint)
    if isinstance(source, int) and isinstance(destination, int) and migrants:
        log.route_migrants[(source, destination)] = log.route_migrants.get((source, destination), 0) + migrants
        generation, sent = event.get("dest_generation"), event.get("source_generation")
        if type(generation) is int and type(sent) is int:
            log.arrivals.append((generation, source, destination, migrants, sent))


# Keeps the first summary per island and generation, with only GenerationSummary's fields and non-finite values as None.
# A summary without a valid island and generation, or one that doesn't fit GenerationSummary, is skipped.
def record_generation(log: EventLog, event: Mapping[str, Any]) -> None:
    island, generation = event.get("island_id"), event.get("generation")
    if type(island) is not int or type(generation) is not int or generation < 0 or (island, generation) in log.generation_summaries:
        return
    fields = {key: event[key] for key in GenerationSummary.model_fields if key in event}
    finite = {key: None if isinstance(value, float) and not isfinite(value) else value for key, value in fields.items()}
    try:
        summary = GenerationSummary.model_validate(finite)
    except ValidationError:
        return
    log.generation_summaries[(island, generation)] = summary
    selected = event.get("selected_offspring_ids")
    if generation > 0 and isinstance(selected, list) and all(isinstance(identifier, str) and identifier for identifier in selected):
        log.selected_offspring[island, generation] = tuple(dict.fromkeys(selected))
    best = event.get("best_individual_id")
    if isinstance(best, str) and best and summary.best_fitness is not None:
        log.generation_leaders[(island, generation)] = best, summary.best_fitness
        ancestors = event.get("best_migrant_ancestor_ids")
        if isinstance(ancestors, list) and all(isinstance(token, str) and token for token in ancestors):
            log.leader_migrant_ancestors[(island, generation)] = frozenset(ancestors)
    if event.get("population_changed_by_emigration") is True:
        log.emigration_changes.add((island, generation))


# Keeps the first island_end per island, with only IslandEnd's fields.
def record_island_end(log: EventLog, event: Mapping[str, Any]) -> None:
    island = event.get("island_id")
    if type(island) is not int or island in log.island_ends:
        return
    try:
        log.island_ends[island] = IslandEnd(**{key: event[key] for key in IslandEnd.model_fields if key in event})
    except ValidationError:
        return


def apply_event(log: EventLog, event: Mapping[str, Any]) -> None:
    kind = event.get("type")
    if kind == "run_start" and log.start is None:
        log.start = event
    elif kind == "island_start":
        island_id = int(_require(event, "island_id"))
        log.started_islands.append(island_id)
        if log.first_island is None:
            log.first_island = event
        offset = event.get("clock_offset_ns")
        if offset is not None:
            log.clock_offsets[island_id] = offset / 1e9
    elif kind == "island_end":
        log.ended_islands.add(int(_require(event, "island_id")))
        record_island_end(log, event)
    elif kind == "generation_end":
        if log.maximising is None:
            log.maximising = event.get("maximising")
        record_generation(log, event)
    elif kind == "migration_arrive":
        log.migrations.extend(migration_pairs(event))
        count_migrants(log, event)


def run_meta(log: EventLog) -> RunMeta:
    start = log.start
    if start is None:
        raise SchemaError("no run_start event")
    datasets = start.get("datasets") or {}
    migration = start.get("migration") or {}
    config = start.get("config") or {}
    landscape = datasets.get("landscape")
    seed = config.get("seed") if isinstance(config, dict) else None
    maximising = log.maximising if log.maximising is not None else datasets.get("maximising")
    return RunMeta(
        run_id=str(_require(start, "run_id")),
        algorithm=str(_require(start, "algorithm")),
        benchmark=str(_require(start, "benchmark")),
        migration_topology=migration.get("topology") if migration.get("enabled", True) else None,
        maximising=bool(maximising),
        budget_per_island=_optional_int(start.get("evaluation_budget_per_island")),
        genome_encoding=log.first_island.get("genome_encoding") if log.first_island else None,
        benchmark_params=dict((log.first_island or {}).get("benchmark_params") or {}),
        reference_benchmark_params=config.get("benchmark_params") if isinstance(config.get("benchmark_params"), dict) else None,
        reference_algorithm_params=config.get("algorithm_params") if isinstance(config.get("algorithm_params"), dict) else {},
        landscape=landscape if isinstance(landscape, dict) else {},
        known_optimum=datasets.get("known_optimum"),
        instance=datasets.get("instance_sha256"),
        migration_ids=dict(log.migration_ids),
        generation_leaders=dict(log.generation_leaders),
        selected_offspring=dict(log.selected_offspring),
        migration_replacements=dict(log.migration_replacements),
        migration_checkpoints=dict(log.migration_checkpoints),
        leader_migrant_ancestors=dict(log.leader_migrant_ancestors),
        emigration_changes=frozenset(log.emigration_changes),
        migration_interval=migration.get("interval") if type(migration.get("interval")) is int else None,
        migration_size=migration.get("num_migrants") if type(migration.get("num_migrants")) is int else None,
        copy_migrants=migration.get("copy_migrants") if type(migration.get("copy_migrants")) is bool else None,
        native_local_search=start.get("lon_node_mode") == "native_local_search",
        configured_islands=start.get("num_islands") if type(start.get("num_islands")) is int and 0 < start["num_islands"] <= 1024 else None,
        experiment_seed=seed if type(seed) is int else None,
        search_config_id=_config_id(config, {"_runtime", "run_id", "seed", "benchmark", "benchmark_params", "migration", "description", "logging"}),
        migration_config_id=_config_id(migration, set()),
        landscape_id=_config_id(landscape, set()) if isinstance(landscape, dict) else None,
        clock_offsets=dict(log.clock_offsets),
        started_islands=tuple(log.started_islands),
        migrations=tuple(log.migrations),
        route_migrants=dict(log.route_migrants),
        arrivals=tuple(log.arrivals),
        generation_summaries=dict(log.generation_summaries),
        island_ends=dict(log.island_ends),
        stagnation_generations=_optional_int(((start.get("config") or {}).get("termination") or {}).get("stagnation_generations")),
        objective_direction_recorded=isinstance(maximising, bool),
    )


def _config_id(config: dict, exclude: set[str]) -> str | None:
    if not config or not isinstance(config, dict):
        return None
    try:
        payload = dumps({key: value for key, value in config.items() if key not in exclude}, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError):
        return None
    return sha256(payload.encode()).hexdigest()


def parse_events(events: Sequence[Mapping[str, Any]]) -> RunMeta:
    log = EventLog()
    for event in events:
        apply_event(log, event)
    return run_meta(log)


def parse_run(rows: Sequence[Mapping[str, Any]], events: Sequence[Mapping[str, Any]]) -> Run:
    meta = parse_events(events)
    evaluations = parse_evaluations(rows)

    # With no island_start events the encoding falls back to the first row's.
    encoding = meta.genome_encoding
    if encoding is None and evaluations:
        encoding = evaluations[0].genome_encoding
        meta = RunMeta(**{**meta.__dict__, "genome_encoding": encoding})
    if encoding is not None and encoding not in genome_mod.ENCODINGS:
        raise UnsupportedEncoding(f"unsupported genome encoding: {encoding}")
    for i, ev in enumerate(evaluations):
        if ev.genome_encoding != encoding:
            raise SchemaError(f"evaluation row {i}: genome_encoding {ev.genome_encoding!r} differs from the run's {encoding!r}")

    islands = sorted(set(meta.started_islands) | {ev.island_id for ev in evaluations})
    return Run(meta=meta, evaluations=evaluations, islands=islands)
