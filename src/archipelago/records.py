from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from math import isfinite
from typing import Any, NamedTuple

from pydantic import BaseModel, ValidationError

from .encoding import genome as genome_mod
from .errors import SchemaError, UnsupportedEncoding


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
    # What produced the individual, e.g. migration_arrival; None when the record leaves it out.
    operator: str | None = None
    gp_exact_constants: object = None
    # A migrant's source island and the id of its copy there, which lineage analyses follow across islands.
    origin_island: int | None = None
    origin_individual_id: str | None = None


class GenerationEndEvent(BaseModel):
    island_id: int
    generation: int
    evaluations_total: int | None = None
    best_fitness: float | None = None
    best_so_far_fitness: float | None = None
    mean_fitness: float | None = None
    std_fitness: float | None = None
    diversity: float | None = None
    diversity_metric: str | None = None
    diversity_sample_size: int | None = None


class IslandEndEvent(BaseModel):
    island_id: int
    termination_reason: str
    generations_completed: int
    evaluations_total: int
    generations_since_improvement: int | None = None


@dataclass(frozen=True)
class MigrationCheckpoint:
    generation: int
    source_island: int
    target_island: int
    pre_best_id: str | None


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
    generation_summaries: dict[tuple[int, int], GenerationEndEvent] = field(default_factory=dict)
    island_ends: dict[int, IslandEndEvent] = field(default_factory=dict)
    stagnation_generations: int | None = None
    num_islands: int | None = None
    evaluation_budget: int | None = None
    # migration_arrive events placed in their island's records, and those left out because they couldn't be.
    arrival_events: int = 0
    skipped_arrivals: int = 0
    # What the events got wrong without it stopping the run, one sentence each.
    warnings: tuple[str, ...] = ()
    # The first island_start's algorithm_params per island.
    island_algorithm_params: dict[int, dict[str, Any]] = field(default_factory=dict)
    problem: dict[str, Any] = field(default_factory=dict)
    known_optimum: float | None = None
    migration_ids: dict[str, str] = field(default_factory=dict)
    generation_leaders: dict[tuple[int, int], tuple[str, float]] = field(default_factory=dict)
    migration_checkpoints: dict[str, MigrationCheckpoint] = field(default_factory=dict)
    migration_interval: int | None = None
    copy_migrants: bool | None = None


@dataclass(frozen=True)
class Run:
    meta: RunMeta
    evaluations: list[Evaluation]
    islands: list[int]
    conflicts: tuple[tuple[int, int], ...] = ()

    def corrected_time(self, ev: Evaluation) -> float:
        return ev.t_wall + self.meta.clock_offsets.get(ev.island_id, 0.0)


def _field[T](row: Mapping[str, Any], index: int, name: str, convert: Callable[[Any], T]) -> T:
    value = row.get(name)
    if value is None:
        raise SchemaError(f"Evaluation row {index} is missing the field {name!r}.")
    try:
        return convert(value)
    except (TypeError, ValueError) as exc:
        raise SchemaError(f"Evaluation row {index} has an unreadable value for {name!r}: {value!r}.") from exc


def _int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(value)
    return value


# A float field can arrive as a JSON int.
def _float(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(value)
    return float(value)


def _finite_float(value: Any) -> float:
    number = _float(value)
    if not isfinite(number):
        raise ValueError(value)
    return number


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


def parse_row(row: object, index: int) -> Evaluation:
    if not isinstance(row, Mapping):
        raise SchemaError(f"Evaluation row {index} isn't a JSON object.")
    operator = row.get("operator")
    origin_island, origin_id = row.get("origin_island"), row.get("origin_individual_id")
    return Evaluation(
        island_id=_field(row, index, "island_id", _int),
        eval_index=_field(row, index, "eval_index", _int),
        generation=_field(row, index, "generation", _int),
        seq=_field(row, index, "seq", _int),
        t_wall=_field(row, index, "t_wall", _finite_float),
        individual_id=_field(row, index, "individual_id", _str),
        parent_ids=_field(row, index, "parent_ids", _parents),
        fitness=_field(row, index, "fitness", _float),
        genome_encoding=_field(row, index, "genome_encoding", _str),
        genome_hash=_field(row, index, "genome_hash", _str),
        genome_repr=_field(row, index, "genome_repr", _genome_repr),
        genome_repr_mode=_field(row, index, "genome_repr_mode", _str),
        operator=operator if isinstance(operator, str) else None,
        gp_exact_constants=row.get("gp_exact_constants"),
        origin_island=origin_island if isinstance(origin_island, int) and not isinstance(origin_island, bool) else None,
        origin_individual_id=origin_id if isinstance(origin_id, str) else None,
    )


def parse_evaluations(rows: Sequence[Mapping[str, Any]]) -> list[Evaluation]:
    return [parse_row(row, i) for i, row in enumerate(rows)]


def optional_count(value: Any) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _number(value: Any) -> bool:
    return type(value) in (int, float) and isfinite(value)


def _require(event: Mapping[str, Any], key: str) -> Any:
    value = event.get(key)
    if value is None:
        raise SchemaError(f"A {event.get('type')} event is missing the field {key!r}.")
    return value


def _island(event: Mapping[str, Any]) -> int:
    island = _require(event, "island_id")
    if type(island) is not int:
        raise SchemaError(f"A {event.get('type')} event has an unreadable value for 'island_id': {island!r}.")
    return island


def _ids(event: Mapping[str, Any], key: str) -> list[Any]:
    value = event.get(key)
    return value if isinstance(value, list) else []


# What the events have said so far. Batch folds every event at once; streaming folds them as
# they arrive (migration_arrive events go through the stream's ordering instead).
@dataclass
class EventLog:
    start: Mapping[str, Any] | None = None
    first_island: Mapping[str, Any] | None = None
    clock_offsets: dict[int, float] = field(default_factory=dict)
    started_islands: list[int] = field(default_factory=list)
    ended_islands: set[int] = field(default_factory=set)
    # Every maximising a generation_end carried; each must agree with run_start's.
    summary_directions: set[bool] = field(default_factory=set)
    migrations: list[tuple[str, str]] = field(default_factory=list)
    migration_ids: dict[str, str] = field(default_factory=dict)
    generation_leaders: dict[tuple[int, int], tuple[str, float]] = field(default_factory=dict)
    migration_checkpoints: dict[str, MigrationCheckpoint] = field(default_factory=dict)
    route_migrants: dict[tuple[int, int], int] = field(default_factory=dict)
    arrivals: list[tuple[int, int, int, int, int]] = field(default_factory=list)
    generation_summaries: dict[tuple[int, int], GenerationEndEvent] = field(default_factory=dict)
    island_ends: dict[int, IslandEndEvent] = field(default_factory=dict)
    island_algorithm_params: dict[int, dict[str, Any]] = field(default_factory=dict)
    # migration_arrive events placed in their island's records.
    arrival_events: int = 0
    # (event type, field): how many events had that optional field unreadable, so it was ignored.
    ignored: Counter[tuple[str, str]] = field(default_factory=Counter)
    # (event type, field): how many events were skipped because that field was missing or unreadable.
    skipped: Counter[tuple[str, str]] = field(default_factory=Counter)


# What has already arrived, so a redelivered record counts once in both modes.
@dataclass
class Seen:
    rows: dict[tuple[int, int], Evaluation] = field(default_factory=dict)
    events: set[tuple[Any, ...]] = field(default_factory=set)
    # (island, seq) of repeated rows whose contents differ from the first copy.
    conflicts: list[tuple[int, int]] = field(default_factory=list)


# False if this event was delivered before; only an event with a seq can be recognised, so the rest are all kept.
# That is safe because every event type except migration_arrive keeps its first copy.
def first_event(seen: Seen, event: object) -> bool:
    if not isinstance(event, Mapping):
        raise SchemaError(f"Every event must be a JSON object, but one is {type(event).__name__}.")
    if event.get("seq") is None:
        return True
    key = (event.get("emitter"), event.get("island_id"), event.get("seq"), event.get("type"))
    if key in seen.events:
        return False
    seen.events.add(key)
    return True


def first_row(seen: Seen, ev: Evaluation) -> bool:
    key = (ev.island_id, ev.seq)
    first = seen.rows.get(key)
    if first is None:
        seen.rows[key] = ev
        return True
    if first != ev:
        seen.conflicts.append(key)
    return False


# Where a migration_arrive event sits in its island's records; None, counted as skipped, when it can't be placed.
def arrival_position(log: EventLog, event: Mapping[str, Any]) -> tuple[int, int, float] | None:
    seq, island, t_wall = event.get("seq"), event.get("island_id"), event.get("t_wall")
    if type(seq) is int and type(island) is int and _number(t_wall):
        log.arrival_events += 1
        return seq, island, float(t_wall)
    log.skipped["migration_arrive", "seq, island_id or t_wall"] += 1
    return None


def migration_pairs(event: Mapping[str, Any]) -> list[tuple[str, str]]:
    return [(str(o), str(a)) for o, a in zip(_ids(event, "origin_individual_ids"), _ids(event, "arrived_individual_ids"))]


# Adds a migration_arrive event's migrants to its route, and records when they arrived
def count_migrants(log: EventLog, event: Mapping[str, Any]) -> None:
    transfer = event.get("migration_id")
    if isinstance(transfer, str):
        for _, arrived in migration_pairs(event):
            log.migration_ids[arrived] = transfer
    source, destination = event.get("source_island"), event.get("dest_island")
    arrivals = _ids(event, "arrived_individual_ids")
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
        checkpoint = MigrationCheckpoint(generation, source, destination, before if isinstance(before, str) else None)
        for arrival in arrivals:
            if isinstance(arrival, str):
                log.migration_checkpoints.setdefault(arrival, checkpoint)
    if type(source) is int and type(destination) is int and migrants:
        log.route_migrants[(source, destination)] = log.route_migrants.get((source, destination), 0) + migrants
        generation, sent = event.get("dest_generation"), event.get("source_generation")
        if type(generation) is int and type(sent) is int:
            log.arrivals.append((generation, source, destination, migrants, sent))


# The event's fields as the model, with non-finite numbers as None and unreadable optional fields left out and counted.
# None, counted as skipped, when a required field is missing or unreadable.
def _validated[M: BaseModel](log: EventLog, kind: str, model: type[M], event: Mapping[str, Any]) -> M | None:
    fields = {key: event[key] for key in model.model_fields if key in event}
    fields = {key: None if isinstance(value, float) and not isfinite(value) else value for key, value in fields.items()}
    try:
        return model.model_validate(fields)
    except ValidationError as error:
        bad = {str(issue["loc"][0]) for issue in error.errors() if issue["loc"]}
    required = sorted(bad & {name for name, info in model.model_fields.items() if info.is_required()})
    if required:
        log.skipped[kind, required[0]] += 1
        return None
    for key in bad:
        log.ignored[kind, key] += 1
    return model.model_validate({key: value for key, value in fields.items() if key not in bad})


# Keeps the first summary per island and generation, with only GenerationEndEvent's fields.
def record_generation(log: EventLog, event: Mapping[str, Any]) -> None:
    island, generation = event.get("island_id"), event.get("generation")
    if type(island) is not int or type(generation) is not int or generation < 0:
        log.skipped["generation_end", "island_id or generation"] += 1
        return
    if (island, generation) in log.generation_summaries:
        return
    summary = _validated(log, "generation_end", GenerationEndEvent, event)
    if summary is None:
        return
    log.generation_summaries[(island, generation)] = summary
    best = event.get("best_individual_id")
    if isinstance(best, str) and best and summary.best_fitness is not None:
        log.generation_leaders[(island, generation)] = best, summary.best_fitness


def apply_event(log: EventLog, event: Mapping[str, Any]) -> None:
    kind = event.get("type")
    if kind == "run_start" and log.start is None:
        log.start = event
    elif kind == "island_start":
        island_id = _island(event)
        log.started_islands.append(island_id)
        if log.first_island is None:
            log.first_island = event
        params = event.get("algorithm_params")
        if isinstance(params, Mapping):
            log.island_algorithm_params.setdefault(island_id, dict(params))
        offset = event.get("clock_offset_ns")
        if _number(offset):
            log.clock_offsets[island_id] = offset / 1e9
        elif offset is not None:
            log.ignored["island_start", "clock_offset_ns"] += 1
    elif kind == "island_end":
        island_id = _island(event)
        log.ended_islands.add(island_id)
        if island_id not in log.island_ends:
            end = _validated(log, "island_end", IslandEndEvent, event)
            if end is not None:
                log.island_ends[island_id] = end
    elif kind == "generation_end":
        direction = event.get("maximising")
        if isinstance(direction, bool):
            log.summary_directions.add(direction)
        elif direction is not None:
            log.ignored["generation_end", "maximising"] += 1
        record_generation(log, event)
    elif kind == "migration_arrive" and arrival_position(log, event) is not None:
        log.migrations.extend(migration_pairs(event))
        count_migrants(log, event)


def _event_warnings(log: EventLog) -> list[str]:
    def events(count: int, kind: str) -> str:
        return f"{count} {kind} event{'' if count == 1 else 's'}"

    ignored = [f"{events(count, kind)} had an unreadable {name}, which was ignored." for (kind, name), count in sorted(log.ignored.items())]
    skipped = [
        f"{events(count, kind)} had a missing or unreadable {name} and {'was' if count == 1 else 'were'} skipped."
        for (kind, name), count in sorted(log.skipped.items())
    ]
    return ignored + skipped


def _json(value: bool) -> str:
    return "true" if value else "false"


def run_meta(log: EventLog) -> RunMeta:
    start = log.start
    if start is None:
        raise SchemaError("The logs have no run_start event.")
    warnings: list[str] = []

    def section(parent: Mapping[str, Any], key: str, name: str) -> Mapping[str, Any]:
        value = parent.get(key)
        if value is None or isinstance(value, Mapping):
            return value or {}
        warnings.append(f"{name} isn't an object, so it was ignored.")
        return {}

    def count(parent: Mapping[str, Any], key: str, name: str) -> int | None:
        value = parent.get(key)
        number = optional_count(value)
        if value is not None and number is None:
            warnings.append(f"{name} isn't a whole number, so it was ignored.")
        return number

    datasets = section(start, "datasets", "run_start's datasets")
    maximising = datasets.get("maximising")
    if maximising is None:
        raise SchemaError(
            "The logs don't say whether the objective is minimised or maximised: run_start needs datasets.maximising, set to true or false."
        )
    if not isinstance(maximising, bool):
        raise SchemaError(f"run_start's datasets.maximising must be true or false, not {maximising!r}.")
    if log.summary_directions - {maximising}:
        raise SchemaError(f"A generation_end event says maximising is {_json(not maximising)}, but run_start says {_json(maximising)}.")
    migration = section(start, "migration", "run_start's migration")
    termination = section(section(start, "config", "run_start's config"), "termination", "run_start's config.termination")
    topology = migration.get("topology")
    if topology is not None and not isinstance(topology, str):
        warnings.append("run_start's migration.topology isn't text, so it was ignored.")
        topology = None
    benchmark_params = dict(section(log.first_island or {}, "benchmark_params", "island_start's benchmark_params"))
    for bound in ("lower", "upper"):
        value = benchmark_params.get(bound)
        if value is not None and not (_number(value) or (isinstance(value, list) and value and all(_number(v) for v in value))):
            del benchmark_params[bound]
            warnings.append(f"island_start's benchmark_params.{bound} isn't a number or a list of numbers, so it was ignored.")
    problem = datasets.get("problem")
    return RunMeta(
        run_id=str(_require(start, "run_id")),
        algorithm=str(_require(start, "algorithm")),
        benchmark=str(_require(start, "benchmark")),
        migration_topology=topology if migration.get("enabled", True) else None,
        maximising=maximising,
        budget_per_island=count(start, "evaluation_budget_per_island", "run_start's evaluation_budget_per_island"),
        genome_encoding=log.first_island.get("genome_encoding") if log.first_island else None,
        benchmark_params=benchmark_params,
        problem=problem if isinstance(problem, dict) else {},
        known_optimum=datasets.get("known_optimum"),
        migration_ids=dict(log.migration_ids),
        generation_leaders=dict(log.generation_leaders),
        migration_checkpoints=dict(log.migration_checkpoints),
        migration_interval=migration.get("interval") if type(migration.get("interval")) is int else None,
        copy_migrants=migration.get("copy_migrants") if type(migration.get("copy_migrants")) is bool else None,
        clock_offsets=dict(log.clock_offsets),
        started_islands=tuple(log.started_islands),
        migrations=tuple(log.migrations),
        route_migrants=dict(log.route_migrants),
        arrivals=tuple(log.arrivals),
        generation_summaries=dict(log.generation_summaries),
        island_ends=dict(log.island_ends),
        stagnation_generations=count(termination, "stagnation_generations", "run_start's config.termination.stagnation_generations"),
        num_islands=count(start, "num_islands", "run_start's num_islands"),
        evaluation_budget=count(start, "evaluation_budget", "run_start's evaluation_budget"),
        arrival_events=log.arrival_events,
        skipped_arrivals=log.skipped["migration_arrive", "seq, island_id or t_wall"],
        warnings=tuple(warnings + _event_warnings(log)),
        island_algorithm_params=dict(log.island_algorithm_params),
    )


def parse_events(events: Sequence[Mapping[str, Any]], seen: Seen | None = None) -> RunMeta:
    log = EventLog()
    seen = seen if seen is not None else Seen()
    for event in events:
        if first_event(seen, event):
            apply_event(log, event)
    return run_meta(log)


def parse_run(rows: Sequence[Mapping[str, Any]], events: Sequence[Mapping[str, Any]]) -> Run:
    seen = Seen()
    meta = parse_events(events, seen)
    evaluations = [ev for ev in parse_evaluations(rows) if first_row(seen, ev)]

    # With no island_start events the encoding falls back to the first row's.
    encoding = meta.genome_encoding
    if encoding is None and evaluations:
        encoding = evaluations[0].genome_encoding
        meta = RunMeta(**{**meta.__dict__, "genome_encoding": encoding})
    if encoding is not None and encoding not in genome_mod.ENCODINGS:
        raise UnsupportedEncoding(f"The genome encoding {encoding!r} isn't supported.")
    for ev in evaluations:
        if ev.genome_encoding != encoding:
            raise SchemaError(f"Evaluation {ev.individual_id} uses the genome encoding {ev.genome_encoding!r}, but the run uses {encoding!r}.")

    islands = sorted(set(meta.started_islands) | {ev.island_id for ev in evaluations})
    return Run(meta=meta, evaluations=evaluations, islands=islands, conflicts=tuple(seen.conflicts))
