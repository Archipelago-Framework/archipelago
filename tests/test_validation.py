from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from conftest import SyntheticRun, make_run, scrubbed

from archipelago import ClusterStream, Config, Result, SchemaError, Unavailable, cluster_run

CONFIG = Config(birch=True)


@pytest.fixture(autouse=True)
def small_warm_up(monkeypatch: pytest.MonkeyPatch) -> None:
    # The stream warms up and goes live part-way through these small runs, as it would on a real one.
    monkeypatch.setattr("archipelago.stream.WARMUP_ROWS", 20)


def run_in(streaming: bool, run: SyntheticRun) -> Result:
    if not streaming:
        return cluster_run(run.rows, run.events, CONFIG)
    stream = ClusterStream(CONFIG)
    half = len(run.rows) // 2
    # One case adds an event that isn't an object.
    events: list[Any] = run.events
    starts = [event for event in events if isinstance(event, dict) and event["type"] in ("run_start", "island_start")]
    stream.cluster(run.rows[:half], starts)
    stream.cluster(run.rows[half:], [event for event in events if not any(event is start for start in starts)])
    return stream.finish()


def both(run: SyntheticRun) -> tuple[Result, Result]:
    return run_in(False, run), run_in(True, run)


def first(run: SyntheticRun, kind: str) -> dict[str, Any]:
    return next(event for event in run.events if event["type"] == kind)


def first_row(run: SyntheticRun, island: int, eval_index: int) -> dict[str, Any]:
    return next(row for row in run.rows if row["island_id"] == island and row["eval_index"] == eval_index)


def as_permutation_without_size(run: SyntheticRun) -> None:
    for row in run.rows:
        row.update(genome_encoding="permutation", genome_repr=[0, 1, 2, 3])
    for event in run.events:
        if event["type"] == "island_start":
            event.update(genome_encoding="permutation", benchmark_params={})


# Each breaks one thing the search network can't be built without.
FATAL: list[tuple[str, Callable[[SyntheticRun], None], str]] = [
    ("no direction", lambda run: first(run, "run_start").pop("datasets"), "minimised or maximised"),
    ("direction as text", lambda run: first(run, "run_start").update(datasets={"maximising": "false"}), "must be true or false"),
    ("directions disagree", lambda run: first(run, "generation_end").update(maximising=True), "says maximising is true"),
    ("non-finite t_wall", lambda run: first_row(run, 1, 5).update(t_wall=float("nan")), "t_wall"),
    ("permutation without its size", as_permutation_without_size, "tour length"),
    ("an event that isn't an object", lambda run: run.events.append("run_end"), "JSON object"),
    ("a row that isn't an object", lambda run: run.rows.append(["row"]), "isn't a JSON object"),
    ("unreadable island_start island_id", lambda run: first(run, "island_start").update(island_id="0"), "island_id"),
]


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(("case", "breaks", "message"), FATAL, ids=[case for case, _, _ in FATAL])
def test_logs_the_network_cannot_be_built_from_raise_a_schema_error(
    streaming: bool, case: str, breaks: Callable[[SyntheticRun], None], message: str
) -> None:
    run = make_run(per_island=90, islands=2)
    breaks(run)
    with pytest.raises(SchemaError, match=message):
        run_in(streaming, run)


def strip_seq_from_summaries(run: SyntheticRun) -> None:
    summaries = [
        {"type": "generation_end", "island_id": island, "generation": g, "best_so_far_fitness": 10.0 - g} for island in (0, 1) for g in range(3)
    ]
    run.events[:] = [event for event in run.events if event["type"] != "generation_end"] + summaries


def without_island_starts(run: SyntheticRun, islands: set[int]) -> None:
    run.events[:] = [event for event in run.events if not (event["type"] == "island_start" and event["island_id"] in islands)]


def unplaceable_arrival(run: SyntheticRun) -> None:
    first(run, "migration_arrive").pop("seq")


def conflicting_redelivery(run: SyntheticRun) -> None:
    run.rows.append({**first_row(run, 0, 3), "fitness": 123.0})


def exact_redelivery(run: SyntheticRun) -> None:
    run.rows.append(dict(first_row(run, 0, 3)))


# Each breaks something optional or one row; the run is still analysed, and both modes say the same thing.
DEGRADED: list[tuple[str, Callable[[SyntheticRun], None], str | None]] = [
    ("budget as text", lambda run: first(run, "run_start").update(evaluation_budget_per_island="30"), "evaluation_budget_per_island"),
    ("stagnation as text", lambda run: first(run, "run_start").update(config={"termination": {"stagnation_generations": "x"}}), "stagnation"),
    ("topology as a number", lambda run: first(run, "run_start").update(migration={"topology": 5}), "topology"),
    ("migration as text", lambda run: first(run, "run_start").update(migration="ring"), "migration isn't an object"),
    ("clock offset as text", lambda run: first(run, "island_start").update(clock_offset_ns="x"), "clock_offset_ns"),
    ("bound as text", lambda run: first(run, "island_start")["benchmark_params"].update(lower="a"), "benchmark_params.lower"),
    ("num_islands as text", lambda run: first(run, "run_start").update(num_islands="2"), "num_islands isn't a whole number"),
    ("num_islands overstated", lambda run: first(run, "run_start").update(num_islands=4), "says the run has 4 islands"),
    ("num_islands missing", lambda run: first(run, "run_start").pop("num_islands"), "run_start has no num_islands"),
    ("no island_start", lambda run: without_island_starts(run, {0, 1}), "no island_start events"),
    ("an island without island_start", lambda run: without_island_starts(run, {1}), "Island 1 has evaluations but no island_start"),
    ("unreadable summary field", lambda run: first(run, "generation_end").update(diversity_metric=5), "diversity_metric"),
    ("island_end without a reason", lambda run: first(run, "island_end").pop("termination_reason"), "termination_reason"),
    ("migration_arrive without a seq", unplaceable_arrival, "seq, island_id or t_wall"),
    ("summaries without a seq", strip_seq_from_summaries, None),
    ("a row delivered twice", exact_redelivery, None),
    ("a row delivered twice, changed", conflicting_redelivery, "island 0 record"),
    ("non-finite fitness", lambda run: first_row(run, 1, 7).update(fitness=float("inf")), "isn't a finite number"),
    ("a genome of another length", lambda run: first_row(run, 1, 9).update(genome_repr=[0.0, 0.0, 0.0]), "malformed genome"),
]


@pytest.mark.parametrize(("case", "breaks", "warning"), DEGRADED, ids=[case for case, _, _ in DEGRADED])
def test_batch_and_stream_degrade_the_same_way(case: str, breaks: Callable[[SyntheticRun], None], warning: str | None) -> None:
    run = make_run(per_island=90, islands=2)
    breaks(run)
    batch, streamed = both(run)

    if warning is None:
        assert batch.issues.warnings == []
    else:
        assert any(warning in text for text in batch.issues.warnings), batch.issues.warnings
    assert batch.search.pipeline.counts.evaluations == 180
    assert scrubbed(batch) == scrubbed(streamed)


def test_events_without_a_seq_all_count() -> None:
    run = make_run(per_island=90, islands=2)
    strip_seq_from_summaries(run)
    for result in both(run):
        assert len(result.history.generation) == 6


def test_a_non_finite_fitness_leaves_out_one_row_not_attribution() -> None:
    run = make_run(per_island=90, islands=2)
    first_row(run, 1, 7)["fitness"] = float("nan")
    for result in both(run):
        assert result.issues.malformed_rows == 1
        assert not isinstance(result.analyses.attribution, Unavailable)


@pytest.mark.parametrize(
    ("breaks", "message"),
    [
        (lambda event: event.pop("arrived_individual_ids"), "not which individuals moved"),
        (lambda event: event.update(arrived_individual_ids=["nobody"]), "can be found among the evaluations"),
        (lambda event: event.pop("t_wall"), "have no seq, island_id or t_wall"),
    ],
)
def test_migration_outcomes_are_unavailable_when_logged_migrations_cannot_be_used(breaks: Callable[[dict[str, Any]], None], message: str) -> None:
    run = make_run(per_island=90, islands=2)
    for event in run.events:
        if event["type"] == "migration_arrive":
            breaks(event)
    for result in both(run):
        outcomes = result.analyses.migration_outcomes
        assert isinstance(outcomes, Unavailable) and message in outcomes.detail
