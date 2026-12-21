from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest
from conftest import SyntheticRun, apply_delta, assert_view_matches, make_run, new_view, scrubbed

import archipelago.result
from archipelago import Attractors, Attribution, ClusterStream, Config, Result, Unavailable, Update, cluster_run
from archipelago.records import run_meta
from archipelago.search.state import columns, to_graph

STREAM_CONFIG = {"lsh": True, "birch": True, "denstream": True}


@pytest.fixture(scope="module")
def run() -> SyntheticRun:
    return make_run(per_island=100, islands=3)


def no_non_finite(text: str) -> dict[str, Any]:
    def reject(token: str) -> None:
        raise AssertionError(f"non-finite value in output: {token}")

    return json.loads(text, parse_constant=reject)


@pytest.mark.parametrize("stages", [{"lsh": True, "birch": True}, {"birch": True}, {"denstream": True, "birch": True}])
def test_cluster_run_invariants(run: SyntheticRun, stages: dict[str, bool]) -> None:
    result = cluster_run(run.rows, run.events, Config(**stages))
    graph = result.search.graph
    nodes = graph.nodes
    counts = result.search.pipeline.counts
    assert counts.evaluations == 300 and counts.rows_clustered == 300
    if "denstream" in stages:
        assert sum(nodes.visits) <= 300
        assert counts.faded_nodes is not None
    else:
        assert sum(nodes.visits) == 300
        assert counts.faded_nodes is None
    assert counts.nodes == len(nodes.id)
    assert [island.island for island in result.islands] == result.run.islands == [0, 1, 2]
    bests = {island.island: island.best for island in result.islands if island.best is not None}
    for island, best in bests.items():
        island_rows = [r for r in run.rows if r["island_id"] == island]
        lowest = min(r["fitness"] for r in island_rows)
        first = min((r for r in island_rows if r["fitness"] == lowest), key=lambda r: r["eval_index"])
        assert (best.fitness, best.individual_id, best.generation) == (lowest, first["individual_id"], first["generation"])
    assert list(bests) == [0, 1, 2]
    # Each island's best node is on that island and holds its best fitness.
    best_node = {nodes.island[nodes.id.index(node)]: node for node in graph.island_best}
    assert set(best_node) == set(bests)
    assert all(nodes.best_fitness[nodes.id.index(best_node[island])] == best.fitness for island, best in bests.items())
    assert {n for n, faded in zip(nodes.id, nodes.faded) if faded} <= set(graph.island_best)
    # Fitness is the sphere function, so the run best is the lowest island best.
    assert result.run.best_island is not None
    assert bests[result.run.best_island].fitness == min(b.fitness for b in bests.values())
    assert graph.overall_best == best_node[result.run.best_island]
    live = set(nodes.id)
    assert nodes.id == sorted(live)
    assert all(s in live and t in live and s != t for s, t in zip(graph.edges.source, graph.edges.target))
    assert all(s in live and t in live and s != t for s, t in zip(graph.migrations.source, graph.migrations.target))
    assert all(w >= 1 for w in graph.edges.weight)
    assert all(0.0 <= p <= 1.0 for p in nodes.fitness_percentile) and all(0.0 <= p <= 1.0 for p in nodes.progress)
    assert all(-1.0 <= c <= 1.0 for c in nodes.x + nodes.y + nodes.z)
    assert result.run.islands == [0, 1, 2]
    no_non_finite(result.model_dump_json())


def chunks(run: SyntheticRun, order: list[int], size: int, redeliver: int) -> Iterator[tuple[list[dict], list[dict]]]:
    # Islands take turns in blocks of `size` records, each island's records in seq order; every call
    # also repeats the last `redeliver` records of the previous block (and the start events once).
    cursor = dict.fromkeys(order, 0)
    previous: tuple[list[dict], list[dict]] = ([], [])
    first = True
    while any(cursor[i] < len(run.records[i]) for i in order):
        for island in order:
            block = run.records[island][cursor[island] : cursor[island] + size]
            cursor[island] += size
            rows = [r for kind, r in block if kind == "row"]
            events = [r for kind, r in block if kind == "event"]
            if first:
                events = [*run.start, *events]
                first = False
            sent = (previous[0][-redeliver:] + rows, previous[1][-redeliver:] + events) if redeliver else (rows, events)
            previous = (rows, events)
            yield sent
    yield [], list(run.end)


def stream_through(run: SyntheticRun, order: list[int], size: int, redeliver: int, config: Config | None = None) -> tuple[list[Update], Result]:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("archipelago.stream.WARMUP_ROWS", 50)
        stream = ClusterStream(config if config is not None else STREAM_CONFIG)
        updates = [stream.cluster(rows, events) for rows, events in chunks(run, order, size, redeliver)]
        return updates, stream.finish()


@pytest.fixture(scope="module")
def streamed(run: SyntheticRun) -> dict[str, tuple[list[Update], Result]]:
    return {
        "a": stream_through(run, [0, 1, 2], size=20, redeliver=0),
        "b": stream_through(run, [2, 0, 1], size=13, redeliver=4),
    }


def test_stream_result_is_independent_of_chunking_interleaving_and_redelivery(streamed: dict[str, tuple[list[Update], Result]]) -> None:
    (updates_a, a), (_updates_b, b) = streamed["a"], streamed["b"]
    assert any(u.status == "warming_up" for u in updates_a) and updates_a[-1].status == "live"
    assert a.search.pipeline.counts.evaluations == 300
    assert scrubbed(a) == scrubbed(b)
    no_non_finite(a.model_dump_json())


def test_batch_and_stream_count_each_migrant_once(run: SyntheticRun, streamed: dict[str, tuple[list[Update], Result]]) -> None:
    # Island i receives two migrants from island i + 1, at generations 5 and 8, each sent a generation earlier.
    # The streamed variant "b" also redelivers events.
    expected = [(0, 2, 2), (1, 0, 2), (2, 1, 2)]
    arrivals = [(g, (d + 1) % 3, d, 1, g - 1) for g in (5, 8) for d in range(3)]
    batch = cluster_run(run.rows, run.events, STREAM_CONFIG)
    for result in (batch, *(result for _, result in streamed.values())):
        deliveries = result.migration.deliveries
        assert [(r.source, r.target, r.migrants) for r in result.migration.routes] == expected
        columns = (deliveries.generation, deliveries.source, deliveries.target, deliveries.migrants, deliveries.source_generation)
        assert list(zip(*columns)) == sorted(arrivals)


def test_batch_and_stream_give_the_same_attribution(run: SyntheticRun, streamed: dict[str, tuple[list[Update], Result]]) -> None:
    batch = cluster_run(run.rows, run.events, STREAM_CONFIG).analyses.attribution
    assert isinstance(batch, Attribution)
    assert batch.coverage.supported == batch.coverage.evaluations == 300
    assert batch.routes.players
    for _, result in streamed.values():
        assert result.analyses.attribution == batch


def _attractors(result: Result) -> Attractors:
    analysis = result.analyses.attractors
    assert isinstance(analysis, Attractors), analysis
    return analysis


def _attractor_result(run: SyntheticRun, config: Config, streaming: bool) -> Result:
    if not streaming:
        return cluster_run(run.rows, run.events, config)
    stream = ClusterStream(config)
    stream.cluster(run.rows, run.events)
    return stream.finish()


def test_batch_and_stream_compute_the_same_attractors_across_clustering_settings_and_replay(run: SyntheticRun) -> None:
    settings = {"min_stall_evaluations": 3}
    batch_config = Config(birch=True, attractors=settings)
    stream_config = Config(**STREAM_CONFIG, denstream_half_life=0.1, attractors=settings)
    batch = _attractors(cluster_run(run.rows, run.events, batch_config))
    assert {episode.status for episode in batch.episodes} == {"completed", "censored"} and batch.edges
    assert batch.coverage.complete
    expected = batch.model_dump()
    for order, size, redeliver in (([0, 1, 2], 20, 0), ([2, 0, 1], 13, 4)):
        updates, result = stream_through(run, order, size, redeliver, stream_config)
        assert all("analyses" not in update.model_dump() for update in updates)
        assert _attractors(result).model_dump() == expected
        assert Result.model_validate_json(result.model_dump_json()).analyses.attractors == result.analyses.attractors


def test_stream_releases_remaining_rows_for_attractors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("archipelago.stream.WARMUP_ROWS", 2)
    run = make_run(per_island=7, islands=2)
    run.start[0]["datasets"] = {"maximising": True}
    for row in run.rows:
        row["fitness"] = (1, 1, 2, 2, 3, 3, 3)[row["eval_index"]]
    config = Config(birch=True, attractors={"min_stall_evaluations": 2})

    stream = ClusterStream(config)
    update = stream.cluster(run.rows, run.start)
    assert update.status == "live" and update.search.pipeline.counts.evaluations < len(run.rows)
    result = _attractors(stream.finish())
    batch = _attractors(cluster_run(run.rows, run.start, config))

    # Stalls at 1, then 2, then 3 are improvements only when maximising.
    assert [(episode.incumbent_fitness, episode.gap_evaluations) for episode in result.episodes] == [(1, 2), (2, 2), (3, 2)] * 2
    assert result == batch


@pytest.mark.parametrize("streaming", [False, True])
def test_malformed_incumbent_changes_stall_history_in_both_modes(streaming: bool) -> None:
    run = make_run(per_island=7, islands=1)
    for row, fitness in zip(run.rows, (10, 10, 9, 9, 8, 8, 8), strict=True):
        row["fitness"] = fitness
    unreadable = run.rows[2]
    unreadable.update(genome_repr="AA==", genome_repr_mode="compact")
    config = Config(birch=True, attractors={"min_stall_evaluations": 2})
    result = _attractor_result(run, config, streaming)
    analysed = _attractors(result)

    assert result.issues.malformed_rows == analysed.coverage.unlocated_episodes == 1
    assert isinstance(result.analyses.attribution, Attribution)
    a, missing, c = analysed.episodes
    assert (a.end_eval, a.escape_id) == (3, unreadable["individual_id"])
    assert (missing.start_eval, missing.end_eval, missing.incumbent_fitness, missing.node_id) == (3, 5, 9, None)
    # Both transitions pass through the unlocated episode, so the located ones on either side get no edge.
    assert a.node_id is not None and c.node_id is not None
    assert analysed.edges == []
    assert not analysed.coverage.complete


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(("function", "field"), [("attribute_improvement", "attribution"), ("analyse_attractors", "attractors")])
def test_analysis_failures_are_independent(streaming: bool, function: str, field: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*args, **kwargs):
        raise RuntimeError("test failure")

    monkeypatch.setattr(f"archipelago.analyses.{function}", broken)
    run = make_run(per_island=12, islands=2)
    config = Config(birch=True, attractors={"min_stall_evaluations": 2})
    result = _attractor_result(run, config, streaming)

    assert result.search.graph.nodes.id
    unavailable = getattr(result.analyses, field)
    assert isinstance(unavailable, Unavailable) and "unexpected error" in unavailable.detail
    if field == "attribution":
        assert isinstance(result.analyses.attractors, Attractors)
    else:
        assert isinstance(result.analyses.attribution, Attribution)


@pytest.mark.parametrize("streaming", [False, True])
def test_attractors_distinguish_a_valid_empty_result_from_an_invalid_run(streaming: bool) -> None:
    run = make_run(per_island=5, islands=1)
    config = Config(birch=True)
    empty = _attractors(_attractor_result(run, config, streaming))
    assert empty.status == "ready" and empty.episodes == [] and empty.coverage.complete

    run.rows.pop(1)
    invalid = _attractor_result(run, config, streaming).analyses.attractors
    assert isinstance(invalid, Unavailable) and "Evaluation 1 is missing" in invalid.detail


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    ("constant", "boundary", "message"),
    [
        ("episodes.MAX_EPISODES", 2, "Too many stall episodes qualified"),
        ("locations.MAX_COORDINATE_CHECKS", 5, "Matching stall locations took too much work"),
    ],
)
def test_attractor_resource_limits_return_unavailable_without_losing_other_results(
    streaming: bool, constant: str, boundary: int, message: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(f"archipelago.analyses.attractors.{constant}", boundary)

    def run_with_improvements(size: int) -> SyntheticRun:
        run = make_run(per_island=size, islands=1)
        for row in run.rows:
            index = row["eval_index"]
            row.update(fitness=-index, genome_repr=[0.0, float(index), 0.0, 0.0], genome_hash=f"hash-{index}")
        return run

    config = Config(birch=True, attractors={"min_stall_evaluations": 1})
    accepted = _attractors(_attractor_result(run_with_improvements(3), config, streaming))
    assert len(accepted.episodes) == 2
    oversized = _attractor_result(run_with_improvements(4), config, streaming)
    unavailable = oversized.analyses.attractors
    assert isinstance(unavailable, Unavailable) and message in unavailable.detail
    assert isinstance(oversized.analyses.attribution, Attribution) and oversized.search.graph.nodes.id


def test_batch_and_stream_give_the_same_generation_history(run: SyntheticRun, streamed: dict[str, tuple[list[Update], Result]]) -> None:
    batch = cluster_run(run.rows, run.events, STREAM_CONFIG).history
    assert list(zip(batch.island, batch.generation, batch.best)) == [(0, 9, 0.0), (1, 9, 1.0), (2, 9, 2.0)]
    for _, result in streamed.values():
        assert result.history == batch


def test_batch_and_stream_give_the_same_island_ends(run: SyntheticRun, streamed: dict[str, tuple[list[Update], Result]]) -> None:
    batch = [island.end for island in cluster_run(run.rows, run.events, STREAM_CONFIG).islands]
    assert [(end.reason, end.generations, end.evaluations, end.since_improvement) for end in batch if end is not None] == [
        ("stagnation", 10, 100, 0),
        ("stagnation", 10, 100, 1),
        ("stagnation", 10, 100, 2),
    ]
    for _, result in streamed.values():
        assert [island.end for island in result.islands] == batch


def test_applying_all_updates_reproduces_the_last_live_graph(run: SyntheticRun) -> None:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("archipelago.stream.WARMUP_ROWS", 50)
        stream = ClusterStream(STREAM_CONFIG)
        view = new_view()
        for rows, events in chunks(run, [2, 0, 1], size=13, redeliver=4):
            update = stream.cluster(rows, events)
            if update.status == "live":
                apply_delta(view, update.search.graph)
    # The final Result is re-clustered from scratch, so the updates are checked against the stream's own live state.
    budget = run_meta(stream._log).budget_per_island
    assert budget is not None
    live = to_graph(columns(stream._state, dict.fromkeys(stream._span, budget)))
    assert_view_matches(view, live)


ALL_STAGES = [
    {"lsh": True},
    {"birch": True},
    {"denstream": True},
    {"lsh": True, "birch": True},
    {"lsh": True, "denstream": True},
    {"birch": True, "denstream": True},
    {"lsh": True, "birch": True, "denstream": True},
]
SETTINGS = [
    *ALL_STAGES,
    {"birch": True, "denstream": True, "detail": 0.5},
    {"birch": True, "denstream": True, "detail": 2.0},
    {"lsh": True, "birch": True, "denstream": True, "birch_threshold": 0.05, "denstream_epsilon": 0.2, "denstream_half_life": 20.0},
]


@pytest.mark.parametrize("settings", SETTINGS, ids=lambda settings: "-".join(f"{k}={v}" if v is not True else k for k, v in settings.items()))
def test_stream_finish_gives_exactly_the_batch_result(run: SyntheticRun, settings: dict[str, Any]) -> None:
    config = Config(**settings)
    batch = scrubbed(cluster_run(run.rows, run.events, config))
    for order, size, redeliver in (([0, 1, 2], 20, 0), ([2, 0, 1], 13, 4)):
        _, result = stream_through(run, order, size, redeliver, config)
        assert scrubbed(result) == batch


def test_a_stream_that_never_warms_up_still_gives_the_batch_result() -> None:
    short = make_run(per_island=10, islands=2)
    updates, result = stream_through(short, [0, 1], size=4, redeliver=1)
    assert all(update.status == "warming_up" for update in updates)
    assert scrubbed(result) == scrubbed(cluster_run(short.rows, short.events, STREAM_CONFIG))


# Without num_islands the stream can't tell an island is missing, so it releases island 0's records before island 1 starts.
def test_a_late_island_without_num_islands_still_gives_the_batch_result() -> None:
    late = make_run(per_island=100, islands=2)
    run_start, island_0, island_1 = (dict(event) for event in late.start)
    run_start.pop("num_islands")
    rows = {island: [r for kind, r in late.records[island] if kind == "row"] for island in (0, 1)}
    arrivals = {island: [r for kind, r in late.records[island] if kind == "event"] for island in (0, 1)}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("archipelago.stream.WARMUP_ROWS", 20)
        stream = ClusterStream(STREAM_CONFIG)
        stream.cluster(rows[0], [run_start, island_0, *arrivals[0]])
        stream.cluster(rows[1], [island_1, *arrivals[1], *late.end])
        streamed = stream.finish()
    batch = cluster_run(rows[0] + rows[1], [run_start, island_0, island_1, *arrivals[0], *arrivals[1], *late.end], STREAM_CONFIG)
    assert scrubbed(streamed) == scrubbed(batch)


# Without num_islands, rows that arrive before any island_start must wait for its bounds (or tour length) to be encoded.
# Clock offsets of 0 keep the canonical order the same, so the final pass would otherwise reuse their features.
@pytest.mark.parametrize("tour", [False, True], ids=["real vector", "tour"])
def test_rows_that_arrive_before_the_first_island_start_wait_for_it(tour: bool) -> None:
    early = make_run(per_island=15, islands=2)
    run_start, *island_starts = early.start
    run_start.pop("num_islands")
    for event in [*island_starts, *early.events]:
        if event["type"] == "island_start":
            event["clock_offset_ns"] = 0
            if tour:
                event.update(genome_encoding="permutation", benchmark_params={"num_cities": 8})
        elif event["type"] == "migration_arrive":
            event["t_wall"] -= 1000.0 * event["island_id"]
    rng = np.random.default_rng(3)
    for row in early.rows:
        row["t_wall"] -= 1000.0 * row["island_id"]
        if tour:
            genome = rng.permutation(8).tolist()
            row.update(genome_encoding="permutation", genome_repr=genome, genome_hash=str(genome))
    arrivals = [event for event in early.events if event["type"] == "migration_arrive"]
    config = Config(birch=True, birch_threshold=0.12)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("archipelago.stream.WARMUP_ROWS", 10)
        stream = ClusterStream(config)
        stream.cluster(early.rows, [run_start])
        stream.cluster([], [*island_starts, *arrivals, *early.end])
        streamed = stream.finish()
    assert scrubbed(streamed) == scrubbed(cluster_run(early.rows, [run_start, *island_starts, *arrivals, *early.end], config))


def test_cluster_run_does_not_depend_on_the_order_the_logs_arrive_in(run: SyntheticRun) -> None:
    rows = run.rows[::-1]
    events = [*run.start, *run.end, *(e for e in run.events[::-1] if e["type"] == "migration_arrive")]
    assert scrubbed(cluster_run(rows, events, STREAM_CONFIG)) == scrubbed(cluster_run(run.rows, run.events, STREAM_CONFIG))


def test_batch_and_stream_pick_the_same_bests_and_convergence(run: SyntheticRun, streamed: dict[str, tuple[list[Update], Result]]) -> None:
    batch = cluster_run(run.rows, run.events, STREAM_CONFIG)
    assert batch.run.best_island is not None

    # Node ids depend on how each mode clustered, so only the evaluations are compared.
    for _, result in streamed.values():
        assert [island.best for island in result.islands] == [island.best for island in batch.islands]
        assert result.run.best_island == batch.run.best_island
        assert result.analyses.convergence == batch.analyses.convergence


def test_live_updates_carry_the_direction_and_route_totals(streamed: dict[str, tuple[list[Update], Result]]) -> None:
    for updates, result in streamed.values():
        assert all(u.maximising is None for u in updates if u.status == "warming_up")
        assert all(u.maximising is False for u in updates if u.status == "live")
        # Totals only grow, and the last update has every migrant the result counts.
        totals = [sum(r.migrants for r in u.migration.routes) for u in updates]
        assert totals == sorted(totals)
        assert updates[-1].migration.routes == result.migration.routes


def test_live_updates_carry_the_run_islands_and_each_generation_summary_once(streamed: dict[str, tuple[list[Update], Result]]) -> None:
    for updates, result in streamed.values():
        summaries = sorted((i, g, b) for u in updates for i, g, b in zip(u.history.island, u.history.generation, u.history.best, strict=True))
        assert summaries == list(zip(result.history.island, result.history.generation, result.history.best, strict=True))
        last = updates[-1]
        assert last.run is not None
        assert last.run.islands == result.run.islands
        assert last.run.stagnation_generations == result.run.stagnation_generations
        assert [island.end for island in last.islands] == [island.end for island in result.islands]
        assert all(island.best is not None for island in last.islands)


def test_the_runner_events_reach_updates_while_clustering_warms_up(run: SyntheticRun) -> None:
    summary = {"type": "generation_end", "island_id": 0, "generation": 0, "maximising": False, "best_fitness": 3.0}
    # Only island 0 has started, but the run says it has three.
    start = [event for event in run.start if event["type"] != "island_start" or event["island_id"] == 0]
    update = ClusterStream(STREAM_CONFIG).cluster([row for row in run.rows if row["island_id"] == 0][:5], [*start, summary])
    assert update.status == "warming_up"
    assert update.run is not None
    assert update.run.islands == [0, 1, 2]
    assert (update.history.island, update.history.generation, update.history.best) == ([0], [0], [3.0])
    assert all(island.best is None and island.end is None for island in update.islands)


@pytest.mark.parametrize("streaming", [False, True])
def test_non_finite_genome_is_a_malformed_row_not_a_failed_run(streaming: bool) -> None:
    run = make_run(per_island=100)
    bad = run.rows[50]
    bad["genome_repr"] = [float("nan"), 1.0, 1.0, float("inf")]
    config = Config(lsh=True, birch=True, denstream=True)
    if streaming:
        stream = ClusterStream(config)
        stream.cluster(run.rows, run.events)
        result = stream.finish()
    else:
        result = cluster_run(run.rows, run.events, config)
    assert result.issues.malformed_rows == 1
    assert bad["individual_id"] in result.issues.warnings[0]
    no_non_finite(result.model_dump_json())


@pytest.mark.parametrize("streaming", [False, True])
def test_on_analysing_is_called_once_right_before_the_analyses(run: SyntheticRun, streaming: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    run_analyses = archipelago.result.run_analyses

    def recorded(*args: Any) -> Any:
        calls.append("analyses")
        return run_analyses(*args)

    monkeypatch.setattr(archipelago.result, "run_analyses", recorded)
    if streaming:
        stream = ClusterStream(STREAM_CONFIG)
        stream.cluster(run.rows, run.events)
        assert calls == []
        stream.finish(on_analysing=lambda: calls.append("hook"))
    else:
        cluster_run(run.rows, run.events, STREAM_CONFIG, on_analysing=lambda: calls.append("hook"))

    assert calls == ["hook", "analyses"]
