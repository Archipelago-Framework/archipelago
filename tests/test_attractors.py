from dataclasses import replace
from itertools import chain

import pytest

from archipelago import AttractorConfig, IslandEnd
from archipelago.explainability.attractors.episodes import detect_episodes
from archipelago.records import Evaluation, RunMeta


def history(*fitnesses: float, island: int = 0) -> list[Evaluation]:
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


def metadata(*sizes: int, maximising: bool = False) -> RunMeta:
    return RunMeta(
        "attractors",
        "test",
        "sphere",
        None,
        maximising,
        "real_vector",
        started_islands=tuple(range(len(sizes))),
        island_ends={
            island: IslandEnd(island_id=island, termination_reason="max_evaluations", generations_completed=0, evaluations_total=size)
            for island, size in enumerate(sizes)
        },
        objective_direction_recorded=True,
    )


def worked_history() -> list[Evaluation]:
    return history(*([11.0 - i / 100 for i in range(99)] + [10.0] * 250 + [8.0] * 30 + [7.0] * 220 + [6.0] * 251))


@pytest.mark.parametrize("maximising", [False, True])
def test_worked_stalls_use_inclusive_threshold_and_keep_escape(maximising: bool) -> None:
    rows = worked_history()
    if maximising:
        rows = [row._replace(fitness=-row.fitness) for row in rows]
    stalls, coverage = detect_episodes(rows, metadata(850, maximising=maximising), AttractorConfig())
    episodes = [stall.episode for stall in stalls]
    assert [(ep.start_eval, ep.end_eval, ep.gap_evaluations, ep.status) for ep in episodes] == [
        (100, 350, 250, "completed"),
        (380, 600, 220, "completed"),
        (600, 850, 250, "censored"),
    ]
    assert [ep.incumbent_id for ep in episodes] == ["i0-100", "i0-380", "i0-600"]
    assert [ep.escape_id for ep in episodes] == ["i0-350", "i0-600", None]
    assert [ep.improvement_ordinal for ep in episodes] == [99, 101, 102]
    assert coverage.complete


def test_exact_threshold_counts_ties_and_repeated_genomes_as_evaluations() -> None:
    rows = [row._replace(genome_hash="same") for row in history(*([5] * 99 + [4] * 100 + [3]))]
    stalls, coverage = detect_episodes(rows + [rows[0], rows[-1]], metadata(len(rows)), AttractorConfig())
    [stall] = stalls
    assert (stall.episode.start_eval, stall.episode.gap_evaluations, stall.episode.escape_id) == (100, 100, "i0-200")
    assert coverage.observed_evaluations == coverage.unique_evaluations == len(rows)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda rows: [*rows[:1], *rows[2:]], "Expected evaluation index 1"),
        (lambda rows: [rows[0]._replace(seq=0, eval_index=1), *rows[1:]], "Expected evaluation index 0"),
        (lambda rows: [*rows, rows[1]._replace(seq=50)], "Expected evaluation index 2"),
        (lambda rows: [rows[0]._replace(seq=8), *rows[1:]], "Evaluation sequence is out of order"),
        (lambda rows: [rows[0]._replace(fitness=float("nan")), *rows[1:]], "Non-finite fitness"),
        (lambda rows: [*rows, rows[0]._replace(fitness=10)], "Conflicting deliveries"),
    ],
)
def test_invalid_island_is_excluded_while_other_islands_are_analysed(change, reason) -> None:
    rows = history(5, 5, 3)
    other = history(7, 7, 6, island=1)
    stalls, coverage = detect_episodes(list(chain(other, reversed(change(rows)))), metadata(3, 3), AttractorConfig(min_stall_evaluations=2))
    assert coverage.included_islands == [1]
    [issue] = coverage.excluded_islands
    assert issue.island_id == 0 and issue.reason.startswith(reason)
    assert not coverage.complete
    assert [stall.episode.island_id for stall in stalls] == [1]


@pytest.mark.parametrize(("total", "reason", "target"), [(3, "target_fitness_reached", True), (6, "target_fitness_reached", True), (2, None, None)])
def test_terminal_gap_is_censored_at_last_observation(total, reason, target) -> None:
    meta = metadata(total)
    meta.island_ends[0].termination_reason = "target_fitness_reached"
    [stall], coverage = detect_episodes(history(3, 3, 3), meta, AttractorConfig(min_stall_evaluations=2))
    episode = stall.episode
    assert (episode.end_eval, episode.gap_evaluations, episode.status, episode.escape_id) == (3, 2, "censored", None)
    assert (episode.termination_reason, episode.target_reached) == (reason, target)
    assert bool(coverage.tail_warnings) == (total != 3)


def test_missing_island_end_and_missing_island_records_have_distinct_coverage() -> None:
    meta = replace(metadata(3, 3), island_ends={})
    [stall], coverage = detect_episodes(history(3, 3, 3), meta, AttractorConfig(min_stall_evaluations=2))
    assert stall.episode.status == "censored" and stall.episode.termination_reason is None
    assert [issue.island_id for issue in coverage.tail_warnings] == [0]
    assert [issue.island_id for issue in coverage.excluded_islands] == [1]
