from dataclasses import replace
from itertools import chain

import pytest

from archipelago import AttractorConfig, IslandEnd
from archipelago.explainability.attractors.episodes import detect_episodes
from archipelago.explainability.attractors.locations import assign_locations
from archipelago.explainability.attractors.network import Network, build_network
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


def _network(rows: list[Evaluation], meta: RunMeta, threshold: int) -> Network:
    stalls, coverage = detect_episodes(rows, meta, AttractorConfig(min_stall_evaluations=threshold))
    representatives = assign_locations(stalls, {"dimension": 2}, 1e-5)
    episodes = [stall.episode for stall in stalls]
    # Coordinates are supplied separately. This fixture uses the original 2D positions.
    coordinates = [(float(rep.location[0]), float(rep.location[1])) for rep in representatives]
    return build_network(episodes, representatives, coordinates, coverage.included_islands)


def test_worked_transition_gaps_and_escape_gaps_are_distinct() -> None:
    network = _network(worked_history(), metadata(850), threshold=100)
    a, c, d = network.nodes
    first, second = network.transitions
    assert first.source_episode_id == a.representative_episode_id
    assert first.target_episode_id == second.source_episode_id == c.representative_episode_id
    assert second.target_episode_id == d.representative_episode_id
    assert (first.source_node_id, first.target_node_id, first.establishment_gap_evaluations, first.skipped_improvements) == (a.id, c.id, 280, 1)
    assert (second.establishment_gap_evaluations, second.skipped_improvements) == (220, 0)
    assert network.node_usage[0].completed_gap_median == 250
    assert [edge.transition_ids for edge in network.edges] == [[first.id], [second.id]]
    assert network.summary.completed_gap_median == 235
    assert network.summary.censored_count == 1


def test_edges_keep_exact_transitions_to_and_from_an_unlocated_episode() -> None:
    rows = history(10, 10, 9, 9, 8, 8, 8)
    rows[2] = rows[2]._replace(genome_repr="AA==", genome_repr_mode="compact")
    network = _network(rows, metadata(len(rows)), threshold=2)
    first_node, last_node = network.nodes
    first, second = network.transitions
    assert (first.source_node_id, first.target_node_id) == (first_node.id, None)
    assert (second.source_node_id, second.target_node_id) == (None, last_node.id)
    assert first.target_episode_id == second.source_episode_id == "attractor-episode-0-1"
    assert network.edges == []
    assert (network.summary.episode_count, network.summary.location_count, network.summary.transition_count) == (3, 2, 2)


def test_shared_locations_keep_island_specific_edges_and_usage() -> None:
    first = [
        row._replace(genome_repr=[0, 0] if row.eval_index < 9 else [1, 1])
        for row in history(9, 9, 8, 8, 8, 7, 7, 7, 7, 6, 6, 6, 6)
    ]
    second = [row._replace(genome_repr=[0, 0] if row.eval_index < 2 else [1, 1]) for row in history(20, 20, 10, 10, 10, island=1)]
    third = history(3, 2, island=2)
    network = _network(first + second + third, metadata(len(first), len(second), len(third)), threshold=2)

    a, b = network.nodes
    assert (a.episode_count, a.completed_count, a.censored_count, a.island_count) == (4, 4, 0, 2)
    assert (a.representative_fitness, a.min_fitness, a.max_fitness, a.x, a.y) == (9, 7, 20, 0, 0)
    assert (b.episode_count, b.completed_count, b.censored_count, b.island_count) == (2, 0, 2, 2)
    assert [(edge.island_id, edge.source_node_id, edge.target_node_id, edge.transition_count) for edge in network.edges] == [
        (0, a.id, a.id, 2),
        (0, a.id, b.id, 1),
        (1, a.id, b.id, 1),
    ]
    loop = network.edges[0]
    assert (loop.establishment_gap_min, loop.establishment_gap_median, loop.establishment_gap_max) == (2, 2.5, 3)
    assert loop.transition_ids == [transition.id for transition in network.transitions[:2]]
    assert [(u.node_id, u.island_id, u.episode_count, u.completed_gap_median, u.max_observed_gap) for u in network.node_usage] == [
        (a.id, 0, 3, 3, 4),
        (a.id, 1, 1, 2, 2),
        (b.id, 0, 1, None, 3),
        (b.id, 1, 1, None, 2),
    ]

    summary = network.summary
    assert (summary.island_count, summary.episode_count, summary.completed_count, summary.censored_count) == (3, 6, 4, 2)
    assert (summary.location_count, summary.transition_count, summary.completed_gap_median, summary.max_observed_gap) == (2, 4, 2.5, 4)
    assert [(s.island_id, s.episode_count, s.location_count, s.completed_gap_median) for s in network.island_summaries] == [
        (0, 4, 2, 3),
        (1, 2, 2, 2),
        (2, 0, 0, None),
    ]
