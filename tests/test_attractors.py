from dataclasses import replace
from itertools import chain

import pytest
from conftest import attractor_history, attractor_metadata

from archipelago import AttractorConfig
from archipelago.analyses.attractors.episodes import detect_episodes
from archipelago.analyses.attractors.locations import assign_locations, with_location
from archipelago.analyses.attractors.network import build_network
from archipelago.models import AttractorEdge, AttractorEpisode, AttractorNode
from archipelago.records import Evaluation, RunMeta


def worked_history() -> list[Evaluation]:
    return attractor_history(*([11.0 - i / 100 for i in range(99)] + [10.0] * 250 + [8.0] * 30 + [7.0] * 220 + [6.0] * 251))


@pytest.mark.parametrize("maximising", [False, True])
def test_worked_stalls_use_inclusive_threshold_and_keep_escape(maximising: bool) -> None:
    rows = worked_history()
    if maximising:
        rows = [row._replace(fitness=-row.fitness) for row in rows]
    stalls, coverage = detect_episodes(rows, attractor_metadata(850, maximising=maximising), AttractorConfig())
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
    rows = [row._replace(genome_hash="same") for row in attractor_history(*([5] * 99 + [4] * 100 + [3]))]
    stalls, coverage = detect_episodes(rows + [rows[0], rows[-1]], attractor_metadata(len(rows)), AttractorConfig())
    [stall] = stalls
    assert (stall.episode.start_eval, stall.episode.gap_evaluations, stall.episode.escape_id) == (100, 100, "i0-200")
    assert coverage.complete


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda rows: [*rows[:1], *rows[2:]], "Evaluation 1 is missing"),
        (lambda rows: [rows[0]._replace(seq=0, eval_index=1), *rows[1:]], "Evaluation 0 is missing"),
        (lambda rows: [*rows, rows[1]._replace(seq=50)], "Evaluation 2 is missing"),
        (lambda rows: [rows[0]._replace(seq=8), *rows[1:]], "The evaluations are out of order"),
        (lambda rows: [rows[0]._replace(fitness=float("nan")), *rows[1:]], "Evaluation 0 has a fitness that isn't a finite number"),
    ],
)
def test_invalid_island_is_excluded_while_other_islands_are_analysed(change, reason) -> None:
    rows = attractor_history(5, 5, 3)
    other = attractor_history(7, 7, 6, island=1)
    stalls, coverage = detect_episodes(list(chain(other, reversed(change(rows)))), attractor_metadata(3, 3), AttractorConfig(min_stall_evaluations=2))
    assert coverage.included_islands == [1]
    [issue] = coverage.excluded_islands
    assert issue.island == 0 and issue.reason.startswith(reason)
    assert not coverage.complete
    assert [stall.episode.island for stall in stalls] == [1]


@pytest.mark.parametrize(("total", "reason"), [(3, "target_fitness_reached"), (6, "target_fitness_reached"), (2, None)])
def test_terminal_gap_is_censored_at_last_observation(total, reason) -> None:
    meta = attractor_metadata(total)
    meta.island_ends[0].termination_reason = "target_fitness_reached"
    [stall], coverage = detect_episodes(attractor_history(3, 3, 3), meta, AttractorConfig(min_stall_evaluations=2))
    episode = stall.episode
    assert (episode.end_eval, episode.gap_evaluations, episode.status, episode.escape_id) == (3, 2, "censored", None)
    assert episode.termination_reason == reason
    assert bool(coverage.tail_warnings) == (total != 3)


def test_missing_island_end_and_missing_island_records_have_distinct_coverage() -> None:
    meta = replace(attractor_metadata(3, 3), island_ends={})
    [stall], coverage = detect_episodes(attractor_history(3, 3, 3), meta, AttractorConfig(min_stall_evaluations=2))
    assert stall.episode.status == "censored" and stall.episode.termination_reason is None
    assert [issue.island for issue in coverage.tail_warnings] == [0]
    assert [issue.island for issue in coverage.excluded_islands] == [1]


def _network(rows: list[Evaluation], meta: RunMeta, threshold: int) -> tuple[list[AttractorEpisode], list[AttractorNode], list[AttractorEdge]]:
    stalls, _ = detect_episodes(rows, meta, AttractorConfig(min_stall_evaluations=threshold))
    representatives, nodes = assign_locations(stalls, {"dimension": 2}, 1e-5)
    episodes = [with_location(stall.episode, nodes) for stall in stalls]
    # Coordinates are supplied separately. This fixture uses the original 2D positions.
    coordinates = [(float(rep.location[0]), float(rep.location[1])) for rep in representatives]
    return episodes, *build_network(episodes, representatives, coordinates)


def test_worked_transition_gaps_and_escape_gaps_are_distinct() -> None:
    episodes, nodes, edges = _network(worked_history(), attractor_metadata(850), threshold=100)
    a, c, d = nodes
    assert [ep.id for ep in episodes] == [a.representative_episode_id, c.representative_episode_id, d.representative_episode_id]
    assert [(edge.source, edge.target, edge.establishment_gap_min, edge.transition_count) for edge in edges] == [
        (a.id, c.id, 280, 1),
        (c.id, d.id, 220, 1),
    ]
    assert [ep.gap_evaluations for ep in episodes] == [250, 220, 250]
    assert [ep.improvement_ordinal for ep in episodes] == [99, 101, 102]


def test_edges_skip_transitions_to_and_from_an_unlocated_episode() -> None:
    rows = attractor_history(10, 10, 9, 9, 8, 8, 8)
    rows[2] = rows[2]._replace(genome_repr="AA==", genome_repr_mode="compact")
    episodes, nodes, edges = _network(rows, attractor_metadata(len(rows)), threshold=2)
    first_node, last_node = nodes
    assert [ep.node_id for ep in episodes] == [first_node.id, None, last_node.id]
    assert episodes[1].id == "attractor-episode-0-1"
    assert edges == []


def test_shared_locations_keep_island_specific_edges() -> None:
    first = [row._replace(genome_repr=[0, 0] if row.eval_index < 9 else [1, 1]) for row in attractor_history(9, 9, 8, 8, 8, 7, 7, 7, 7, 6, 6, 6, 6)]
    second = [row._replace(genome_repr=[0, 0] if row.eval_index < 2 else [1, 1]) for row in attractor_history(20, 20, 10, 10, 10, island=1)]
    third = attractor_history(3, 2, island=2)
    episodes, nodes, edges = _network(first + second + third, attractor_metadata(len(first), len(second), len(third)), threshold=2)

    a, b = nodes
    assert (a.representative_fitness, a.min_fitness, a.max_fitness, a.x, a.y) == (9, 7, 20, 0, 0)
    assert [(ep.island, ep.node_id, ep.status) for ep in episodes] == [
        (0, a.id, "completed"),
        (0, a.id, "completed"),
        (0, a.id, "completed"),
        (0, b.id, "censored"),
        (1, a.id, "completed"),
        (1, b.id, "censored"),
    ]
    assert [(edge.island, edge.source, edge.target, edge.transition_count) for edge in edges] == [
        (0, a.id, a.id, 2),
        (0, a.id, b.id, 1),
        (1, a.id, b.id, 1),
    ]
    loop = edges[0]
    assert (loop.establishment_gap_min, loop.establishment_gap_median, loop.establishment_gap_max) == (2, 2.5, 3)
