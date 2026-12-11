from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from statistics import median

from ...models import AttractorEdge, AttractorEpisode, AttractorNode, AttractorNodeUsage, AttractorSummary, AttractorTransition
from .locations import Representative


@dataclass
class Network:
    nodes: list[AttractorNode]
    node_usage: list[AttractorNodeUsage]
    transitions: list[AttractorTransition]
    edges: list[AttractorEdge]
    summary: AttractorSummary
    island_summaries: list[AttractorSummary]


def _transitions(island: int, episodes: list[AttractorEpisode], offset: int) -> list[AttractorTransition]:
    return [
        AttractorTransition(
            id=f"attractor-transition-{i}",
            island_id=island,
            source_episode_id=source.id,
            target_episode_id=target.id,
            source_node_id=source.node_id,
            target_node_id=target.node_id,
            establishment_gap_evaluations=target.start_eval - source.start_eval,
            skipped_improvements=target.improvement_ordinal - source.improvement_ordinal - 1,
        )
        for i, (source, target) in enumerate(pairwise(episodes), start=offset)
    ]


def _edges(transitions: list[AttractorTransition]) -> list[AttractorEdge]:
    groups: dict[tuple[str, str, int], list[AttractorTransition]] = defaultdict(list)
    for transition in transitions:
        if transition.source_node_id is not None and transition.target_node_id is not None:
            groups[transition.source_node_id, transition.target_node_id, transition.island_id].append(transition)

    edges = []
    for i, ((source, target, island), occurrences) in enumerate(groups.items()):
        gaps = [t.establishment_gap_evaluations for t in occurrences]
        edges.append(
            AttractorEdge(
                id=f"attractor-edge-{i}",
                island_id=island,
                source_node_id=source,
                target_node_id=target,
                transition_ids=[t.id for t in occurrences],
                transition_count=len(gaps),
                establishment_gap_min=min(gaps),
                establishment_gap_median=median(gaps),
                establishment_gap_max=max(gaps),
            )
        )
    return edges


def _completed_gaps(episodes: list[AttractorEpisode]) -> list[int]:
    return [ep.gap_evaluations for ep in episodes if ep.status == "completed"]


def _summary(episodes: list[AttractorEpisode], transitions: int, island_count: int, island_id: int | None = None) -> AttractorSummary:
    completed = _completed_gaps(episodes)
    return AttractorSummary(
        island_id=island_id,
        island_count=island_count,
        episode_count=len(episodes),
        completed_count=len(completed),
        censored_count=len(episodes) - len(completed),
        location_count=len({ep.node_id for ep in episodes if ep.node_id is not None}),
        transition_count=transitions,
        completed_gap_median=median(completed) if completed else None,
        max_observed_gap=max((ep.gap_evaluations for ep in episodes), default=None),
    )


def _node_usage(node_id: str, island_id: int, episodes: list[AttractorEpisode]) -> AttractorNodeUsage:
    completed = _completed_gaps(episodes)
    return AttractorNodeUsage(
        node_id=node_id,
        island_id=island_id,
        episode_count=len(episodes),
        completed_count=len(completed),
        censored_count=len(episodes) - len(completed),
        completed_gap_median=median(completed) if completed else None,
        max_observed_gap=max(ep.gap_evaluations for ep in episodes),
    )


def build_network(
    episodes: list[AttractorEpisode],
    representatives: list[Representative],
    coordinates: Sequence[tuple[float, float]],
    islands: list[int],
) -> Network:
    """Build the network from detector-ordered episodes and coordinates in representative order."""
    by_island: dict[int, list[AttractorEpisode]] = defaultdict(list)
    by_node: dict[str, dict[int, list[AttractorEpisode]]] = defaultdict(lambda: defaultdict(list))
    for ep in episodes:
        by_island[ep.island_id].append(ep)
        if ep.node_id is not None:
            by_node[ep.node_id][ep.island_id].append(ep)

    transitions: list[AttractorTransition] = []
    island_summaries = []
    for island in islands:
        island_episodes = by_island[island]
        occurrences = _transitions(island, island_episodes, len(transitions))
        transitions.extend(occurrences)
        island_summaries.append(_summary(island_episodes, len(occurrences), 1, island))

    nodes = []
    node_usage = []
    for rep, (x, y) in zip(representatives, coordinates, strict=True):
        uses = by_node[rep.id]
        usage = [_node_usage(rep.id, island, uses[island]) for island in sorted(uses)]
        node_usage.extend(usage)
        fitnesses = [ep.incumbent_fitness for observations in uses.values() for ep in observations]
        nodes.append(
            AttractorNode(
                id=rep.id,
                representative_episode_id=rep.episode.id,
                representative_location=rep.location,
                encoding=rep.encoding,
                x=x,
                y=y,
                representative_fitness=rep.episode.incumbent_fitness,
                min_fitness=min(fitnesses),
                max_fitness=max(fitnesses),
                episode_count=len(fitnesses),
                completed_count=sum(item.completed_count for item in usage),
                censored_count=sum(item.censored_count for item in usage),
                island_count=len(usage),
            )
        )

    summary = _summary(episodes, len(transitions), len(islands))
    return Network(nodes, node_usage, transitions, _edges(transitions), summary, island_summaries)
