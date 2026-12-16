from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from itertools import pairwise
from statistics import median

from ...models import AttractorEdge, AttractorEpisode, AttractorNode
from .locations import Representative


# Episodes are in detector order, so each island's episodes are consecutive and in time order.
def _edges(episodes: list[AttractorEpisode]) -> list[AttractorEdge]:
    by_island: dict[int, list[AttractorEpisode]] = defaultdict(list)
    for ep in episodes:
        by_island[ep.island].append(ep)
    gaps: dict[tuple[str, str, int], list[int]] = defaultdict(list)
    for island, island_episodes in by_island.items():
        for source, target in pairwise(island_episodes):
            if source.node_id is not None and target.node_id is not None:
                gaps[source.node_id, target.node_id, island].append(target.start_eval - source.start_eval)
    return [
        AttractorEdge(
            id=f"attractor-edge-{i}",
            island=island,
            source=source,
            target=target,
            transition_count=len(values),
            establishment_gap_min=min(values),
            establishment_gap_median=median(values),
            establishment_gap_max=max(values),
        )
        for i, ((source, target, island), values) in enumerate(gaps.items())
    ]


def build_network(
    episodes: list[AttractorEpisode], representatives: list[Representative], coordinates: Sequence[tuple[float, float]]
) -> tuple[list[AttractorNode], list[AttractorEdge]]:
    fitnesses: dict[str, list[float]] = defaultdict(list)
    for ep in episodes:
        if ep.node_id is not None:
            fitnesses[ep.node_id].append(ep.incumbent_fitness)
    nodes = [
        AttractorNode(
            id=rep.id,
            representative_episode_id=rep.episode.id,
            representative_location=rep.location,
            x=x,
            y=y,
            representative_fitness=rep.episode.incumbent_fitness,
            min_fitness=min(fitnesses[rep.id]),
            max_fitness=max(fitnesses[rep.id]),
        )
        for rep, (x, y) in zip(representatives, coordinates, strict=True)
    ]
    return nodes, _edges(episodes)
