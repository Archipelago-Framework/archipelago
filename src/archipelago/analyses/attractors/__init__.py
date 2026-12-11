from __future__ import annotations

from collections.abc import Sequence

from ...config import Config
from ...models import Attractors, Unavailable
from ...records import Evaluation, RunMeta
from .episodes import detect_episodes
from .layout import build_layout
from .locations import assign_locations, with_location
from .network import build_network


def analyse_attractors(evaluations: Sequence[Evaluation], meta: RunMeta, config: Config) -> Attractors | Unavailable:
    settings = config.attractors
    if not meta.objective_direction_recorded:
        return Unavailable(detail="Attractor analysis unavailable: objective direction was not recorded")

    stalls, coverage = detect_episodes(evaluations, meta, settings)
    if not coverage.included_islands:
        reasons = "".join(f". Island {issue.island}: {issue.reason}" for issue in coverage.excluded_islands)
        return Unavailable(detail=f"Attractor analysis unavailable: no island has an analysable evaluation history{reasons}")

    encoding = meta.genome_encoding or (evaluations[0].genome_encoding if evaluations else None)
    if encoding is None:
        return Unavailable(detail="Attractor analysis unavailable: genome encoding was not recorded")
    representatives, nodes = assign_locations(stalls, meta.benchmark_params, settings.coordinate_epsilon)
    episodes = [with_location(stall.episode, nodes) for stall in stalls]
    unlocated = sum(ep.node_id is None for ep in episodes)
    if unlocated:
        coverage = coverage.model_copy(update={"unlocated_episodes": unlocated, "complete": False})
    layout, coordinates = build_layout(representatives, encoding, meta.benchmark_params, config.seed)
    attractor_nodes, edges = build_network(episodes, representatives, coordinates)
    return Attractors(
        settings=settings,
        layout=layout,
        coverage=coverage,
        nodes=attractor_nodes,
        episodes=episodes,
        edges=edges,
    )
