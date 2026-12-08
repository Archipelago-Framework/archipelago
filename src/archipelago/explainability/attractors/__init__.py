"""Attractor analysis of completed per-island evaluation histories."""

from __future__ import annotations

import time
from collections.abc import Sequence

from ...config import Config
from ...models import AttractorAnalysis, ExplainabilityAnalysisUnavailable
from ...records import Evaluation, RunMeta
from .episodes import detect_episodes
from .layout import build_layout
from .locations import CONTINUOUS, assign_locations, with_location
from .network import build_network


def analyse_attractors(evaluations: Sequence[Evaluation], meta: RunMeta, config: Config) -> AttractorAnalysis | ExplainabilityAnalysisUnavailable:
    started = time.perf_counter()
    settings = config.attractors
    if not meta.objective_direction_recorded:
        return ExplainabilityAnalysisUnavailable(detail="Attractor analysis unavailable: objective direction was not recorded")

    stalls, coverage = detect_episodes(evaluations, meta, settings)
    warnings = [f"Island {issue.island_id}: {issue.reason}" for issue in (*coverage.excluded_islands, *coverage.tail_warnings)]
    if not coverage.included_islands:
        detail = "Attractor analysis unavailable: no island has an analysable evaluation history"
        if warnings:
            detail += ". " + ". ".join(warnings)
        return ExplainabilityAnalysisUnavailable(detail=detail)

    encoding = meta.genome_encoding or (evaluations[0].genome_encoding if evaluations else None)
    if encoding is None:
        return ExplainabilityAnalysisUnavailable(detail="Attractor analysis unavailable: genome encoding was not recorded")
    representatives, nodes = assign_locations(stalls, meta.benchmark_params, settings.coordinate_epsilon)
    episodes = [with_location(stall.episode, nodes) for stall in stalls]
    unlocated = sum(ep.node_id is None for ep in episodes)
    if unlocated:
        coverage = coverage.model_copy(update={"unlocated_episodes": unlocated, "complete": False})
        warnings.append(f"Qualifying episodes without a usable location: {unlocated}")
    layout, coordinates = build_layout(representatives, encoding, meta.benchmark_params, config.seed)
    network = build_network(episodes, representatives, coordinates, coverage.included_islands)
    return AttractorAnalysis(
        settings=settings,
        maximising=meta.maximising,
        matching_rule="representative-linf" if encoding in CONTINUOUS else "exact-decoded",
        layout=layout,
        coverage=coverage,
        summary=network.summary,
        island_summaries=network.island_summaries,
        nodes=network.nodes,
        node_usage=network.node_usage,
        episodes=episodes,
        transitions=network.transitions,
        edges=network.edges,
        warnings=warnings,
        elapsed_seconds=time.perf_counter() - started,
    )
