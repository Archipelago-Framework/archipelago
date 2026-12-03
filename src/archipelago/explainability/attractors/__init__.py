"""Attractor analysis of completed per-island evaluation histories."""

from __future__ import annotations

import time
from collections.abc import Sequence

from ...config import Config
from ...models import AttractorAnalysis, ExplainabilityAnalysisUnavailable
from ...records import Evaluation, RunMeta
from .episodes import EvaluationDeliveries, detect_episodes
from .layout import build_layout
from .locations import CONTINUOUS, assign_locations
from .network import build_network


def analyse_attractors(
    evaluations: Sequence[Evaluation], meta: RunMeta, config: Config, deliveries: EvaluationDeliveries | None = None
) -> AttractorAnalysis | ExplainabilityAnalysisUnavailable:
    started = time.perf_counter()
    settings = config.attractors
    if not settings.enabled:
        return ExplainabilityAnalysisUnavailable(detail="Attractor analysis is disabled")
    if not meta.objective_direction_recorded:
        return ExplainabilityAnalysisUnavailable(detail="Attractor analysis unavailable: objective direction was not recorded")
    if deliveries is not None and deliveries.error is not None:
        return ExplainabilityAnalysisUnavailable(detail=f"Attractor analysis unavailable: {deliveries.error}")

    stalls, coverage = detect_episodes(evaluations, meta, settings, deliveries)
    warnings = [f"Island {issue.island_id}: {issue.reason}" for issue in (*coverage.excluded_islands, *coverage.tail_warnings)]
    if not coverage.included_islands:
        detail = "Attractor analysis unavailable: no island has an analysable evaluation history"
        if warnings:
            detail += ". " + ". ".join(warnings)
        return ExplainabilityAnalysisUnavailable(detail=detail)

    encoding = meta.genome_encoding or (evaluations[0].genome_encoding if evaluations else None)
    if encoding is None:
        return ExplainabilityAnalysisUnavailable(detail="Attractor analysis unavailable: genome encoding was not recorded")
    representatives = assign_locations(stalls, meta.benchmark_params, settings.coordinate_epsilon)
    episodes = [stall.episode for stall in stalls]
    coverage.unlocated_episodes = sum(ep.node_id is None for ep in episodes)
    if coverage.unlocated_episodes:
        coverage.complete = False
        warnings.append(f"Qualifying episodes without a usable location: {coverage.unlocated_episodes}")
    layout, coordinates = build_layout(representatives, encoding, meta.benchmark_params, config.seed)
    network = build_network(episodes, representatives, coordinates, coverage.included_islands)
    ingest_seconds = deliveries.elapsed_seconds if deliveries is not None else 0.0
    return AttractorAnalysis(
        settings=settings,
        maximising=meta.maximising,
        matching_rule="representative-linf-v1" if encoding in CONTINUOUS else "exact-decoded-v1",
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
        elapsed_seconds=time.perf_counter() - started + ingest_seconds,
    )
