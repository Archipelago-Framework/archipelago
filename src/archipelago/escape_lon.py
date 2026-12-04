"""Sample improving escapes starting at the basins observed in an island run."""

from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from hashlib import sha256
from math import isclose

import numpy as np

from .island_lon import Basin
from .landscape import assemble_reference
from .models import EscapeLon, IslandLon

MAX_SOURCES = 128
TRIALS_PER_SOURCE = 8


@dataclass(frozen=True)
class EscapeOperator:
    description: str
    sample: Callable[[str, str | None, int], tuple[Basin, list[Basin]] | None]


def escape_operator[Key](
    description: str,
    decode: Callable[[str, str | None], Key | None],
    perturb: Callable[[Key, np.random.Generator], Key],
    climb: Callable[[Key], Key],
    identify: Callable[[Key], str],
    score: Callable[[Key], float],
) -> EscapeOperator:
    def sample(identifier: str, expression: str | None, count: int) -> tuple[Basin, list[Basin]] | None:
        point = decode(identifier, expression)
        if point is None or identify(point) != identifier or climb(point) != point:
            return None
        # A common source basin receives the same probes in either arm, independent of run order.
        seed = int.from_bytes(sha256(f"escape-v1:{identifier}".encode()).digest()[:16], "big")
        rng = np.random.default_rng(seed)
        destinations = [climb(perturb(point, rng)) for _ in range(count)]
        return Basin(identifier, score(point)), [Basin(identify(destination), score(destination)) for destination in destinations]

    return EscapeOperator(description, sample)


def build_escape_lon(
    observed: IslandLon,
    operator: EscapeOperator,
    maximising: bool,
    target: float | None,
    expressions: Mapping[str, str] | None = None,
) -> EscapeLon | None:
    sources = sorted(observed.nodes, key=lambda node: (-node.fitness if maximising else node.fitness, node.id))
    if len(sources) > MAX_SOURCES:
        # Cover the fitness ranks with a fixed budget. Include both endpoints and break ties by ID.
        sources = [sources[i * (len(sources) - 1) // (MAX_SOURCES - 1)] for i in range(MAX_SOURCES)]

    scores: dict[str, float] = {}
    links: Counter[tuple[str, str]] = Counter()
    tested: list[str] = []
    returned = rejected = 0
    for node in sources:
        outcome = operator.sample(node.id, expressions.get(node.id) if expressions else None, TRIALS_PER_SOURCE)
        if outcome is None:
            continue
        origin, destinations = outcome
        if not isclose(node.fitness, origin.fitness, rel_tol=1e-12, abs_tol=1e-10):
            continue
        tested.append(origin.id)
        scores[origin.id] = origin.fitness
        for destination in destinations:
            if destination.id == origin.id:
                returned += 1
                continue
            better = destination.fitness > origin.fitness if maximising else destination.fitness < origin.fitness
            if not better:
                rejected += 1
                continue
            scores[destination.id] = destination.fitness
            links[origin.id, destination.id] += 1
    if not tested:
        return None
    graph = assemble_reference(scores, links, str, operator.description, target)
    tested_ids = set(tested)
    for node in graph.nodes:
        if node.id not in tested_ids and node.category != "global":
            node.category = "untested"
    return EscapeLon(
        **graph.model_dump(),
        observed_basins=len(observed.nodes),
        tested_sources=tested,
        trials_per_source=TRIALS_PER_SOURCE,
        returned_to_source=returned,
        non_improving=rejected,
    )
