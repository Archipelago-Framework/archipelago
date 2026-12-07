from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from ...encoding import genome
from ...encoding.features import DECODE_ERRORS
from ...models import AttractorEpisode
from .episodes import Stall

CONTINUOUS = frozenset({genome.REAL_VECTOR, genome.REAL_VECTOR_VELOCITY, genome.REAL_VECTOR_SIGMA})
MAX_COORDINATE_CHECKS = 100_000_000  # Bounds the work when many representatives pass the first-coordinate filter.
type Location = list[float] | list[int] | str


@dataclass(frozen=True)
class Representative:
    id: str
    encoding: str
    location: Location
    episode: AttractorEpisode


def expected_dimension(encoding: str, params: dict[str, Any]) -> int | None:
    if encoding == genome.EXPRESSION_TREE:
        return None
    name = {genome.BITSTRING: "num_items", genome.PERMUTATION: "num_cities"}.get(encoding, "dimension")
    value = params.get(name, params.get("dimension"))
    return value if type(value) is int and value > 0 else None


def _decode(stall: Stall, dimension: int | None) -> Location:
    row = stall.incumbent
    encoding = row.genome_encoding
    value = genome.position(genome.decode(row.genome_repr, row.genome_repr_mode, encoding), encoding)
    if encoding == genome.EXPRESSION_TREE:
        if value.strip():
            return value
        raise genome.GenomeError("empty expression")
    if not isinstance(value, list) or not value or (dimension is not None and len(value) != dimension):
        raise genome.GenomeError("invalid solution dimension")

    if encoding in CONTINUOUS:
        if not all(type(coordinate) in (int, float) for coordinate in value):
            raise genome.GenomeError("expected numerical coordinates")
        result = np.asarray(value, dtype=np.float64)
        if np.isfinite(result).all():
            return result.tolist()
    elif encoding == genome.BITSTRING:
        if all(type(bit) is int and bit in (0, 1) for bit in value):
            if row.genome_repr_mode == "compact" and len(value) != int(row.genome_repr.split(":", 1)[0]):
                raise genome.GenomeError("packed bitstring is shorter than its declared length")
            return value
    elif all(type(city) is int and city >= 0 for city in value) and len(set(value)) == len(value):
        return value
    raise genome.GenomeError("invalid solution location")


class _ContinuousGroup:
    def __init__(self, width: int):
        self.positions = np.empty((16, width))
        self.representatives: list[Representative] = []
        self.coordinate_checks = 0

    def _count_checks(self, checks: int) -> None:
        self.coordinate_checks += checks
        if self.coordinate_checks > MAX_COORDINATE_CHECKS:
            raise ValueError(
                f"Continuous location matching exceeded {MAX_COORDINATE_CHECKS:,} coordinate checks. Increase the minimum stall evaluations and rerun."
            )

    def nearest(self, point: np.ndarray, epsilon: float) -> Representative | None:
        positions = self.positions[: len(self.representatives)]
        # Reject impossible matches using the first coordinate, then compute the exact distance.
        self._count_checks(len(positions))
        with np.errstate(over="ignore"):
            candidates = np.flatnonzero(np.abs(positions[:, 0] - point[0]) < epsilon)
            if candidates.size == 0:
                return None
            self._count_checks(candidates.size * point.size)
            distances = np.max(np.abs(positions[candidates] - point), axis=1)
        # Candidates are in ascending representative ID order, so argmin resolves ties.
        nearest = int(np.argmin(distances))
        return self.representatives[candidates[nearest]] if distances[nearest] < epsilon else None

    def add(self, point: np.ndarray, representative: Representative) -> None:
        index = len(self.representatives)
        if index == len(self.positions):
            grown = np.empty((2 * index, self.positions.shape[1]))
            grown[:index] = self.positions
            self.positions = grown
        self.positions[index] = point
        self.representatives.append(representative)


def assign_locations(stalls: list[Stall], params: dict[str, Any], epsilon: float) -> tuple[list[Representative], dict[str, str]]:
    representatives: list[Representative] = []
    nodes: dict[str, str] = {}
    continuous: dict[str, _ContinuousGroup] = {}
    discrete: dict[tuple[str, str | tuple[int, ...]], Representative] = {}
    for stall in sorted(stalls, key=lambda s: (s.episode.island_id, s.episode.start_eval, s.episode.incumbent_id)):
        encoding = stall.incumbent.genome_encoding
        dimension = expected_dimension(encoding, params)
        group = continuous.get(encoding)
        if dimension is None and group is not None:
            dimension = group.positions.shape[1]
        try:
            location = _decode(stall, dimension)
        except (*DECODE_ERRORS, OverflowError):
            continue

        episode = stall.episode
        node_id = f"attractor-node-{len(representatives)}"
        new = Representative(node_id, encoding, location, episode)
        if encoding in CONTINUOUS:
            point = np.asarray(location, dtype=np.float64)
            if group is None:
                group = continuous[encoding] = _ContinuousGroup(len(point))
            # A stall joins the first location within epsilon, so each location is represented by the first stall found there.
            representative = group.nearest(point, epsilon)
            if representative is None:
                group.add(point, new)
                representative = new
        else:
            key = (encoding, location if isinstance(location, str) else tuple(location))
            representative = discrete.setdefault(key, new)
        if representative is new:
            representatives.append(new)
        nodes[episode.id] = representative.id
    return representatives, nodes


def with_location(episode: AttractorEpisode, nodes: Mapping[str, str]) -> AttractorEpisode:
    node_id = nodes.get(episode.id)
    return episode if node_id is None else episode.model_copy(update={"node_id": node_id, "location_status": "located"})
