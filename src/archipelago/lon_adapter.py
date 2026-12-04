"""Dispatch the run's objective snapshot to a common LON interface."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .config import DEFAULT_REFERENCE_SAMPLING, DEFAULT_TSP_REFERENCE, ReferenceSamplingConfig, TSPReferenceConfig
from .escape_lon import EscapeOperator, escape_operator
from .island_lon import Basin
from .landscape import canonical, landscape_for, sample_reference, tour_id
from .models import LonReference
from .rastrigin import model, rastrigin_id, rastrigin_key, sample_rastrigin
from .records import Evaluation, RunMeta
from .standard_lon_adapter import standard_callbacks


@dataclass(frozen=True)
class Adapter:
    reference: Callable[[float | None], LonReference]
    project: Callable[[Evaluation], Basin | None]
    # None means the logged score did not verify. An empty string means it did, but the genome was not optimal.
    exact: Callable[[Evaluation], str | None]
    escape: EscapeOperator
    audit_all: bool = True
    coordinate_epsilon: float | None = None
    tsp_reference: TSPReferenceConfig | None = None


def adapter_for(
    meta: RunMeta,
    tsp_reference: TSPReferenceConfig = DEFAULT_TSP_REFERENCE,
    reference_sampling: ReferenceSamplingConfig = DEFAULT_REFERENCE_SAMPLING,
) -> Adapter | None:
    key = rastrigin_key(meta.landscape, meta.maximising) if meta.benchmark == "shifted_rotated" else None
    if key:
        continuous = model(*key)

        def project(row: Evaluation) -> Basin | None:
            location = continuous.location(row)
            if location is None:
                return None
            optimum = continuous.basin(location)
            minimum = continuous.optimum(optimum)
            return Basin(rastrigin_id(optimum), continuous.score(minimum), vector=tuple((minimum + continuous.shift).tolist()))

        def exact(row: Evaluation) -> str | None:
            location = continuous.location(row)
            if location is None:
                return None
            basin = continuous.exact_basin(location)
            return rastrigin_id(basin) if basin is not None else ""

        def decode_rastrigin(identifier: str, _expression: str | None) -> tuple[int, ...] | None:
            point = tuple(map(int, identifier.removeprefix("rastrigin:").split("-")))
            if len(point) == len(continuous.axes) and all(0 <= i < len(optima) for i, (_, optima) in zip(point, continuous.axes, strict=True)):
                return point
            return None

        escape = escape_operator(
            "Single-axis perturbation + separable Rastrigin descent",
            decode_rastrigin,
            continuous.perturb,
            lambda basin: continuous.basin(continuous.optimum(basin)),
            rastrigin_id,
            lambda basin: continuous.score(continuous.optimum(basin)),
        )
        epsilon = min([1e-7, *(float(np.diff(points).min()) / 4 for _, points in continuous.axes if len(points) > 1)])
        return Adapter(lambda target: sample_rastrigin(key, target, reference_sampling), project, exact, escape, coordinate_epsilon=epsilon)

    tour = landscape_for(meta.landscape, meta.maximising)
    if not tour:
        callbacks = standard_callbacks(meta, reference_sampling)
        return Adapter(*callbacks) if callbacks else None

    def tour_project(row: Evaluation) -> Basin | None:
        position = tour.from_evaluation(row)
        if position is None or tour.score(position) != row.fitness:
            return None
        optimum = tour.climb(position)
        return Basin(tour_id(optimum), tour.score(optimum), vector=optimum)

    def tour_exact(row: Evaluation) -> str | None:
        position = tour.from_evaluation(row)
        if position is None:
            return None
        value, exact = tour.check(position)
        if value != row.fitness:
            return None
        return tour_id(position) if exact else ""

    def decode_tour(identifier: str, _expression: str | None) -> tuple[int, ...] | None:
        point = tuple(map(int, identifier.split("-")))
        if len(point) == tour.n and set(point) == set(range(tour.n)):
            return canonical(point)
        return None

    escape = escape_operator(tour.escape_method, decode_tour, tour.perturb, tour.climb, tour_id, tour.score)
    return Adapter(
        lambda target: sample_reference(tour.distances.tobytes(), tour.n, target, tsp_reference),
        tour_project,
        tour_exact,
        escape,
        tsp_reference=tsp_reference,
    )
