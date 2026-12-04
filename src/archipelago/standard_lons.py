"""Finite local-search neighbourhoods for the standard dashboard objectives."""

from collections import Counter
from functools import lru_cache
from math import ceil, isclose
from typing import Protocol

import numpy as np

from .config import DEFAULT_REFERENCE_SAMPLING, ReferenceSamplingConfig
from .landscape import assemble_reference, ils_transitions
from .models import LonReference, LonReferenceBatch, LonReferenceSampling


class Search[Key](Protocol):
    description: str
    maximising: bool

    def score(self, point: Key) -> float: ...
    def climb(self, point: Key) -> Key: ...
    def identify(self, point: Key) -> str: ...
    def start(self, rng: np.random.Generator) -> Key: ...
    def perturb(self, point: Key, rng: np.random.Generator) -> Key: ...


def sample_ils[Key: (str, tuple[int, ...])](
    search: Search[Key],
    target: float | None,
    default_starts: int,
    default_trials: int,
    *,
    anchor: Key | None = None,
    settings: ReferenceSamplingConfig = DEFAULT_REFERENCE_SAMPLING,
) -> LonReference:
    starts = settings.starts if settings.starts is not None else default_starts
    trials = settings.trials_per_start if settings.trials_per_start is not None else default_trials
    rng = np.random.default_rng(settings.seed)
    initial = (search.start(rng) for _ in range(starts))
    neutral: Counter[tuple[Key, Key]] = Counter()
    scores, links = ils_transitions(
        initial,
        lambda point: search.perturb(point, rng),
        search.climb,
        search.score,
        trials,
        perturbations_per_trial=settings.perturbations_per_trial,
        maximising=search.maximising,
        anchors={anchor: search.score(anchor)} if anchor is not None else None,
        neutral=neutral,
    )
    trial_label = "perturbations" if settings.perturbations_per_trial == 1 else "trials"
    method = f"{search.description} · {starts} starts · {trials} {trial_label} per start"
    if anchor is not None:
        method += " · certified optimum included after verification"
    sampling = LonReferenceSampling(
        seed=settings.seed,
        perturbations_per_trial=settings.perturbations_per_trial,
        batches=[LonReferenceBatch(starting_region="Preset start distribution", starts=starts, trials_per_start=trials)],
        schedule_version=settings.schedule_version,
        local_search_timing="after_trial",
    )
    return assemble_reference(scores, links, search.identify, method + settings.method_suffix(), target, neutral=neutral, sampling_plan=sampling)


def steepest[Key](point: Key, better_step) -> Key:
    while (following := better_step(point)) is not None:
        point = following
    return point


def tuple_id(point: tuple[int, ...]) -> str:
    return ":".join(map(str, point))


class CoordinateMesh:
    maximising = False

    def __init__(self, name: str, lower: np.ndarray, upper: np.ndarray, parameters: dict):
        self.name, self.lower, self.upper = name, lower, upper
        self.parameters = parameters
        step = 1.0 if name == "schwefel" else 0.5
        # An even number of intervals retains the centre of the runner's symmetric box exactly.
        self.steps = np.asarray([2 * ceil((b - a) / (2 * step)) for a, b in zip(lower, upper, strict=True)])
        self.spacing = (upper - lower) / self.steps
        self.offsets = np.concatenate((np.eye(lower.size, dtype=int), -np.eye(lower.size, dtype=int)))
        self.description = f"{name.title()} · bounded coordinate mesh (step ≤ {step:g}) · best ±1 step"
        if name == "ackley":
            self.description += " · broad and near-center starts"
        self.climb = lru_cache(maxsize=12000)(self._climb)
        self.separable = []
        if name in {"sphere", "schwefel"}:
            for i, count in enumerate(self.steps):
                grid = self.lower[i] + self.spacing[i] * np.arange(count + 1)
                if name == "sphere":
                    scores = grid**2
                else:
                    scores = -grid * np.sin(np.sqrt(np.abs(grid)))
                result = {}
                for index in np.argsort(scores, kind="stable"):
                    choices = range(max(0, index - 1), min(count, index + 1) + 1)
                    best = min(choices, key=lambda j: (scores[j], j))
                    result[index] = result[best] if scores[best] < scores[index] else int(index)
                self.separable.append(result)

    def raw(self, points: np.ndarray) -> np.ndarray:
        if self.name == "sphere":
            return np.sum(points * points, axis=-1)
        if self.name == "schwefel":
            return 418.9828872724339 * points.shape[-1] - np.sum(points * np.sin(np.sqrt(np.abs(points))), axis=-1)
        a, b, c = (self.parameters[k] for k in ("a", "b", "c"))
        radial = -a * np.exp(-b * np.sqrt(np.mean(points * points, axis=-1)))
        periodic = -np.exp(np.mean(np.cos(c * points), axis=-1))
        return radial + periodic + a + np.e

    def encode(self, point: np.ndarray) -> tuple[int, ...]:
        return tuple(map(int, np.rint((point - self.lower) / self.spacing).clip(0, self.steps)))

    def position(self, point: tuple[int, ...]) -> np.ndarray:
        return self.lower + self.spacing * point

    def score(self, point: tuple[int, ...]) -> float:
        value = float(self.raw(self.position(point)))
        if self.name == "ackley" and np.all(self.position(point) == 0) and isclose(value, 0, abs_tol=1e-12):
            return 0.0
        return value

    def _better(self, point: tuple[int, ...]) -> tuple[int, ...] | None:
        candidates = (np.asarray(point) + self.offsets).clip(0, self.steps)
        scores = self.raw(self.lower + self.spacing * candidates)
        best = int(np.argmin(scores))
        return tuple(map(int, candidates[best])) if scores[best] < self.score(point) - 1e-12 else None

    def _climb(self, point: tuple[int, ...]) -> tuple[int, ...]:
        if self.separable:
            return tuple(axis[index] for axis, index in zip(self.separable, point, strict=True))
        return steepest(point, self._better)

    def identify(self, point: tuple[int, ...]) -> str:
        return f"{self.name}:{tuple_id(point)}"

    def start(self, rng: np.random.Generator) -> tuple[int, ...]:
        # Interleave broad and centre-region starts to cover multiple parts of the landscape.
        size = rng.choice((0.015, 0.05, 0.10, 0.50) if self.name == "ackley" else (0.10, 0.50))
        centre = (self.lower + self.upper) / 2
        spread = size * (self.upper - self.lower)
        return self.encode(rng.uniform(centre - spread, centre + spread))

    def perturb(self, point: tuple[int, ...], rng: np.random.Generator) -> tuple[int, ...]:
        kicked = np.asarray(point).copy()
        axes = rng.choice(len(point), min(3, len(point)), replace=False)
        reach = np.maximum(2, self.steps[axes] // (8 if self.name == "schwefel" else 18))
        kicked[axes] += rng.integers(-reach, reach + 1)
        return tuple(map(int, kicked.clip(0, self.steps)))


class KnapsackSearch:
    maximising = True
    description = "Penalised knapsack fitness · best single flip or included/excluded item exchange"

    def __init__(self, values: np.ndarray, weights: np.ndarray, capacity: float, penalty: float):
        self.values, self.weights = values, weights
        self.capacity, self.penalty = capacity, penalty
        self.climb = lru_cache(maxsize=6000)(self._climb)

    def raw(self, values, weights):
        return values - self.penalty * np.maximum(0.0, weights - self.capacity)

    def score(self, point: tuple[int, ...]) -> float:
        return float(self.raw(np.dot(point, self.values), np.dot(point, self.weights)))

    def _better(self, point: tuple[int, ...]) -> tuple[int, ...] | None:
        bits = np.asarray(point)
        values, weights = bits @ self.values, bits @ self.weights
        current = float(self.raw(values, weights))
        signs = 1 - 2 * bits
        singles = self.raw(values + signs * self.values, weights + signs * self.weights)
        first = int(np.argmax(singles))
        best = singles[first]
        flip = [first]
        selected, unused = np.flatnonzero(bits), np.flatnonzero(1 - bits)
        if len(selected) and len(unused):
            new_v = values - self.values[selected, None] + self.values[unused]
            new_w = weights - self.weights[selected, None] + self.weights[unused]
            pairs = self.raw(new_v, new_w)
            i, j = np.unravel_index(np.argmax(pairs), pairs.shape)
            if pairs[i, j] > best:
                best, flip = pairs[i, j], [int(selected[i]), int(unused[j])]
        if best <= current + 1e-9:
            return None
        bits[flip] = 1 - bits[flip]
        return tuple(map(int, bits))

    def _climb(self, point: tuple[int, ...]) -> tuple[int, ...]:
        return steepest(point, self._better)

    def identify(self, point: tuple[int, ...]) -> str:
        return "knapsack:" + "".join(map(str, point))

    def start(self, rng: np.random.Generator) -> tuple[int, ...]:
        return tuple(map(int, rng.integers(0, 2, self.values.size)))

    def perturb(self, point: tuple[int, ...], rng: np.random.Generator) -> tuple[int, ...]:
        kicked = np.asarray(point).copy()
        indices = rng.choice(len(point), min(len(point), 5), replace=False)
        kicked[indices] = 1 - kicked[indices]
        return tuple(map(int, kicked))
