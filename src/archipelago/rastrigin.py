"""Independent ILS for the runner's bounded, unrotated Rastrigin objective."""

from collections import Counter
from functools import lru_cache
from itertools import pairwise
from math import acos, ceil, floor, isclose, pi, sin

import numpy as np

from .config import DEFAULT_REFERENCE_SAMPLING, ReferenceSamplingConfig
from .encoding.features import DECODE_ERRORS
from .encoding.genome import REAL_VECTOR, decode
from .landscape import assemble_reference, ils_transitions
from .models import LonReference, LonReferenceBatch, LonReferenceSampling
from .records import Evaluation

PERIOD = 2 * pi
STATIONARY_TOLERANCE = 1e-10
Vector = tuple[float, ...]
# Distant starts need more trials to traverse intermediate wells.
_STRATA = {"v1": ((None, 3, 512), (24, 5, 384), (12, 6, 256), (6, 8, 192), (3, 12, 128), (1, 10, 64))}


def _sampling_strata(settings: ReferenceSamplingConfig) -> tuple[tuple[int | None, int, int], ...]:
    original = _STRATA[settings.schedule_version]
    counts = [count for _, count, _ in original]
    if settings.starts is not None:
        # Allocate whole starts proportionally, breaking ties in the order of the strata.
        total = sum(counts)
        shares = [divmod(count * settings.starts, total) for count in counts]
        counts = [whole for whole, _ in shares]
        order = sorted(range(len(shares)), key=lambda index: -shares[index][1])
        for index in order[: settings.starts - sum(counts)]:
            counts[index] += 1
    return tuple(
        (span, count, settings.trials_per_start if settings.trials_per_start is not None else trials)
        for (span, _, trials), count in zip(original, counts, strict=True)
    )


def slope(x: float) -> float:
    return 2 * x + 10 * PERIOD * sin(PERIOD * x)


def axis_basins(lower: float, upper: float) -> tuple[np.ndarray, np.ndarray]:
    """Find all maxima and the minimizer of each attraction interval in the box."""
    inflection = acos(-2 / (10 * PERIOD**2)) / PERIOD
    turning = sorted(x for k in range(floor(lower), ceil(upper) + 1) for x in (k - inflection, k + inflection) if lower < x < upper)
    brackets = [lower, *turning, upper]
    cuts: list[float] = []
    minima: list[float] = []
    for left, right in pairwise(brackets):
        dl, dr = slope(left), slope(right)
        if dl * dr >= 0:
            continue
        # The derivative is monotone on each interval between inflection points.
        for _ in range(48):
            mid = (left + right) / 2
            if (slope(mid) > 0) == (dl > 0):
                left = mid
            else:
                right = mid
        root = (left + right) / 2
        (minima if dl < 0 else cuts).append(root)

    limits = [lower, *cuts, upper]
    optima = [next((x for x in minima if left < x < right), left if slope((left + right) / 2) >= 0 else right) for left, right in pairwise(limits)]
    return np.asarray(cuts), np.asarray(optima)


def rastrigin_id(basin: tuple[int, ...]) -> str:
    return "rastrigin:" + "-".join(map(str, basin))


class ShiftedRastrigin:
    def __init__(self, shift: Vector, lower: Vector, upper: Vector):
        self.shift = np.asarray(shift)
        self.lower = np.asarray(lower) - self.shift
        self.upper = np.asarray(upper) - self.shift
        self.axes = [axis_basins(a, b) for a, b in zip(self.lower, self.upper, strict=True)]

    @staticmethod
    def score(z: np.ndarray) -> float:
        return float(10 * z.size + np.sum(z * z - 10 * np.cos(PERIOD * z)))

    def location(self, row: Evaluation) -> np.ndarray | None:
        if row.genome_encoding != REAL_VECTOR:
            return None
        try:
            x = np.asarray(decode(row.genome_repr, row.genome_repr_mode, row.genome_encoding), dtype=float)
        except (*DECODE_ERRORS, OverflowError):
            return None
        if x.shape != self.shift.shape or not np.isfinite(x).all():
            return None
        z = x - self.shift
        if np.any(z < self.lower) or np.any(z > self.upper):
            return None
        return z if isclose(self.score(z), row.fitness, rel_tol=1e-12, abs_tol=1e-10) else None

    def basin(self, z: np.ndarray) -> tuple[int, ...]:
        return tuple(int(np.searchsorted(cuts, x, side="right")) for x, (cuts, _) in zip(z, self.axes, strict=True))

    def optimum(self, key: tuple[int, ...]) -> np.ndarray:
        return np.asarray([optima[index] for index, (_, optima) in zip(key, self.axes, strict=True)])

    def perturb(self, current: tuple[int, ...], rng: np.random.Generator) -> tuple[int, ...]:
        point = self.optimum(current)
        axis = rng.integers(point.size)
        point[axis] = np.clip(point[axis] + rng.uniform(-2, 2), self.lower[axis], self.upper[axis])
        return self.basin(point)

    def exact_basin(self, z: np.ndarray) -> tuple[int, ...] | None:
        gradient = 2 * z + 10 * PERIOD * np.sin(PERIOD * z)
        stationary = (np.abs(gradient) <= 1e-7) | ((z == self.lower) & (gradient > 0)) | ((z == self.upper) & (gradient < 0))
        if not stationary.all():
            return None
        key = self.basin(z)
        return key if np.all(np.abs(z - self.optimum(key)) <= STATIONARY_TOLERANCE) else None


@lru_cache(maxsize=8)
def model(shift: Vector, lower: Vector, upper: Vector) -> ShiftedRastrigin:
    return ShiftedRastrigin(shift, lower, upper)


def rastrigin_key(metadata: dict, maximising: bool) -> tuple[Vector, Vector, Vector] | None:
    if maximising or metadata.get("neighborhood") != "separable-rastrigin":
        return None
    try:
        shift, lower, upper = (np.asarray(metadata[key], dtype=float) for key in ("shift", "lower", "upper"))
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    if shift.ndim != 1 or not 1 <= shift.size <= 100 or any(x.shape != shift.shape or not np.isfinite(x).all() for x in (shift, lower, upper)):
        return None
    if np.any(lower >= upper) or np.any(shift < lower) or np.any(shift > upper) or np.any(np.abs(np.r_[lower - shift, upper - shift]) > 200):
        return None
    return tuple(shift), tuple(lower), tuple(upper)


@lru_cache(maxsize=8)
def sample_rastrigin(
    key: tuple[Vector, Vector, Vector], target: float | None, settings: ReferenceSamplingConfig = DEFAULT_REFERENCE_SAMPLING
) -> LonReference:
    landscape = model(*key)
    rng = np.random.default_rng(settings.seed)
    strata = _sampling_strata(settings)
    centre = landscape.basin(np.zeros(landscape.shift.size))
    centre_score = landscape.score(landscape.optimum(centre))
    anchors = {centre: centre_score} if centre_score == target else {}
    scores = anchors
    links = Counter()
    neutral = Counter()
    batches = []
    for span, count, attempts in strata:
        if count == 0:
            continue
        region = "Full box" if span is None else f"Radius {span}"
        batches.append(LonReferenceBatch(starting_region=region, starts=count, trials_per_start=attempts))
        lower = landscape.lower if span is None else np.maximum(landscape.lower, -span)
        upper = landscape.upper if span is None else np.minimum(landscape.upper, span)
        starts = (landscape.basin(rng.uniform(lower, upper)) for _ in range(count))
        sampled, transitions = ils_transitions(
            starts,
            lambda basin: landscape.perturb(basin, rng),
            lambda basin: basin,
            lambda basin: landscape.score(landscape.optimum(basin)),
            attempts,
            perturbations_per_trial=settings.perturbations_per_trial,
            neutral=neutral,
        )
        scores.update(sampled)
        links.update(transitions)
    method = (
        f"Shifted Rastrigin {landscape.shift.size}D · 3 full-box starts and 41 starts across radii 1, 3, 6, 12 and 24 from the minimizer · "
        "64–512 single-axis perturbations per start · separable descent · certified optimum included when verified"
    )
    if strata != _STRATA["v1"] or settings.perturbations_per_trial != 1:
        schedule = "; ".join(f"{batch.starting_region}: {batch.starts} starts × {batch.trials_per_start} trials" for batch in batches)
        method = f"Shifted Rastrigin {landscape.shift.size}D · {schedule} · single-axis perturbation and separable descent"
    return assemble_reference(
        scores,
        links,
        rastrigin_id,
        method + settings.method_suffix(),
        target,
        neutral=neutral,
        sampling_plan=LonReferenceSampling(
            seed=settings.seed,
            perturbations_per_trial=settings.perturbations_per_trial,
            batches=batches,
            schedule_version=settings.schedule_version,
            local_search_timing="after_each_move",
        ),
    )
