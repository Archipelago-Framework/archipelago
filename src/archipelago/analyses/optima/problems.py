from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
from math import acos, ceil, e, floor, isclose, pi, sin
from typing import Any

import numpy as np
from scipy.optimize import minimize

from ...encoding.features import DECODE_ERRORS
from ...encoding.genome import BITSTRING, REAL_VECTOR, REAL_VECTOR_SIGMA, REAL_VECTOR_VELOCITY, decode, position
from ...records import Evaluation

# Reference chains for discrete problems.
STARTS = 32
# A continuous chain takes ~200 improving steps to settle, so fewer chains keep its graph readable and small.
CONTINUOUS_STARTS = 12


# One problem's local search, as the reference ILS and the island paths use it.
@dataclass(frozen=True)
class Problem:
    name: str
    method: str
    maximising: bool
    starts: int
    # The chain number lets TSP alternate random and nearest-neighbour tours.
    start: Callable[[np.random.Generator, int], Any]
    perturb: Callable[[Any, np.random.Generator], Any]
    climb: Callable[[Any], Any]
    score: Callable[[Any], float]
    identify: Callable[[Any], str]
    # The local optimum a logged evaluation climbs to, or None when the row can't be rebuilt exactly.
    locate: Callable[[Evaluation], Any | None]


def _steepest[Key](point: Key, better_step: Callable[[Key], Key | None]) -> Key:
    while (following := better_step(point)) is not None:
        point = following
    return point


def knapsack_problem(definition: dict) -> Problem | None:
    values, weights = (np.asarray(definition[key], dtype=float) for key in ("values", "weights"))
    capacity, penalty = float(definition["capacity"]), float(definition["penalty"])
    if (
        values.ndim != 1
        or not 1 <= values.size <= 500
        or weights.shape != values.shape
        or not np.isfinite(values).all()
        or not np.isfinite(weights).all()
        or np.any(weights <= 0)
        or not np.isfinite([capacity, penalty]).all()
        or capacity < 0
        or penalty < 0
    ):
        return None

    def raw(value: Any, weight: Any) -> Any:
        return value - penalty * np.maximum(0.0, weight - capacity)

    def score(point: tuple[int, ...]) -> float:
        return float(raw(np.dot(point, values), np.dot(point, weights)))

    # The best single flip, or the best swap of an included item for an excluded one.
    def better(point: tuple[int, ...]) -> tuple[int, ...] | None:
        bits = np.asarray(point)
        value, weight = bits @ values, bits @ weights
        current = float(raw(value, weight))
        signs = 1 - 2 * bits
        singles = raw(value + signs * values, weight + signs * weights)
        first = int(np.argmax(singles))
        best = singles[first]
        flip = [first]
        selected, unused = np.flatnonzero(bits), np.flatnonzero(1 - bits)
        if len(selected) and len(unused):
            pairs = raw(value - values[selected, None] + values[unused], weight - weights[selected, None] + weights[unused])
            i, j = np.unravel_index(np.argmax(pairs), pairs.shape)
            if pairs[i, j] > best:
                best, flip = pairs[i, j], [int(selected[i]), int(unused[j])]
        if best <= current + 1e-9:
            return None
        bits[flip] = 1 - bits[flip]
        return tuple(map(int, bits))

    @lru_cache(maxsize=6000)
    def climb(point: tuple[int, ...]) -> tuple[int, ...]:
        return _steepest(point, better)

    def perturb(point: tuple[int, ...], rng: np.random.Generator) -> tuple[int, ...]:
        kicked = np.asarray(point).copy()
        indices = rng.choice(len(point), min(len(point), 5), replace=False)
        kicked[indices] = 1 - kicked[indices]
        return tuple(map(int, kicked))

    def locate(row: Evaluation) -> tuple[int, ...] | None:
        if row.genome_encoding != BITSTRING:
            return None
        try:
            bits = tuple(decode(row.genome_repr, row.genome_repr_mode, row.genome_encoding))
        except DECODE_ERRORS:
            return None
        if len(bits) != values.size or any(bit not in (0, 1) for bit in bits):
            return None
        if not isclose(score(bits), row.fitness, rel_tol=1e-10, abs_tol=1e-9):
            return None
        return climb(bits)

    return Problem(
        "Knapsack",
        "Five-bit flip kick + best flip or item exchange",
        True,
        STARTS,
        lambda rng, _: tuple(map(int, rng.integers(0, 2, values.size))),
        perturb,
        climb,
        score,
        lambda point: "knapsack:" + "".join(map(str, point)),
        locate,
    )


# The runner's bounded box for Schwefel and Ackley, and the function's value at any points in it.
@dataclass(frozen=True)
class Box:
    name: str
    lower: np.ndarray
    upper: np.ndarray
    parameters: dict

    def raw(self, points: np.ndarray) -> np.ndarray:
        if self.name == "schwefel":
            return 418.9828872724339 * points.shape[-1] - np.sum(points * np.sin(np.sqrt(np.abs(points))), axis=-1)
        a, b, c = (self.parameters[key] for key in ("a", "b", "c"))
        radial = -a * np.exp(-b * np.sqrt(np.mean(points * points, axis=-1)))
        periodic = -np.exp(np.mean(np.cos(c * points), axis=-1))
        return radial + periodic + a + np.e


# The logged real vector of a row, when it lies in the box and re-scores to the logged fitness.
def _real_point(row: Evaluation, box: Box) -> np.ndarray | None:
    if row.genome_encoding not in (REAL_VECTOR, REAL_VECTOR_VELOCITY, REAL_VECTOR_SIGMA):
        return None
    try:
        x = np.asarray(position(decode(row.genome_repr, row.genome_repr_mode, row.genome_encoding), row.genome_encoding), dtype=float)
    except (*DECODE_ERRORS, OverflowError, TypeError, ValueError):
        return None
    if x.shape != box.lower.shape or not np.isfinite(x).all() or np.any(x < box.lower) or np.any(x > box.upper):
        return None
    return x if isclose(float(box.raw(x)), row.fitness, rel_tol=1e-10, abs_tol=1e-9) else None


# Every per-axis minimum of a separable term in [lower, upper], and the maxima that separate their basins.
def _axis_basins(slope: Callable[[np.ndarray], np.ndarray], lower: float, upper: float) -> tuple[np.ndarray, np.ndarray]:
    grid = np.linspace(lower, upper, 200_001)
    slopes = slope(grid)
    cuts: list[float] = []
    minima: list[float] = [lower] if slopes[0] > 0 else []
    for i in np.flatnonzero(np.sign(slopes[:-1]) * np.sign(slopes[1:]) < 0):
        left, right, falling = grid[i], grid[i + 1], slopes[i] < 0
        for _ in range(60):
            middle = (left + right) / 2
            if (slope(np.asarray(middle)) < 0) == falling:
                left = middle
            else:
                right = middle
        (minima if falling else cuts).append((left + right) / 2)
    if slopes[-1] < 0:
        minima.append(upper)
    return np.asarray(cuts), np.asarray(minima)


def _schwefel_problem(box: Box) -> Problem:
    # The slope of -x sin(sqrt|x|), the same on both sides of zero.
    def slope(x: np.ndarray) -> np.ndarray:
        root = np.sqrt(np.abs(x))
        return -np.sin(root) - root / 2 * np.cos(root)

    axes = [_axis_basins(slope, a, b) for a, b in zip(box.lower, box.upper, strict=True)]

    def basin(x: np.ndarray) -> tuple[int, ...]:
        return tuple(int(np.searchsorted(cuts, value, side="right")) for value, (cuts, _) in zip(x, axes, strict=True))

    def optimum(key: tuple[int, ...]) -> np.ndarray:
        return np.asarray([minima[index] for index, (_, minima) in zip(key, axes, strict=True)])

    def perturb(key: tuple[int, ...], rng: np.random.Generator) -> tuple[int, ...]:
        axis = int(rng.integers(len(key)))
        moved = list(key)
        moved[axis] = int(np.clip(key[axis] + rng.choice((-2, -1, 1, 2)), 0, len(axes[axis][1]) - 1))
        return tuple(moved)

    def locate(row: Evaluation) -> tuple[int, ...] | None:
        x = _real_point(row, box)
        return basin(x) if x is not None else None

    return Problem(
        "Schwefel",
        "Single-axis kick to a nearby basin + exact per-axis descent",
        False,
        CONTINUOUS_STARTS,
        lambda rng, _: basin(rng.uniform(box.lower, box.upper)),
        perturb,
        # Separable, so a basin key already names its exact optimum.
        lambda key: key,
        lambda key: float(box.raw(optimum(key))),
        lambda key: "schwefel:" + "-".join(map(str, key)),
        locate,
    )


def _ackley_problem(box: Box) -> Problem:
    a, b, c = (float(box.parameters[name]) for name in ("a", "b", "c"))
    # The cosine term repeats every period along each axis, and each local minimum sits inside one such cell.
    period = 2 * pi / c
    bounds = list(zip(box.lower, box.upper, strict=True))
    optima: dict[tuple[int, ...], tuple[np.ndarray, float]] = {}
    descended: dict[bytes, tuple[int, ...]] = {}

    def value_and_slope(x: np.ndarray) -> tuple[float, np.ndarray]:
        size = x.size
        radius = float(np.sqrt(np.mean(x * x)))
        ripple = float(np.mean(np.cos(c * x)))
        value = -a * np.exp(-b * radius) - np.exp(ripple) + a + e
        radial = a * b * np.exp(-b * radius) * x / (size * radius) if radius > 0 else np.zeros_like(x)
        return value, radial + np.exp(ripple) * c * np.sin(c * x) / size

    def descend(x: np.ndarray) -> tuple[int, ...]:
        if (cached := descended.get(x.tobytes())) is not None:
            return cached
        end = minimize(value_and_slope, x, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 2000, "ftol": 1e-15, "gtol": 1e-10}).x
        key = tuple(int(cell) for cell in np.rint(end / period))
        if key not in optima:
            # The global optimum is the cone's tip at the origin, where the slope is undefined and L-BFGS stalls just short.
            point = np.zeros_like(end) if not any(key) else end
            optima[key] = (point, 0.0 if not any(key) else float(box.raw(point)))
        descended[x.tobytes()] = key
        return key

    def perturb(key: tuple[int, ...], rng: np.random.Generator) -> tuple[int, ...]:
        x = optima[key][0].copy()
        axis = int(rng.integers(x.size))
        x[axis] = np.clip(x[axis] + rng.uniform(-2, 2) * period, box.lower[axis], box.upper[axis])
        return descend(x)

    def locate(row: Evaluation) -> tuple[int, ...] | None:
        x = _real_point(row, box)
        return descend(x) if x is not None else None

    return Problem(
        "Ackley",
        "Single-axis kick + bounded L-BFGS descent to a true local minimum",
        False,
        CONTINUOUS_STARTS,
        lambda rng, _: descend(rng.uniform(box.lower, box.upper)),
        perturb,
        lambda key: key,
        lambda key: optima[key][1],
        lambda key: "ackley:" + "-".join(map(str, key)),
        locate,
    )


def box_problem(definition: dict) -> Problem | None:
    name = definition["function"]
    lower, upper = (np.asarray(definition[key], dtype=float) for key in ("lower", "upper"))
    parameters = definition["parameters"]
    if (
        name not in {"schwefel", "ackley"}
        or lower.ndim != 1
        or not 1 <= lower.size <= 100
        or upper.shape != lower.shape
        or not np.isfinite(lower).all()
        or not np.isfinite(upper).all()
        or np.any(lower >= upper)
        or np.any(upper - lower > 2000)
        or (name == "ackley" and any(not np.isfinite(float(parameters[key])) or float(parameters[key]) <= 0 for key in ("a", "b", "c")))
    ):
        return None
    box = Box(name, lower, upper, parameters)
    return {"schwefel": _schwefel_problem, "ackley": _ackley_problem}[name](box)


RASTRIGIN_PERIOD = 2 * pi


def _rastrigin_slope(x: float) -> float:
    return 2 * x + 10 * RASTRIGIN_PERIOD * sin(RASTRIGIN_PERIOD * x)


# Every maximum and the minimiser of each attraction interval in [lower, upper], solved exactly between inflection points.
def _rastrigin_axis(lower: float, upper: float) -> tuple[np.ndarray, np.ndarray]:
    inflection = acos(-2 / (10 * RASTRIGIN_PERIOD**2)) / RASTRIGIN_PERIOD
    turning = sorted(x for k in range(floor(lower), ceil(upper) + 1) for x in (k - inflection, k + inflection) if lower < x < upper)
    cuts: list[float] = []
    minima: list[float] = []
    for left, right in pairwise([lower, *turning, upper]):
        dl, dr = _rastrigin_slope(left), _rastrigin_slope(right)
        if dl * dr >= 0:
            continue
        # The slope is monotone between inflection points.
        for _ in range(48):
            mid = (left + right) / 2
            if (_rastrigin_slope(mid) > 0) == (dl > 0):
                left = mid
            else:
                right = mid
        (minima if dl < 0 else cuts).append((left + right) / 2)
    limits = [lower, *cuts, upper]
    optima = [
        next((x for x in minima if left < x < right), left if _rastrigin_slope((left + right) / 2) >= 0 else right)
        for left, right in pairwise(limits)
    ]
    return np.asarray(cuts), np.asarray(optima)


# The runner's Rastrigin, shifted so its optimum can sit anywhere in the box.
def rastrigin_problem(definition: dict) -> Problem | None:
    try:
        shift, lower, upper = (np.asarray(definition[key], dtype=float) for key in ("shift", "lower", "upper"))
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    if shift.ndim != 1 or not 1 <= shift.size <= 100 or any(x.shape != shift.shape or not np.isfinite(x).all() for x in (shift, lower, upper)):
        return None
    if np.any(lower >= upper) or np.any(shift < lower) or np.any(shift > upper) or np.any(np.abs(np.r_[lower - shift, upper - shift]) > 200):
        return None
    # Everything below works in z = x - shift, where the optimum is the origin.
    lower, upper = lower - shift, upper - shift
    axes = [_rastrigin_axis(a, b) for a, b in zip(lower, upper, strict=True)]

    def value(z: np.ndarray) -> float:
        return float(10 * z.size + np.sum(z * z - 10 * np.cos(RASTRIGIN_PERIOD * z)))

    def basin(z: np.ndarray) -> tuple[int, ...]:
        return tuple(int(np.searchsorted(cuts, x, side="right")) for x, (cuts, _) in zip(z, axes, strict=True))

    def optimum(key: tuple[int, ...]) -> np.ndarray:
        return np.asarray([optima[index] for index, (_, optima) in zip(key, axes, strict=True)])

    def perturb(key: tuple[int, ...], rng: np.random.Generator) -> tuple[int, ...]:
        point = optimum(key)
        axis = rng.integers(point.size)
        point[axis] = np.clip(point[axis] + rng.uniform(-2, 2), lower[axis], upper[axis])
        return basin(point)

    def locate(row: Evaluation) -> tuple[int, ...] | None:
        if row.genome_encoding != REAL_VECTOR:
            return None
        try:
            x = np.asarray(decode(row.genome_repr, row.genome_repr_mode, row.genome_encoding), dtype=float)
        except (*DECODE_ERRORS, OverflowError):
            return None
        if x.shape != shift.shape or not np.isfinite(x).all():
            return None
        z = x - shift
        if np.any(z < lower) or np.any(z > upper) or not isclose(value(z), row.fitness, rel_tol=1e-12, abs_tol=1e-10):
            return None
        return basin(z)

    return Problem(
        "Rastrigin",
        "Single-axis kick + separable Rastrigin descent",
        False,
        CONTINUOUS_STARTS,
        lambda rng, _: basin(rng.uniform(lower, upper)),
        perturb,
        # Separable, so a basin key already names its exact optimum.
        lambda key: key,
        lambda key: value(optimum(key)),
        lambda key: "rastrigin:" + "-".join(map(str, key)),
        locate,
    )
