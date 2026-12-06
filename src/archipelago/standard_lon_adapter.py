"""Bind versioned runner snapshots to the standard ILS search rules."""

import json
from functools import lru_cache
from math import isclose

import numpy as np

from .config import DEFAULT_REFERENCE_SAMPLING, ReferenceSamplingConfig
from .encoding.features import DECODE_ERRORS
from .encoding.genome import BITSTRING, EXPRESSION_TREE, REAL_VECTOR, REAL_VECTOR_SIGMA, REAL_VECTOR_VELOCITY, decode, position
from .escape_lon import escape_operator
from .island_lon import Basin
from .models import LonReference
from .records import Evaluation
from .standard_lons import CoordinateMesh, KnapsackSearch, sample_ils
from .symbolic_lon import SymbolicSearch, restore_constants

_SCHEDULES = {"v1": {"standard": (32, 32), "ackley": (48, 32), "symbolic": (32, 18)}}


@lru_cache(maxsize=12)
def search_for(snapshot: str):
    metadata = json.loads(snapshot)
    neighborhood = metadata["neighborhood"]
    if neighborhood == "coordinate-mesh-v1":
        name = metadata["function"]
        lower, upper = (np.asarray(metadata[k], dtype=float) for k in ("lower", "upper"))
        parameters = metadata["parameters"]
        if (
            name not in {"sphere", "schwefel", "ackley"}
            or lower.ndim != 1
            or not 1 <= lower.size <= 100
            or upper.shape != lower.shape
            or not np.isfinite(lower).all()
            or not np.isfinite(upper).all()
            or np.any(lower >= upper)
            or np.any(upper - lower > 2000)
            or (name == "ackley" and any(not np.isfinite(float(parameters[k])) or float(parameters[k]) <= 0 for k in ("a", "b", "c")))
        ):
            return None
        return CoordinateMesh(name, lower, upper, parameters)
    if neighborhood == "penalised-knapsack-exchange-v1":
        values, weights = (np.asarray(metadata[k], dtype=float) for k in ("values", "weights"))
        capacity, penalty = float(metadata["capacity"]), float(metadata["penalty"])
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
        return KnapsackSearch(values, weights, capacity, penalty)
    if neighborhood == "symbolic-root-edit-v1":
        return SymbolicSearch(metadata)
    return None


@lru_cache(maxsize=12)
def standard_reference(snapshot: str, target: float | None, settings: ReferenceSamplingConfig = DEFAULT_REFERENCE_SAMPLING) -> LonReference:
    search = search_for(snapshot)
    assert search is not None
    schedule = _SCHEDULES[settings.schedule_version]
    if isinstance(search, SymbolicSearch):
        return sample_ils(search, target, *schedule["symbolic"], settings=settings)
    if isinstance(search, CoordinateMesh) and search.name == "ackley":
        zero = search.encode(np.zeros_like(search.lower))
        anchor = zero if target == 0 and np.all(search.position(zero) == 0) and search.climb(zero) == zero else None
        return sample_ils(search, target, *schedule["ackley"], anchor=anchor, settings=settings)
    return sample_ils(search, target, *schedule["standard"], settings=settings)


def standard_callbacks(meta, settings: ReferenceSamplingConfig = DEFAULT_REFERENCE_SAMPLING):
    try:
        snapshot = json.dumps(meta.landscape, sort_keys=True, separators=(",", ":"), allow_nan=False)
        search = search_for(snapshot)
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    if search is None or search.maximising != meta.maximising:
        return None

    def verified(row: Evaluation):
        try:
            if isinstance(search, SymbolicSearch):
                if row.genome_encoding != EXPRESSION_TREE:
                    return None
                point = decode(row.genome_repr, row.genome_repr_mode, row.genome_encoding)
                if len(point) > 8000:
                    return None
                point = restore_constants(point, row.gp_exact_constants)
                raw = search.score(point)
                exact_coordinate = True
            elif isinstance(search, KnapsackSearch):
                if row.genome_encoding != BITSTRING:
                    return None
                point = tuple(decode(row.genome_repr, row.genome_repr_mode, row.genome_encoding))
                if len(point) != len(search.values) or any(bit not in (0, 1) for bit in point):
                    return None
                raw = search.score(point)
                exact_coordinate = True
            else:
                if row.genome_encoding not in (REAL_VECTOR, REAL_VECTOR_VELOCITY, REAL_VECTOR_SIGMA):
                    return None
                genome = decode(row.genome_repr, row.genome_repr_mode, row.genome_encoding)
                x = np.asarray(position(genome, row.genome_encoding), dtype=float)
                if x.shape != search.lower.shape or not np.isfinite(x).all() or np.any(x < search.lower) or np.any(x > search.upper):
                    return None
                point = search.encode(x)
                raw = float(search.raw(x))
                exact_coordinate = bool(np.allclose(search.position(point), x, rtol=0, atol=1e-10))
        except (*DECODE_ERRORS, SyntaxError, KeyError, RecursionError, OverflowError):
            return None
        if not isclose(raw, row.fitness, rel_tol=1e-10, abs_tol=1e-9):
            return None
        return point, exact_coordinate

    def project(row: Evaluation) -> Basin | None:
        found = verified(row)
        if found is None:
            return None
        optimum = search.climb(found[0])
        if isinstance(optimum, str):
            return Basin(search.identify(optimum), search.score(optimum), expression=optimum)
        vector = tuple(search.position(optimum).tolist()) if isinstance(search, CoordinateMesh) else optimum
        return Basin(search.identify(optimum), search.score(optimum), vector=vector)

    def exact(row: Evaluation) -> str | None:
        found = verified(row)
        if found is None:
            return None
        point, exact_coordinate = found
        if not exact_coordinate or search.climb(point) != point:
            return ""
        if isinstance(search, SymbolicSearch):
            return search.identify(point) if isinstance(point, str) else None
        return search.identify(point) if isinstance(point, tuple) else None

    if isinstance(search, SymbolicSearch):
        escape = escape_operator(
            "Grammar-preserving tree perturbation + local tree edits",
            lambda _identifier, expression: expression,
            search.perturb,
            search.climb,
            search.identify,
            search.score,
        )
    else:

        def decode_optimum(identifier: str, _expression: str | None) -> tuple[int, ...] | None:
            _, _, suffix = identifier.partition(":")
            if isinstance(search, KnapsackSearch):
                return tuple(map(int, suffix)) if len(suffix) == search.values.size and set(suffix) <= {"0", "1"} else None
            point = tuple(map(int, suffix.split(":")))
            return point if len(point) == search.steps.size and all(0 <= i <= m for i, m in zip(point, search.steps, strict=True)) else None

        method = (
            "Five-bit flip + best flip or item exchange" if isinstance(search, KnapsackSearch) else "Coordinate perturbation + bounded mesh descent"
        )
        escape = escape_operator(method, decode_optimum, search.perturb, search.climb, search.identify, search.score)
    epsilon = min(1e-7, float(search.spacing.min()) / 4) if isinstance(search, CoordinateMesh) else None
    return lambda target: standard_reference(snapshot, target, settings), project, exact, escape, isinstance(search, CoordinateMesh), epsilon
