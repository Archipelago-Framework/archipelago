from __future__ import annotations

import re
import struct
from dataclasses import dataclass, field
from enum import Enum
from math import isfinite
from typing import Any, Protocol

import numpy as np

from .. import kernels
from ..errors import SchemaError
from ..records import Evaluation, Run
from . import genome as genome_mod
from .hashing import feature_hash, hash_tokens

PERMUTATION_DIMENSION = 64
TREE_DIMENSION = 128

# What a malformed genome_repr can raise while decoding or encoding.
DECODE_ERRORS = (ValueError, TypeError, KeyError, IndexError, struct.error)


# The space an encoding lives in. Decides which LSH family and layout apply.
class Metric(str, Enum):
    L2 = "l2"
    HAMMING = "hamming"
    JACCARD = "jaccard"


# Vectorised genomes for every row in input order, plus the sparse sets LSH needs for
# Jaccard spaces. Rows outside `mask` have a malformed genome and a zero vector.
@dataclass
class FeatureSet:
    matrix: np.ndarray
    metric: Metric
    hashes: list[str]
    mask: np.ndarray
    times: np.ndarray
    islands: np.ndarray
    generations: np.ndarray
    sets: list[np.ndarray] | None = None

    def __len__(self) -> int:
        return len(self.hashes)

    # Indices of the rows that can actually be clustered.
    @property
    def usable(self) -> np.ndarray:
        return np.flatnonzero(self.mask)


class Adapter(Protocol):
    metric: Metric

    # Dense vector, plus element ids for the set-valued spaces.
    def encode(self, genome: Any) -> tuple[np.ndarray, np.ndarray | None]: ...


# Continuous positions, min-max normalised onto the unit cube.
class RealVectorAdapter:
    metric = Metric.L2

    def __init__(self, encoding: str, lower: float | None, upper: float | None):
        self.encoding = encoding
        self.lower = lower
        self.upper = upper
        self.normalised = lower is not None and upper is not None and upper > lower

    def encode(self, genome: Any) -> tuple[np.ndarray, np.ndarray | None]:
        x = np.asarray(genome_mod.position(genome, self.encoding), dtype=np.float64)
        if self.normalised:
            x = (x - self.lower) / (self.upper - self.lower)
        return x, None


class BitstringAdapter:
    metric = Metric.HAMMING

    def encode(self, genome: Any) -> tuple[np.ndarray, np.ndarray | None]:
        return np.asarray(genome, dtype=np.float64), None


# A tour as its set of undirected edges.
class PermutationAdapter:
    metric = Metric.JACCARD

    def __init__(self, num_cities: int, seed: int):
        self.num_cities = num_cities
        self.dimension = PERMUTATION_DIMENSION
        self.seed = seed

    def encode(self, genome: Any) -> tuple[np.ndarray, np.ndarray | None]:
        if kernels.native is not None:
            return kernels.native.tour_features(genome, self.num_cities, self.seed, self.dimension)
        tour = np.asarray(genome, dtype=np.int64)
        nxt = np.concatenate((tour[1:], tour[:1]))
        low = np.minimum(tour, nxt)
        high = np.maximum(tour, nxt)
        ids = sorted_unique((low * self.num_cities + high).astype(np.uint64))
        return feature_hash(ids, self.dimension, self.seed), ids


# np.unique for a small 1-D array, without its per-call overhead.
def sorted_unique(values: np.ndarray) -> np.ndarray:
    values = np.sort(values)
    return values[np.r_[True, values[1:] != values[:-1]]] if values.size else values


_TOKEN = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|-?\d+\.?\d*|[(),]")


# Every subtree of a canonical prefix expression, as its own string.
def subtree_shingles(expression: str) -> list[str]:
    tokens = _TOKEN.findall(expression)
    shingles: list[str] = []
    position = 0

    def parse() -> str:
        nonlocal position
        if position >= len(tokens):
            return ""
        head = tokens[position]
        position += 1
        if position < len(tokens) and tokens[position] == "(":
            position += 1  # consume "("
            args = []
            while position < len(tokens) and tokens[position] != ")":
                args.append(parse())
                if position < len(tokens) and tokens[position] == ",":
                    position += 1
            if position < len(tokens):
                position += 1  # consume ")"
            node = f"{head}({','.join(args)})"
        else:
            node = head
        shingles.append(node)
        return node

    parse()
    return shingles


class ExpressionTreeAdapter:
    metric = Metric.JACCARD

    def __init__(self, seed: int):
        self.dimension = TREE_DIMENSION
        self.seed = seed

    def encode(self, genome: Any) -> tuple[np.ndarray, np.ndarray | None]:
        text = str(genome)
        # The kernel tokenises ASCII only, where the regex's \d means 0-9.
        if kernels.native is not None and text.isascii():
            return kernels.native.tree_features(text, self.seed, self.dimension)
        shingles = subtree_shingles(text)
        ids = sorted_unique(hash_tokens([s.encode() for s in shingles], self.seed))
        return feature_hash(ids, self.dimension, self.seed), ids


def build_adapter(encoding: str, benchmark_params: dict[str, Any], seed: int) -> Adapter:
    if encoding in (
        genome_mod.REAL_VECTOR,
        genome_mod.REAL_VECTOR_VELOCITY,
        genome_mod.REAL_VECTOR_SIGMA,
    ):
        return RealVectorAdapter(encoding, benchmark_params.get("lower"), benchmark_params.get("upper"))
    if encoding == genome_mod.BITSTRING:
        return BitstringAdapter()
    if encoding == genome_mod.PERMUTATION:
        size = benchmark_params.get("num_cities", benchmark_params.get("dimension"))
        if type(size) is not int or size < 2:
            raise SchemaError("A permutation run needs its tour length: set num_cities in island_start's benchmark_params.")
        return PermutationAdapter(size, seed)
    if encoding == genome_mod.EXPRESSION_TREE:
        return ExpressionTreeAdapter(seed)
    raise ValueError(f"no feature adapter for encoding: {encoding}")


# A row's dense vector (and element ids for set-valued spaces).
# Raises one of DECODE_ERRORS when the genome_repr is malformed or holds a NaN or infinite value.
def encode(adapter: Adapter, ev: Evaluation) -> tuple[np.ndarray, np.ndarray | None]:
    vector, ids = adapter.encode(genome_mod.decode(ev.genome_repr, ev.genome_repr_mode, ev.genome_encoding))
    if not np.isfinite(vector).all():
        raise ValueError(f"Evaluation {ev.individual_id} has a genome with a NaN or infinite value.")
    return vector, ids


# encode(), once per distinct text genome, keyed by the text rather than a genome_hash a runner could get wrong.
# Lists aren't cached: a key telling 1 from 1.0 and -0.0 from 0.0 would cost about what encoding does.
def encode_once(
    adapter: Adapter, ev: Evaluation, cache: dict[tuple[str, str], tuple[np.ndarray, np.ndarray | None]]
) -> tuple[np.ndarray, np.ndarray | None]:
    if not isinstance(ev.genome_repr, str):
        return encode(adapter, ev)
    key = (ev.genome_repr_mode, ev.genome_repr)
    found = cache.get(key)
    if found is None:
        found = cache[key] = encode(adapter, ev)
    return found


# Streaming: the usable rows' vectors in processing order, grown as rows arrive.
@dataclass
class FeatureStore:
    metric: Metric
    matrix: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    count: int = 0
    sets: list[np.ndarray] | None = None

    @property
    def rows(self) -> np.ndarray:
        return self.matrix[: self.count]


def store_rows(store: FeatureStore, vectors: list[np.ndarray], ids: list[np.ndarray | None]) -> None:
    width = max([store.matrix.shape[1], *(v.size for v in vectors)])
    size = store.count + len(vectors)
    if size > store.matrix.shape[0] or width > store.matrix.shape[1]:
        grown = np.zeros((max(size, 2 * store.matrix.shape[0], 256), width))
        grown[: store.count, : store.matrix.shape[1]] = store.matrix[: store.count]
        store.matrix = grown
    for offset, vector in enumerate(vectors):
        store.matrix[store.count + offset, : vector.size] = vector
    if store.metric is Metric.JACCARD:
        if store.sets is None:
            store.sets = []
        store.sets.extend(i if i is not None else np.empty(0, dtype=np.uint64) for i in ids)
    store.count = size


# Rows the graph leaves out, by individual id.
# A genome is malformed when it can't be decoded or its length differs from the first usable genome's.
@dataclass
class Unusable:
    malformed: list[str] = field(default_factory=list)
    non_finite: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.malformed) + len(self.non_finite)


# A row's features, or None after noting why the graph can't use it.
def usable_encoding(
    adapter: Adapter,
    ev: Evaluation,
    cache: dict[tuple[str, str], tuple[np.ndarray, np.ndarray | None]],
    width: int | None,
    unusable: Unusable,
) -> tuple[np.ndarray, np.ndarray | None] | None:
    if not isfinite(ev.fitness):
        unusable.non_finite.append(ev.individual_id)
        return None
    try:
        encoded = encode_once(adapter, ev, cache)
    except DECODE_ERRORS:
        encoded = None
    if encoded is None or (width is not None and encoded[0].size != width):
        unusable.malformed.append(ev.individual_id)
        return None
    return encoded


# Vectorise every evaluation. Returns the features and the rows the graph can't use.
def build_features(run: Run, seed: int) -> tuple[FeatureSet, Unusable]:
    encoding = run.meta.genome_encoding or ""
    adapter = build_adapter(encoding, run.meta.benchmark_params, seed)

    vectors: list[np.ndarray | None] = []
    sets: list[np.ndarray] = []
    hashes: list[str] = []
    mask: list[bool] = []
    times: list[float] = []
    islands: list[int] = []
    generations: list[int] = []
    unusable = Unusable()
    width: int | None = None
    cache: dict[tuple[str, str], tuple[np.ndarray, np.ndarray | None]] = {}

    for ev in run.evaluations:
        hashes.append(ev.genome_hash)
        times.append(run.corrected_time(ev))
        islands.append(ev.island_id)
        generations.append(ev.generation)
        encoded = usable_encoding(adapter, ev, cache, width, unusable)
        if encoded is None:
            vectors.append(None)
            sets.append(np.empty(0, dtype=np.uint64))
            mask.append(False)
            continue
        vector, ids = encoded
        width = vector.size
        vectors.append(vector)
        sets.append(ids if ids is not None else np.empty(0, dtype=np.uint64))
        mask.append(True)

    matrix = np.zeros((len(vectors), width or 0), dtype=np.float64)
    for i, vector in enumerate(vectors):
        if vector is not None:
            matrix[i, : vector.size] = vector

    features = FeatureSet(
        matrix=matrix,
        metric=adapter.metric,
        hashes=hashes,
        mask=np.asarray(mask, dtype=bool),
        times=np.asarray(times, dtype=np.float64),
        islands=np.asarray(islands, dtype=np.int64),
        generations=np.asarray(generations, dtype=np.int64),
        sets=sets if adapter.metric is Metric.JACCARD else None,
    )
    return features, unusable
