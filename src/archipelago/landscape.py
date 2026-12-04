"""Independent reference LON assembly and the symmetric 2-opt adapter."""

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from functools import lru_cache

import numpy as np

from .config import DEFAULT_TSP_REFERENCE, TSPReferenceConfig
from .encoding.features import DECODE_ERRORS
from .encoding.genome import PERMUTATION, decode
from .models import LonNode, LonReference, LonReferenceBatch, LonReferenceSampling
from .records import Evaluation


def canonical(tour: tuple[int, ...]) -> tuple[int, ...]:
    start = tour.index(0)
    forward = tour[start:] + tour[:start]
    return min(forward, (0, *reversed(forward[1:])))


class TourLandscape:
    def __init__(self, distances: np.ndarray):
        self.distances = distances
        self.n = len(distances)
        self._invalid_moves = np.tri(self.n, k=1, dtype=bool)
        self._invalid_moves[0, -1] = True  # The first and last tour edges share a city.
        self.check = lru_cache(maxsize=8192)(self._check)
        self.climb = lru_cache(maxsize=4096)(self._climb)

    def from_evaluation(self, row: Evaluation) -> tuple[int, ...] | None:
        if row.genome_encoding != PERMUTATION:
            return None
        try:
            tour = tuple(decode(row.genome_repr, row.genome_repr_mode, row.genome_encoding))
        except DECODE_ERRORS:
            return None
        if len(tour) != self.n or any(type(city) is not int for city in tour) or set(tour) != set(range(self.n)):
            return None
        return canonical(tour)

    def score(self, tour: tuple[int, ...]) -> float:
        vector = np.asarray(tour)
        return float(self.distances[vector, np.roll(vector, -1)].sum())

    def _move(self, closed: np.ndarray) -> tuple[int, int] | None:
        # Reorder the distance matrix along the closed tour once. The two
        # overlapping views supply every replacement edge without pair-by-pair gathers.
        distances = self.distances[:, closed][closed]
        old_edges = np.diag(distances[:-1, 1:])
        gains = old_edges[:, None] + old_edges[None, :]
        gains -= distances[:-1, :-1]
        gains -= distances[1:, 1:]
        gains[self._invalid_moves] = -np.inf
        # Row-major order preserves the existing first-best tie break.
        best = int(gains.argmax())
        return divmod(best, self.n) if gains.flat[best] > 1e-9 else None

    def _check(self, tour: tuple[int, ...]) -> tuple[float, bool]:
        return self.score(tour), self._move(np.asarray((*tour, tour[0]))) is None

    def _climb(self, tour: tuple[int, ...]) -> tuple[int, ...]:
        closed = np.asarray((*tour, tour[0]))
        while (move := self._move(closed)) is not None:
            a, b = move
            section = closed[a + 1 : b + 1]
            section[:] = section[::-1]
            if closed[0] != 0:
                anchored = canonical(tuple(closed[:-1].tolist()))
                closed = np.asarray((*anchored, 0))
            elif closed[1] > closed[-2]:
                # The two orientations start at zero. Their second cities break the tie.
                closed = closed[::-1]
        return tuple(closed[:-1].tolist())

    def perturb(self, tour: tuple[int, ...], rng: np.random.Generator) -> tuple[int, ...]:
        if self.n < 8:
            # Four disjoint cuts require two cities per segment.
            a, b, c, d = rng.choice(self.n, 4, replace=False)
            kicked = list(tour)
            kicked[a], kicked[b] = kicked[b], kicked[a]
            kicked[c], kicked[d] = kicked[d], kicked[c]
            return canonical(tuple(kicked))
        a, b, c, d = sorted(rng.choice(self.n, 4, replace=False))
        while min(b - a, c - b, d - c, self.n + a - d) < 2:
            a, b, c, d = sorted(rng.choice(self.n, 4, replace=False))
        # The cyclic segments A, B, C, D reconnect as A, D, C, B.
        return canonical(tour[a:b] + tour[d:] + tour[:a] + tour[c:d] + tour[b:c])

    @property
    def escape_method(self) -> str:
        return "Double bridge + best-improvement 2-opt" if self.n >= 8 else "Two swaps + best-improvement 2-opt"

    def nearest_neighbor(self, first: int) -> tuple[int, ...]:
        unvisited = set(range(self.n)) - {first}
        tour = [first]
        while unvisited:
            city = min(unvisited, key=lambda city: (self.distances[tour[-1], city], city))
            unvisited.remove(city)
            tour.append(city)
        return canonical(tuple(tour))


def tour_id(tour: tuple[int, ...]) -> str:
    return "-".join(map(str, tour))


def landscape_for(metadata: dict, maximising: bool) -> TourLandscape | None:
    if maximising or metadata.get("neighborhood") != "symmetric-2-opt":
        return None
    try:
        values = np.asarray(metadata["distances"], dtype=np.float64)
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    if values.ndim != 2 or values.shape[0] < 4 or values.shape[0] != values.shape[1]:
        return None
    if not np.isfinite(values).all() or (values < 0).any() or not np.array_equal(values, values.T):
        return None
    return TourLandscape(values)


def spring_layout(size: int, edges: list[tuple[int, int]]) -> np.ndarray:
    if size <= 1:
        return np.zeros((size, 2))
    rng = np.random.default_rng(73)
    coords = rng.uniform(-1, 1, (size, 2))
    source, target = np.asarray(edges, dtype=int).reshape(-1, 2).T
    rest = 1.5 / np.sqrt(size)
    for step in range(65):
        sample = coords if size <= 800 else coords[rng.choice(size, 128, replace=False)]
        delta = coords[:, None] - sample
        distance = np.maximum(np.linalg.norm(delta, axis=2), 1e-6)
        force = (delta * ((rest / distance) ** 2)[..., None]).sum(axis=1) * (size / len(sample))
        edge_delta = coords[source] - coords[target]
        spring = edge_delta * (np.linalg.norm(edge_delta, axis=1) / rest)[:, None]
        np.add.at(force, source, -spring)
        np.add.at(force, target, spring)
        force -= coords * 0.2
        speed = np.maximum(np.linalg.norm(force, axis=1), 1e-6)
        coords += force * np.minimum(1, (0.14 * (1 - step / 66)) / speed)[:, None]
    coords -= (coords.min(axis=0) + coords.max(axis=0)) / 2
    return coords / max(float(np.max(np.abs(coords))), 1e-6)


def ils_transitions[Key: (str, tuple[int, ...])](
    starts: Iterable[Key],
    perturb: Callable[[Key], Key],
    climb: Callable[[Key], Key],
    score: Callable[[Key], float],
    attempts: int,
    *,
    perturbations_per_trial: int = 1,
    maximising: bool = False,
    anchors: dict[Key, float] | None = None,
    neutral: Counter[tuple[Key, Key]] | None = None,
) -> tuple[dict[Key, float], Counter[tuple[Key, Key]]]:
    scores = dict(anchors or {})
    links: Counter[tuple[Key, Key]] = Counter()
    direction = -1 if maximising else 1
    for start in starts:
        current = climb(start)
        current_score = scores.setdefault(current, score(current))
        for _ in range(attempts):
            perturbed = perturb(current)
            for _ in range(1, perturbations_per_trial):
                perturbed = perturb(perturbed)
            following = climb(perturbed)
            if following == current:
                continue
            candidate = score(following)
            if neutral is not None and candidate == current_score:
                neutral[current, following] += 1
            if direction * candidate < direction * current_score:
                links[current, following] += 1
                scores[following] = candidate
                current, current_score = following, candidate
    return scores, links


@lru_cache(maxsize=8)
def sample_reference(matrix: bytes, size: int, target: float | None, settings: TSPReferenceConfig = DEFAULT_TSP_REFERENCE) -> LonReference:
    landscape = TourLandscape(np.frombuffer(matrix, dtype=np.float64).reshape(size, size))
    rng = np.random.default_rng(settings.seed)

    def starting_tours() -> Iterable[tuple[int, ...]]:
        for index in range(max(settings.random_starts, settings.nearest_neighbor_starts)):
            if index < settings.random_starts:
                yield canonical(tuple(map(int, rng.permutation(size))))
            if index < settings.nearest_neighbor_starts:
                yield landscape.nearest_neighbor(int(rng.integers(size)))

    neutral: Counter[tuple[tuple[int, ...], tuple[int, ...]]] = Counter()
    scores, links = ils_transitions(
        starting_tours(),
        lambda tour: landscape.perturb(tour, rng),
        landscape.climb,
        landscape.score,
        settings.trials_per_start,
        perturbations_per_trial=settings.perturbations_per_trial,
        neutral=neutral,
    )
    method = (
        f"{landscape.escape_method} · {settings.random_starts} random and {settings.nearest_neighbor_starts} nearest-neighbor starts"
        f" · {settings.trials_per_start} trials per start"
    )
    batches = [
        LonReferenceBatch(starting_region=region, starts=count, trials_per_start=settings.trials_per_start)
        for region, count in (("Random tours", settings.random_starts), ("Nearest-neighbor tours", settings.nearest_neighbor_starts))
        if count
    ]
    return assemble_reference(
        scores,
        links,
        tour_id,
        method + settings.method_suffix(),
        target,
        neutral=neutral,
        sampling_plan=LonReferenceSampling(
            seed=settings.seed, perturbations_per_trial=settings.perturbations_per_trial, batches=batches, local_search_timing="after_trial"
        ),
    )


def assemble_reference[Key: (str, tuple[int, ...])](
    scores: dict[Key, float],
    links: Counter[tuple[Key, Key]],
    identify: Callable[[Key], str],
    method: str,
    target: float | None,
    *,
    observed: bool = False,
    neutral: Counter[tuple[Key, Key]] | None = None,
    sampling_plan: LonReferenceSampling | None = None,
) -> LonReference:
    tours = sorted(scores)
    indices = {tour: i for i, tour in enumerate(tours)}
    pairs = sorted(links)
    coords = spring_layout(len(tours), [(indices[a], indices[b]) for a, b in pairs])
    incoming: Counter = Counter()
    outgoing = set()
    predecessors = defaultdict(list)
    for a, b in pairs:
        incoming[b] += links[a, b]
        outgoing.add(a)
        predecessors[b].append(a)
    funnel = {tour for tour in tours if scores[tour] == target}
    pending = list(funnel)
    while pending:
        for source in predecessors[pending.pop()]:
            if source not in funnel:
                funnel.add(source)
                pending.append(source)
    nodes = []
    for (x, y), tour in zip(coords, tours, strict=True):
        value = scores[tour]
        if value == target:
            category = "global"
        elif observed:
            category = "observed" if tour in outgoing else "observed_sink"
        elif tour in funnel:
            category = "global_funnel"
        elif target is None:
            category = "sampled" if tour in outgoing else "sampled_sink"
        elif tour in outgoing and not funnel:
            category = "sampled"
        else:
            category = "suboptimal_funnel" if tour in outgoing else "suboptimal_sink"
        nodes.append(LonNode(id=identify(tour), fitness=value, x=x, y=y, strength=incoming[tour], category=category))
    return LonReference(
        method=method,
        nodes=nodes,
        edges=[(identify(a), identify(b), links[a, b]) for a, b in pairs],
        neutral_edges=None
        if neutral is None
        else [(identify(a), identify(b), weight) for (a, b), weight in sorted(neutral.items()) if a in scores and b in scores],
        sampling_plan=sampling_plan,
    )
