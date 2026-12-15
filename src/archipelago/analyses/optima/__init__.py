import json
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from functools import cache, lru_cache
from hashlib import sha1
from math import isclose, isfinite
from typing import Any

import numpy as np

from ...models import (
    IslandBasin,
    IslandDepth,
    IslandPaths,
    Optima,
    PathMigration,
    ReferenceLon,
    ReferenceOptimum,
    Unavailable,
)
from ...records import Evaluation, RunMeta
from ..migration_outcomes import leader_responses
from .gp import gp_problem
from .problems import Problem, box_problem, knapsack_problem, rastrigin_problem
from .tour import tour_problem

# Reference sampling, one reference per instance: failed kicks in a row that end a chain, and a kick cap per chain.
PATIENCE = 50
MAX_KICKS = 3000
# Logged rows re-scored against the logged instance before trusting it for a run.
CHECKED_ROWS = 8

MISMATCH = "The logged scores don't match the problem instance, so its optima network can't be trusted for this run."
UNUSABLE = "The run's logged problem is incomplete or outside what the local search handles, so there's no optima network to build."


class Unusable(Exception):
    pass


def _better(maximising: bool) -> Callable[[float, float], bool]:
    return (lambda a, b: a > b) if maximising else (lambda a, b: a < b)


def _is_target(score: float, target: float | None) -> bool:
    return target is not None and isclose(score, target, rel_tol=0, abs_tol=1e-9)


def _short_id(problem: Problem, point: Any) -> str:
    return sha1(problem.identify(point).encode()).hexdigest()[:12]


# The local search for a logged problem, built from the fields the runner logs for its type.
@lru_cache(maxsize=8)
def _problem(problem_key: str) -> Problem | None:
    problem = json.loads(problem_key)
    match problem.get("type"):
        case "tsp":
            return tour_problem(problem)
        case "knapsack":
            return knapsack_problem(problem)
        case "symbolic-regression":
            return gp_problem(problem)
        case "function":
            function = problem["function"]
            if function == "sphere":
                raise Unusable("The sphere is a single bowl, so its optima network is one optimum that every island ends in.")
            if "rotation" in problem:
                raise Unusable("The run's function is rotated, which couples its axes, and there's no local search for that yet.")
            if function == "rastrigin":
                return rastrigin_problem({"shift": [0.0] * len(problem["lower"]), **problem})
            if function in ("schwefel", "ackley") and "shift" not in problem:
                return box_problem(problem)
    raise Unusable("There's no local search for this problem yet.")


def _finite(value: object) -> float | None:
    return float(value) if type(value) in (int, float) and isfinite(value) else None


def known_optimum(meta: RunMeta) -> float | None:
    return _finite(meta.known_optimum)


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


# Monotonic ILS: a chain keeps a kick only when it climbs to a strictly better optimum, and stops after PATIENCE failed kicks in a row.
# So its last optimum is one the search could not escape, not where a budget ran out.
@lru_cache(maxsize=8)
def _reference(problem_key: str, target: float | None) -> ReferenceLon:
    problem = _problem(problem_key)
    assert problem is not None
    better = _better(problem.maximising)
    rng = np.random.default_rng(0)
    scores: dict[Any, float] = {}
    reached: Counter[Any] = Counter()
    links: Counter[tuple[Any, Any]] = Counter()
    capped = 0
    for chain in range(problem.starts):
        current = problem.climb(problem.start(rng, chain))
        scores.setdefault(current, problem.score(current))
        reached[current] += 1
        failures = kicks = 0
        while failures < PATIENCE and kicks < MAX_KICKS:
            kicks += 1
            following = problem.climb(problem.perturb(current, rng))
            if following != current:
                score = scores[following] if following in scores else problem.score(following)
                if better(score, scores[current]):
                    scores[following] = score
                    links[current, following] += 1
                    reached[following] += 1
                    current, failures = following, 0
                    continue
            failures += 1
        capped += failures < PATIENCE

    strongest: dict[Any, Any] = {}
    for (source, destination), _ in sorted(links.items(), key=lambda item: -item[1]):
        strongest.setdefault(source, destination)

    @cache
    def funnel(node: Any) -> Any:
        return node if node not in strongest else funnel(strongest[node])

    nodes = sorted(scores, key=lambda node: (-scores[node] if problem.maximising else scores[node], problem.identify(node)))
    index = {node: i for i, node in enumerate(nodes)}
    coords = spring_layout(len(nodes), [(index[a], index[b]) for a, b in links])
    ids = {node: _short_id(problem, node) for node in nodes}
    return ReferenceLon(
        method=problem.method,
        starts=problem.starts,
        patience=PATIENCE,
        kick_cap=MAX_KICKS,
        capped=capped,
        optima=[
            ReferenceOptimum(
                id=ids[node],
                fitness=scores[node],
                x=round(float(x), 4),
                y=round(float(y), 4),
                reached=reached[node],
                kind="global" if _is_target(scores[node], target) else "optimum" if node in strongest else "sink",
                funnel=ids[funnel(node)],
            )
            for node, (x, y) in zip(nodes, coords, strict=True)
        ],
        edges=[(ids[a], ids[b], weight) for (a, b), weight in sorted(links.items(), key=lambda item: (index[item[0][0]], index[item[0][1]]))],
        funnels=sum(node not in strongest for node in nodes),
    )


# The run's problem, the key of its instance and its known optimum, or why there is no optima network.
def _resolve(meta: RunMeta, rows: list[Evaluation]) -> tuple[Problem, str, float | None] | str:
    if not meta.problem:
        return "The run's logs don't define its problem, so there's no optima network to build."
    try:
        problem_key = json.dumps(meta.problem, sort_keys=True, separators=(",", ":"), allow_nan=False)
        problem = _problem(problem_key)
    except Unusable as reason:
        return str(reason)
    except (KeyError, TypeError, ValueError):
        return UNUSABLE
    if problem is None:
        return UNUSABLE
    if problem.maximising != bool(meta.maximising):
        return MISMATCH
    if not rows or any(problem.locate(row) is None for row in rows[:CHECKED_ROWS]):
        return MISMATCH
    return problem, problem_key, known_optimum(meta)


# The Optima view of a run: a reference LON of its problem, and the basins its island leaders sat in.
def build_optima(meta: RunMeta, evaluations: Iterable[Evaluation], pairs: Iterable[tuple[str, str]]) -> Optima | Unavailable:
    rows = sorted((row for row in evaluations if isfinite(row.fitness)), key=lambda row: (row.island_id, row.eval_index, row.seq))
    pairs = tuple(dict.fromkeys(pairs))
    resolved = _resolve(meta, rows)
    if isinstance(resolved, str):
        return Unavailable(detail=resolved)
    problem, problem_key, target = resolved
    reference = _reference(problem_key, target)
    better = _better(problem.maximising)
    by_id = {row.individual_id: row for row in rows}

    located: dict[str, Any | None] = {}
    scores: dict[str, float] = {}

    def node_of(row: Evaluation) -> str | None:
        if row.individual_id not in located:
            located[row.individual_id] = problem.locate(row)
        point = located[row.individual_id]
        if point is None:
            return None
        node = _short_id(problem, point)
        scores.setdefault(node, problem.score(point))
        return node

    # Generations each island led from a basin.
    led: dict[str, Counter[int]] = defaultdict(Counter)
    moves: Counter[tuple[str, str]] = Counter()
    deepest: dict[int, str] = {}
    previous: dict[int, tuple[int, str]] = {}
    for (island, generation), (leader, _) in sorted(meta.generation_leaders.items()):
        row = by_id.get(leader)
        if row is None or row.island_id != island or (node := node_of(row)) is None:
            continue
        led[node][island] += 1
        last = previous.get(island)
        if last is not None and last[0] == generation - 1 and last[1] != node:
            moves[last[1], node] += 1
        previous[island] = generation, node
        if island not in deepest or better(scores[node], scores[deepest[island]]):
            deepest[island] = node

    sources = {arrival: source for source, arrival in pairs}
    migrations: list[PathMigration] = []
    for arrival, response in leader_responses(meta, rows, pairs).items():
        if not response.reached or response.before is None or response.after is None:
            continue
        before, after, source = node_of(response.before), node_of(response.after), by_id.get(sources[arrival])
        if before is None or after is None or before == after or source is None:
            continue
        target_island = by_id[arrival].island_id
        for node in (before, after):
            # A basin seen only around a migration gets the receiving island and no generations led.
            led[node][target_island] += 0
        migrations.append(
            PathMigration(
                source=before,
                target=after,
                source_island=source.island_id,
                target_island=target_island,
                generation=by_id[arrival].generation,
                improved=better(scores[after], scores[before]),
            )
        )

    nodes = sorted(scores.keys() & led.keys(), key=lambda node: (-scores[node] if problem.maximising else scores[node], node))
    index = {node: i for i, node in enumerate(nodes)}
    coords = spring_layout(len(nodes), [(index[a], index[b]) for a, b in [*moves, *((m.source, m.target) for m in migrations)]])
    paths = IslandPaths(
        basins=[
            IslandBasin(
                id=node,
                fitness=scores[node],
                x=round(float(x), 4),
                y=round(float(y), 4),
                island=led[node].most_common(1)[0][0],
                islands=sorted(led[node]),
                generations=sum(led[node].values()),
                is_global=_is_target(scores[node], target),
            )
            for node, (x, y) in zip(nodes, coords, strict=True)
        ],
        edges=[(a, b, weight) for (a, b), weight in sorted(moves.items(), key=lambda item: (index[item[0][0]], index[item[0][1]]))],
        migrations=sorted(migrations, key=lambda m: (m.generation, m.target_island, m.source_island)),
    )
    bottoms = [optimum.fitness for optimum in reference.optima if optimum.kind != "optimum"]
    depths = [
        IslandDepth(
            island=island,
            fitness=scores[node],
            deeper_than=sum(better(scores[node], score) for score in bottoms),
        )
        for island, node in sorted(deepest.items())
    ]
    return Optima(problem=problem.name, target=target, reference=reference, paths=paths, depths=depths)
