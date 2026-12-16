import json
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from functools import cache, lru_cache
from hashlib import sha1
from importlib.resources import files
from math import isclose, isfinite
from typing import Any

import numpy as np

from ...models import (
    ExplainabilityAnalysisUnavailable,
    IslandBasin,
    IslandDepth,
    IslandPaths,
    LonAnalysis,
    PathMigration,
    ReferenceLon,
    ReferenceOptimum,
)
from ...records import Evaluation, RunMeta
from ..migration_outcomes import leader_responses
from .gp import gp_problem
from .problems import Problem, box_problem, knapsack_problem, rastrigin_problem
from .tour import tour_problem

# Reference sampling, one reference per instance: failed kicks in a row that end a chain, and a kick cap per chain.
PATIENCE = 50
MAX_KICKS = 3000
# Logged rows re-scored against a bundled instance before trusting it for a run.
CHECKED_ROWS = 8

MISMATCH = "the logged scores don't match the problem instance, so its landscape can't be trusted for this run"

# The runner names each instance's local search in its landscape snapshot.
PROBLEMS: dict[str, Callable[[dict], Problem | None]] = {
    "symmetric-2-opt": tour_problem,
    "separable-rastrigin": rastrigin_problem,
    "penalised-knapsack-exchange-v1": knapsack_problem,
    "coordinate-mesh-v1": box_problem,
    "symbolic-root-edit-v1": gp_problem,
}


def _better(maximising: bool) -> Callable[[float, float], bool]:
    return (lambda a, b: a > b) if maximising else (lambda a, b: a < b)


def _is_target(score: float, target: float | None) -> bool:
    return target is not None and isclose(score, target, rel_tol=0, abs_tol=1e-9)


def _short_id(problem: Problem, point: Any) -> str:
    return sha1(problem.identify(point).encode()).hexdigest()[:12]


@lru_cache(maxsize=8)
def _problem(snapshot_key: str) -> Problem | None:
    snapshot = json.loads(snapshot_key)
    build = PROBLEMS.get(snapshot.get("neighborhood"))
    return build(snapshot) if build else None


@cache
def _catalogue() -> list[dict[str, Any]]:
    return json.loads(files("archipelago").joinpath("data", "reference_instances.json").read_text(encoding="utf-8"))


# Runs from before the runner logged landscape snapshots used stock instances, which the bundled catalogue holds.
def _catalogue_entry(meta: RunMeta) -> dict[str, Any] | None:
    params, algorithm = meta.reference_benchmark_params, meta.reference_algorithm_params
    if params is None:
        return None
    for entry in _catalogue():
        if entry["benchmark"] != meta.benchmark:
            continue
        asset = entry.get("instance_sha256")
        if asset is None:
            matches = meta.instance is None and params == entry["params"]
        else:
            # A file-backed instance is named by its hash, so its local path may differ.
            fixed = {key: value for key, value in entry["params"].items() if key not in {"instance_file", "csv_path"}}
            matches = meta.instance == asset and not params.keys() - entry["params"].keys() and all(params.get(k) == v for k, v in fixed.items())
        if not matches:
            continue
        if "grammar" in entry and (algorithm.get("function_set") != entry["grammar"] or algorithm.get("max_depth") != entry["max_depth"]):
            continue
        return entry
    return None


def _finite(value: object) -> float | None:
    return float(value) if type(value) in (int, float) and isfinite(value) else None


# The benchmark's best possible value: the runner reports most, and stock TSP instances carry theirs in the catalogue.
def known_optimum(meta: RunMeta) -> float | None:
    if (value := _finite(meta.known_optimum)) is not None:
        return value
    entry = None if meta.landscape else _catalogue_entry(meta)
    return _finite(entry.get("target")) if entry else None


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
def _reference(snapshot_key: str, target: float | None) -> ReferenceLon:
    problem = _problem(snapshot_key)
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
        method=f"{problem.method} · {problem.starts} starts · a chain stops after {PATIENCE} failed kicks in a row (cap {MAX_KICKS})",
        patience=PATIENCE,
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


# The run's problem, the key of its instance and its known optimum, or why there is no landscape.
def _resolve(meta: RunMeta, rows: list[Evaluation]) -> tuple[Problem, str, float | None] | str:
    snapshot, target = meta.landscape, meta.known_optimum
    if not snapshot and (entry := _catalogue_entry(meta)) is not None:
        snapshot, target = entry["snapshot"], entry.get("target", target)
    if not snapshot:
        return "the runner doesn't log this problem's instance, and it isn't one of the bundled stock instances"
    if snapshot.get("neighborhood") not in PROBLEMS:
        return "there's no local search for this problem yet"
    if snapshot.get("function") == "sphere":
        return "the sphere is a single bowl, so its landscape is one optimum that every island ends in"
    snapshot_key = json.dumps(snapshot, sort_keys=True, separators=(",", ":"), allow_nan=False)
    problem = _problem(snapshot_key)
    if problem is None or problem.maximising != bool(meta.maximising):
        return MISMATCH
    if not rows or any(problem.locate(row) is None for row in rows[:CHECKED_ROWS]):
        return MISMATCH
    return problem, snapshot_key, _finite(target)


# The landscape view of a run: a reference LON of its problem, and the basins its island leaders sat in.
def build_lon(meta: RunMeta, evaluations: Iterable[Evaluation], pairs: Iterable[tuple[str, str]]) -> LonAnalysis | ExplainabilityAnalysisUnavailable:
    rows = sorted((row for row in evaluations if isfinite(row.fitness)), key=lambda row: (row.island_id, row.eval_index, row.seq))
    pairs = tuple(dict.fromkeys(pairs))
    resolved = _resolve(meta, rows)
    if isinstance(resolved, str):
        return ExplainabilityAnalysisUnavailable(detail=f"LON analysis unavailable: {resolved}")
    problem, snapshot_key, target = resolved
    reference = _reference(snapshot_key, target)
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
    return LonAnalysis(problem=problem.name, target=target, reference=reference, paths=paths, depths=depths)
