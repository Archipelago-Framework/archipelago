from typing import Annotated, Literal

from pydantic import BaseModel, Field

from .config import AttractorConfig

# Facts are what the logs record or what is counted from them; analyses are inferred, and each is ready or unavailable.
# Tables that grow with the run are columnar: row i is position i in every list.


# --- run ---


class RunInfo(BaseModel):
    run_id: str
    algorithm: str
    benchmark: str
    migration_topology: str | None
    islands: list[int]
    maximising: bool
    budget_per_island: int | None = None
    stagnation_generations: int | None = None
    known_optimum: float | None = None
    best_island: int | None = None


# --- islands ---


# The first of the island's usable evaluations (by eval_index) to reach its best fitness.
# evaluations is the island's count at the end of that generation, when the runner logged it.
class IslandBest(BaseModel):
    fitness: float
    individual_id: str
    generation: int
    evaluations: int | None


# From the island_end event; reason is the runner's TerminationReason, e.g. stagnation or max_evaluations.
class IslandEnd(BaseModel):
    reason: str
    generations: int
    evaluations: int
    since_improvement: int | None = None


# best is None for an island with no usable evaluation, end is None for one that logged no island_end (it crashed).
class Island(BaseModel):
    island: int
    best: IslandBest | None
    end: IslandEnd | None


# --- history ---


# The runner's generation_end statistics, one row per (island, generation), sorted by both. Empty for logs without them.
class History(BaseModel):
    island: list[int]
    generation: list[int]
    # Cumulative, at the end of the generation.
    evaluations: list[int | None]
    best: list[float | None]
    best_so_far: list[float | None]
    mean: list[float | None]
    std: list[float | None]
    diversity: list[float | None]
    diversity_sample_size: list[int | None]
    # The runner's definition, which depends on the genome representation.
    diversity_metric: str | None


# --- migration ---


# Counted from the migration events over the whole run.
class MigrationRoute(BaseModel):
    source: int
    target: int
    migrants: int


# One row per migration that brought migrants, sorted by (generation, source, target).
# generation is the target's generation at arrival, source_generation the source's when it sent them.
class Deliveries(BaseModel):
    generation: list[int]
    source: list[int]
    target: list[int]
    migrants: list[int]
    source_generation: list[int]


class Migration(BaseModel):
    routes: list[MigrationRoute]
    deliveries: Deliveries


# --- search ---


# In id order. Ids are stable for the whole run and never reused; faded nodes leave gaps.
class Nodes(BaseModel):
    id: list[int]
    island: list[int]
    x: list[float]
    y: list[float]
    z: list[float]
    visits: list[int]
    members: list[int]
    mean_fitness: list[float | None]
    best_fitness: list[float | None]
    fitness_percentile: list[float]
    progress: list[float]
    first_eval: list[int]
    last_eval: list[int]
    islands_sharing: list[int]
    faded: list[bool]  # DenStream faded the node out but it stays if it is an island's best
    genome_hash: list[str]
    weight: list[float | None] | None


# Parent -> child steps within an island, between node ids; weight counts how often a step was taken.
class Edges(BaseModel):
    id: list[int]
    source: list[int]
    target: list[int]
    weight: list[int]


# Migrant origin node -> arrival node; count is how many migrants took it.
class Migrations(BaseModel):
    id: list[int]
    source: list[int]
    target: list[int]
    count: list[int]


class Graph(BaseModel):
    nodes: Nodes
    edges: Edges
    migrations: Migrations
    island_best: list[int]
    overall_best: int | None
    # Mean number of islands per occupied cluster.
    overlap: float


# Real-valued genomes and bitstrings: the share of the genomes' variance the first two or three axes keep.
class PcaLayout(BaseModel):
    method: Literal["pca"]
    variance_kept_2d: float
    variance_kept_3d: float


# Tours and GP trees: a fit to the Jaccard distances between the clusters' medoids, 2D first, then a third axis.
# Stress-1, after the best overall scale, is lower for a better fit.
# neighbours_2d is the share of each cluster's 10 nearest on the flat map that are among its 10 nearest by Jaccard distance.
# Ties at the cut-off share the places left, and it's None with 11 or fewer clusters.
class JaccardLayout(BaseModel):
    method: Literal["jaccard_mds"]
    stress_2d: float
    stress_3d: float
    neighbours_2d: float | None


class NoLayout(BaseModel):
    method: Literal["none"]


SearchLayout = Annotated[PcaLayout | JaccardLayout | NoLayout, Field(discriminator="method")]


class Counts(BaseModel):
    evaluations: int
    rows_clustered: int
    nodes: int
    faded_nodes: int | None


class Resolved(BaseModel):
    birch_threshold: float | None
    denstream_epsilon: float | None
    denstream_half_life: float | None
    lsh_bucket_width: float | None


# diagnostics doesn't repeat the distances in resolved.
class Pipeline(BaseModel):
    stages: list[str]
    counts: Counts
    resolved: Resolved
    diagnostics: dict[str, dict[str, float | int | str | bool | list[float] | None]]
    elapsed_seconds: float


class Search(BaseModel):
    graph: Graph
    layout: SearchLayout
    pipeline: Pipeline


# --- analyses ---


class Unavailable(BaseModel):
    status: Literal["unavailable"] = "unavailable"
    detail: str


# Where the run first had made a share of its improvement along one axis, and which island got there.
# x is a generation or that generation's evaluation count, and fitness the island's best-so-far there.
class ConvergencePoint(BaseModel):
    island: int
    x: int
    fitness: float
    # Share of all islands' search along this axis that came after x.
    after: float


class ConvergenceLevel(BaseModel):
    share: float
    generation: ConvergencePoint
    evaluations: ConvergencePoint | None


# From the best starting value to the final best, in orders of magnitude (log) when minimising with every value above 0, otherwise in fitness.
class Convergence(BaseModel):
    status: Literal["ready"] = "ready"
    scale: Literal["log", "linear"]
    start_fitness: float
    final_fitness: float
    # One per share in CONVERGENCE_SHARES, in that order; empty when the best never moved.
    levels: list[ConvergenceLevel]


# Whole run. mmd2 is how different two islands' populations are (0 = identical); p is a generation-swap test, small meaning a real difference.
class DivergencePairs(BaseModel):
    a: list[int]
    b: list[int]
    mmd2: list[float]
    p: list[float]


# Each window of generations has its own distance scale.
class DivergenceWindows(BaseModel):
    from_generation: list[int]
    typical_distance: list[float]


# One row per (window, island pair) with both islands present; window indexes into windows.
class DivergenceWindowPairs(BaseModel):
    window: list[int]
    a: list[int]
    b: list[int]
    mmd2: list[float]


# MMD between the islands' genomes, via random Fourier features.
class Divergence(BaseModel):
    status: Literal["ready"] = "ready"
    # The typical distance between two genomes in the run, the scale MMD measures against.
    typical_distance: float | None
    pairs: DivergencePairs
    windows: DivergenceWindows
    window_pairs: DivergenceWindowPairs


# A Shapley player: an island id, or a (source island, target island) migration route.
type Player = int | tuple[int, int]


class ShapleyPlayer(BaseModel):
    player: Player
    # Shapley value: the player's share of full_value - empty_value, in fitness-improvement units.
    value: float
    # None when the game is exact.
    standard_error: float | None


class ShapleyCoalition(BaseModel):
    players: list[Player]
    # Best improvement reachable through lineages that stay entirely within these players.
    value: float


# One player joining a coalition in an example order: the coalition's value before and after.
class ShapleyStep(BaseModel):
    player: Player
    before: float
    after: float


class ShapleyGame(BaseModel):
    # Value of the empty coalition: improvement reachable without any of the players.
    empty_value: float
    # Value of the coalition of all players. The players' Shapley values add up to full_value - empty_value.
    full_value: float
    # None when the game is exact, otherwise the number of player orders sampled.
    sampled_orders: int | None
    players: list[ShapleyPlayer]  # Highest value first
    # Every coalition when the game is exact; empty when sampled.
    coalitions: list[ShapleyCoalition]
    # A few example player orders, adding one player at a time.
    orders: list[list[ShapleyStep]]


class LineageCoverage(BaseModel):
    evaluations: int
    # Evaluations whose whole ancestry is logged; only these count towards the games.
    supported: int


# The run's improvement over its best founder, split between islands and, separately, between migration routes.
# The two games have different empty values, so their Shapley values must not be added together.
class Attribution(BaseModel):
    status: Literal["ready"] = "ready"
    # Gains in orders of magnitude (log) or in fitness
    scale: Literal["log", "linear"]
    baseline_fitness: float
    observed_best_fitness: float
    supported_best_fitness: float
    coverage: LineageCoverage
    warnings: list[str]
    islands: ShapleyGame
    routes: ShapleyGame


class LineageShare(BaseModel):
    island: int
    share: float


# Ancestry share that sat on `source` at column `step` and on `target` at column step + 1, split by founder island.
class LineageFlow(BaseModel):
    step: int
    source: int
    target: int
    founder: int
    share: float


type LineageMoment = Literal["founder", "migration", "improvement", "best"]


# One individual on the best's dominant lineage, with the share of the best that passed through it.
# others is what its other parents passed on of the best, by their island.
class LineageStep(BaseModel):
    individual_id: str
    island: int
    generation: int
    fitness: float
    operator: str | None
    share: float
    others: list[LineageShare]
    # Its founder, every move between islands, the steps that improved most on the step before, and the best.
    moments: list[LineageMoment]


class BestLineage(BaseModel):
    status: Literal["ready"] = "ready"
    island: int
    # Evaluations in the best's ancestry, the best included.
    ancestry_size: int
    # Sorted by share, largest first; the shares sum to one.
    founders: list[LineageShare]
    # The generations the flows are sampled at, from 0 to the best's generation.
    columns: list[int]
    flows: list[LineageFlow]
    # Migrants in the best's ancestry.
    migration_count: int
    # Foreign shares of the other individuals the best's island evaluated in the best's generation, ascending.
    cohort_foreign_shares: list[float]
    # Their exact average, taken before the shares are thinned; None when the best had no generation-mates.
    cohort_mean: float | None
    # From a founder to the best, each step the parent that carries the most of the one after it.
    dominant_lineage: list[LineageStep]


type IslandLineage = Annotated[BestLineage | Unavailable, Field(discriminator="status")]


class Lineage(BaseModel):
    status: Literal["ready"] = "ready"
    islands: dict[int, IslandLineage]


# A best-so-far interval on one island that lasted at least min_stall_evaluations.
# Evaluation counts are one-based and a censored episode ends at the island's last observation.
# Consecutive episodes on an island are its transitions: the gap is the difference of their start_evals,
# and the improvements skipped between them the difference of their improvement_ordinals minus one.
class AttractorEpisode(BaseModel):
    id: str
    island: int
    improvement_ordinal: int
    incumbent_id: str
    incumbent_genome_hash: str
    incumbent_fitness: float
    # None when the incumbent's genome gave no usable location.
    node_id: str | None
    start_eval: int
    end_eval: int
    gap_evaluations: int
    start_generation: int
    end_generation: int
    status: Literal["completed", "censored"]
    escape_id: str | None = None
    escape_fitness: float | None = None
    termination_reason: str | None = None


# A location stalls were found at, represented by the first stall found there; min and max are over its stalls' fitness.
class AttractorNode(BaseModel):
    id: str
    representative_episode_id: str
    representative_location: list[float] | list[int] | str
    x: float
    y: float
    representative_fitness: float
    min_fitness: float
    max_fitness: float


# Transitions between two located nodes on one island, with their establishment gaps.
class AttractorEdge(BaseModel):
    id: str
    island: int
    source: str
    target: str
    transition_count: int
    establishment_gap_min: int
    establishment_gap_median: float
    establishment_gap_max: int


class AttractorAxes(BaseModel):
    x_axis: str
    y_axis: str
    original_dimension: int | None
    normalisation: Literal["benchmark-bounds", "raw-units", "feature-adapter", "none"]


# Problems of one or two dimensions, drawn in their own coordinates.
class OriginalAttractorLayout(AttractorAxes):
    method: Literal["original"]


# variance_kept is None when every location is the same, so there was nothing to fit.
class PcaAttractorLayout(AttractorAxes):
    method: Literal["pca"]
    variance_kept: float | None


# Tours and GP trees: a 2D Jaccard MDS fit, with the same figures as the search map's flat view.
class JaccardAttractorLayout(AttractorAxes):
    method: Literal["jaccard_mds"]
    stress: float
    neighbours: float | None


# Continuous problems whose dimension isn't known, so the locations can't be placed.
class NoAttractorLayout(AttractorAxes):
    method: Literal["none"]


AttractorLayout = Annotated[OriginalAttractorLayout | PcaAttractorLayout | JaccardAttractorLayout | NoAttractorLayout, Field(discriminator="method")]


class AttractorIslandIssue(BaseModel):
    island: int
    reason: str


class AttractorCoverage(BaseModel):
    included_islands: list[int]
    excluded_islands: list[AttractorIslandIssue]
    tail_warnings: list[AttractorIslandIssue]
    unlocated_episodes: int
    complete: bool


class Attractors(BaseModel):
    status: Literal["ready"] = "ready"
    settings: AttractorConfig
    layout: AttractorLayout
    coverage: AttractorCoverage
    nodes: list[AttractorNode]
    episodes: list[AttractorEpisode]
    edges: list[AttractorEdge]


class ReferenceOptimum(BaseModel):
    id: str
    fitness: float
    x: float
    y: float
    # How many sampling chains stood at this optimum.
    reached: int
    kind: Literal["global", "sink", "optimum"]
    # The sink reached by following the most-used exit from each optimum on the way down.
    funnel: str


# A monotonic ILS sample of the problem: `starts` chains, each stopping after `patience` failed kicks in a row or at `kick_cap` kicks.
class ReferenceLon(BaseModel):
    method: str
    starts: int
    patience: int
    kick_cap: int
    # Chains stopped by the kick cap before the patience ran out.
    capped: int
    optima: list[ReferenceOptimum]
    edges: list[tuple[str, str, int]]
    funnels: int


class IslandBasin(BaseModel):
    id: str
    fitness: float
    x: float
    y: float
    # The island that led from this basin for the most generations.
    island: int
    islands: list[int]
    generations: int
    is_global: bool


# A migrant whose genes reached the receiving island's leader within the leader window while its basin changed.
class PathMigration(BaseModel):
    source: str
    target: str
    source_island: int
    target_island: int
    generation: int
    improved: bool


class IslandPaths(BaseModel):
    basins: list[IslandBasin]
    edges: list[tuple[str, str, int]]
    migrations: list[PathMigration]


class IslandDepth(BaseModel):
    island: int
    fitness: float
    # How many funnel bottoms (sinks and the global optimum) this island's deepest basin is better than.
    deeper_than: int


# The Optima view of a run: a reference LON of its problem, and the basins its island leaders sat in.
class Optima(BaseModel):
    status: Literal["ready"] = "ready"
    problem: str
    target: float | None
    reference: ReferenceLon
    paths: IslandPaths
    depths: list[IslandDepth]


type UnknownReason = Literal["no_window", "several_deliveries", "another_migration", "no_leader", "no_lineage"]


# One row per migrant, sorted by (generation, target, source).
class MigrationOutcomes(BaseModel):
    status: Literal["ready"] = "ready"
    generation: list[int]
    source: list[int]
    target: list[int]
    migrant: list[float]
    # The receiving population's leader just before the delivery, or the island's best so far when the runner didn't log it.
    baseline: list[float | None]
    baseline_kind: list[Literal["leader", "best_so_far"]]
    # The best score among the migrant's descendants on the receiving island until the next delivery there.
    descendant_before_next: list[float | None]
    # Whether the island's leader a few generations later descends from the migrant; None when that can't be settled.
    reached_leader: list[bool | None]
    unknown_reason: list[UnknownReason | None]
    leader_after: list[float | None]


class Analyses(BaseModel):
    convergence: Annotated[Convergence | Unavailable, Field(discriminator="status")]
    divergence: Annotated[Divergence | Unavailable, Field(discriminator="status")]
    attribution: Annotated[Attribution | Unavailable, Field(discriminator="status")]
    lineage: Annotated[Lineage | Unavailable, Field(discriminator="status")]
    attractors: Annotated[Attractors | Unavailable, Field(discriminator="status")]
    optima: Annotated[Optima | Unavailable, Field(discriminator="status")]
    migration_outcomes: Annotated[MigrationOutcomes | Unavailable, Field(discriminator="status")]


# --- issues ---


class Issues(BaseModel):
    malformed_rows: int
    warnings: list[str]


class Result(BaseModel):
    run: RunInfo
    # One per island in run.islands.
    islands: list[Island]
    history: History
    migration: Migration
    search: Search
    analyses: Analyses
    issues: Issues


# --- streaming updates: what changed since the previous one, under Result's keys ---


# Live nodes already sent whose stats changed (exact comparison).
class NodeChanges(BaseModel):
    id: list[int]
    x: list[float]
    y: list[float]
    z: list[float]
    visits: list[int]
    members: list[int]
    mean_fitness: list[float | None]
    best_fitness: list[float | None]
    progress: list[float]
    first_eval: list[int]
    last_eval: list[int]
    islands_sharing: list[int]
    faded: list[bool]


# Every rank drifts as rows arrive, so a percentile is sent only when it moved by more than DRIFT_TOLERANCE.
class PercentileChanges(BaseModel):
    id: list[int]
    fitness_percentile: list[float]


# DenStream weights that moved by more than WEIGHT_TOLERANCE (relative); they decay every tick.
class WeightChanges(BaseModel):
    id: list[int]
    weight: list[float]


# Every already-sent live node's position, after the layout was refitted.
class Positions(BaseModel):
    id: list[int]
    x: list[float]
    y: list[float]
    z: list[float]


class EdgeChanges(BaseModel):
    id: list[int]
    weight: list[int]


class MigrationChanges(BaseModel):
    id: list[int]
    count: list[int]


# Apply in field order: add new_nodes, then overwrite updated_nodes, percentiles, weights and positions.
# Removed nodes take every edge and migration touching them before new ones are added and updated.
class GraphDelta(BaseModel):
    new_nodes: Nodes
    updated_nodes: NodeChanges
    percentiles: PercentileChanges
    weights: WeightChanges | None
    removed_nodes: list[int]
    positions: Positions | None
    new_edges: Edges
    edge_updates: EdgeChanges
    new_migrations: Migrations
    migration_updates: MigrationChanges
    island_best: list[int]
    overall_best: int | None
    overlap: float


# layout is sent with each refit of the layout (warm-up and every checkpoint), with positions in graph.positions.
class SearchDelta(BaseModel):
    graph: GraphDelta
    layout: SearchLayout | None
    pipeline: Pipeline


# Every route's migrants so far.
class MigrationDelta(BaseModel):
    routes: list[MigrationRoute]


class Update(BaseModel):
    status: Literal["warming_up", "live"]
    maximising: bool | None  # None while warming up
    run: RunInfo | None
    islands: list[Island]
    history: History
    search: SearchDelta
    migration: MigrationDelta
    issues: Issues
