from typing import Annotated, Literal

from pydantic import BaseModel, Field

from .config import AttractorConfig

# The graph models hold tens of thousands of list elements. They are built with
# model_construct() from lists that are already clean, so pydantic never re-validates them.


# Columnar node table: node i is position i in every list, in id order. Ids are stable for
# the whole run and never reused; faded nodes leave gaps.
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
    in_degree: list[int]
    out_degree: list[int]
    islands_sharing: list[int]
    island_best: list[bool]
    overall_best: list[bool]
    faded: list[bool]  # DenStream faded the node out but it stays if it is an island's best
    migration_endpoint: list[bool]
    genome_hash: list[str]
    weight: list[float | None] | None


# Parent -> child lineage within an island; weight = how many times the step was taken.
# source and target are node ids.
class Edges(BaseModel):
    id: list[int]
    source: list[int]
    target: list[int]
    weight: list[int]


# Migrant origin node -> arrival node; count = migrants that took this route.
# source and target are node ids.
class Migrations(BaseModel):
    id: list[int]
    source: list[int]
    target: list[int]
    count: list[int]


class Graph(BaseModel):
    nodes: Nodes
    edges: Edges
    migrations: Migrations
    # Mean number of islands per occupied cluster.
    overlap: float


class RunInfo(BaseModel):
    run_id: str
    algorithm: str
    benchmark: str
    migration_topology: str | None
    islands: list[int]
    maximising: bool
    budget_per_island: int | None = None
    stagnation_generations: int | None = None
    # The benchmark's best possible value, from the runner or the stock-instance catalogue; None when the problem has none.
    known_optimum: float | None = None


class LayoutInfo(BaseModel):
    method: Literal["pca", "mds", "none"]
    variance_kept_2d: float
    variance_kept_3d: float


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


class ClusteringInfo(BaseModel):
    stages: list[str]
    counts: Counts
    resolved: Resolved
    diagnostics: dict[str, dict[str, float | int | str | bool | list[float] | None]]
    elapsed_seconds: float


# One entry per island pair over the whole run. mmd2: how different the two populations are
# (0 = identical); p: generation-swap test, small = a real difference.
class SeparationPairs(BaseModel):
    a: list[int]
    b: list[int]
    mmd2: list[float]
    p: list[float]


# One entry per window of generations, each with its own distance scale.
class SeparationWindows(BaseModel):
    from_generation: list[int]
    typical_distance: list[float]


# One entry per (window, island pair) with both islands present; window indexes into windows.
class SeparationWindowPairs(BaseModel):
    window: list[int]
    a: list[int]
    b: list[int]
    mmd2: list[float]


# How separate the islands are in genome space (MMD via random Fourier features).
class Separation(BaseModel):
    method: Literal["mmd-random-fourier-features"]
    # Typical distance between two genomes in the run: the scale MMD measures against.
    typical_distance: float | None
    pairs: SeparationPairs
    windows: SeparationWindows
    window_pairs: SeparationWindowPairs


# --- explainability ---

# A Shapley player: an island id, or a (source island, destination island) migration route.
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
    # A few example player orders, each as the steps of adding one player at a time.
    orders: list[list[ShapleyStep]]


class LineageCoverage(BaseModel):
    evaluations: int
    # Evaluations whose whole ancestry is logged; only these count towards the games.
    supported: int


# The run's improvement over its best founder, split between islands and, separately, between migration routes.
# The two games have different empty values, so their Shapley values must not be added together.
class ShapleyAttribution(BaseModel):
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


class ExplainabilityAnalysisUnavailable(BaseModel):
    status: Literal["unavailable"] = "unavailable"
    detail: str


class AttractorEpisode(BaseModel):
    id: str
    island_id: int
    improvement_ordinal: int
    incumbent_id: str
    incumbent_genome_hash: str
    incumbent_fitness: float
    node_id: str | None
    location_status: Literal["located", "unavailable"]
    start_eval: int
    end_eval: int
    gap_evaluations: int
    start_generation: int
    end_generation: int
    status: Literal["completed", "censored"]
    escape_id: str | None = None
    escape_fitness: float | None = None
    termination_reason: str | None = None


class AttractorNode(BaseModel):
    id: str
    representative_episode_id: str
    representative_location: list[float] | list[int] | str
    encoding: str
    x: float
    y: float
    representative_fitness: float
    min_fitness: float
    max_fitness: float
    episode_count: int
    completed_count: int
    censored_count: int
    island_count: int


class AttractorNodeUsage(BaseModel):
    node_id: str
    island_id: int
    episode_count: int
    completed_count: int
    censored_count: int
    completed_gap_median: float | None
    max_observed_gap: int


class AttractorTransition(BaseModel):
    id: str
    island_id: int
    source_episode_id: str
    target_episode_id: str
    source_node_id: str | None
    target_node_id: str | None
    establishment_gap_evaluations: int
    skipped_improvements: int


class AttractorEdge(BaseModel):
    id: str
    island_id: int
    source_node_id: str
    target_node_id: str
    transition_ids: list[str]
    transition_count: int
    establishment_gap_min: int
    establishment_gap_median: float
    establishment_gap_max: int


class AttractorLayout(BaseModel):
    method: Literal["original", "pca", "mds", "none"]
    x_axis: str
    y_axis: str
    representation: str
    original_dimension: int | None
    feature_metric: Literal["l2", "hamming", "jaccard"] | None
    normalisation: Literal["benchmark-bounds", "raw-units", "feature-adapter", "none"]
    variance_kept: float | None
    seed: int


class AttractorIslandIssue(BaseModel):
    island_id: int
    reason: str


class AttractorCoverage(BaseModel):
    included_islands: list[int]
    excluded_islands: list[AttractorIslandIssue]
    tail_warnings: list[AttractorIslandIssue]
    unlocated_episodes: int
    complete: bool


class AttractorSummary(BaseModel):
    island_id: int | None
    island_count: int
    episode_count: int
    completed_count: int
    censored_count: int
    location_count: int
    transition_count: int
    completed_gap_median: float | None
    max_observed_gap: int | None


class AttractorAnalysis(BaseModel):
    status: Literal["ready"] = "ready"
    settings: AttractorConfig
    maximising: bool
    matching_rule: Literal["representative-linf", "exact-decoded"]
    layout: AttractorLayout
    coverage: AttractorCoverage
    summary: AttractorSummary
    island_summaries: list[AttractorSummary]
    nodes: list[AttractorNode]
    node_usage: list[AttractorNodeUsage]
    episodes: list[AttractorEpisode]
    transitions: list[AttractorTransition]
    edges: list[AttractorEdge]
    warnings: list[str]
    elapsed_seconds: float


class LineageShare(BaseModel):
    island_id: int
    share: float


# Ancestry share that sat on `source` at column `step` and on `destination` at column step + 1, split by founder island.
class LineageFlow(BaseModel):
    step: int
    source: int
    destination: int
    founder: int
    share: float


# What happened at a step of a dominant lineage worth marking.
type LineageMoment = Literal["founder", "migration", "improvement", "best"]


# One individual on the best's dominant lineage, with the share of the best that passed through it.
# others is what its other parents passed on of the best, by their island.
class LineageStep(BaseModel):
    individual_id: str
    island_id: int
    generation: int
    fitness: float
    operator: str | None
    share: float
    others: list[LineageShare]
    # Its founder, every move between islands, the steps that improved most on the step before, and the best.
    moments: list[LineageMoment]


class BestLineage(BaseModel):
    status: Literal["ready"] = "ready"
    island_id: int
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


type IslandLineage = Annotated[BestLineage | ExplainabilityAnalysisUnavailable, Field(discriminator="status")]


class LineageAttribution(BaseModel):
    status: Literal["ready"] = "ready"
    islands: dict[int, IslandLineage]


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


class ReferenceLon(BaseModel):
    method: str
    patience: int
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


# The landscape view of a run: a reference LON of its problem, and the basins its island leaders sat in.
class LonAnalysis(BaseModel):
    status: Literal["ready"] = "ready"
    problem: str
    target: float | None
    reference: ReferenceLon
    paths: IslandPaths
    depths: list[IslandDepth]


class MigrationOutcome(BaseModel):
    generation: int
    source: int
    target: int
    migrant: float
    # The receiving population's leader just before the delivery, or the island's best so far when the runner didn't log it.
    baseline: float | None
    baseline_kind: Literal["leader", "best_so_far"]
    # The best score among the migrant's descendants on the receiving island until the next delivery there.
    descendant_before_next: float | None
    # Whether the island's leader a few generations later descends from the migrant; None when that can't be settled.
    reached_leader: bool | None
    unknown_reason: Literal["no_window", "several_deliveries", "another_migration", "no_leader", "no_lineage"] | None
    leader_after: float | None


class MigrationOutcomes(BaseModel):
    status: Literal["ready"] = "ready"
    outcomes: list[MigrationOutcome]


class Explainability(BaseModel):
    shapley: Annotated[ShapleyAttribution | ExplainabilityAnalysisUnavailable, Field(discriminator="status")]
    attractors: Annotated[AttractorAnalysis | ExplainabilityAnalysisUnavailable, Field(discriminator="status")]
    lineage: Annotated[LineageAttribution | ExplainabilityAnalysisUnavailable, Field(discriminator="status")]
    lon: Annotated[LonAnalysis | ExplainabilityAnalysisUnavailable, Field(discriminator="status")]
    migration_outcomes: Annotated[MigrationOutcomes | ExplainabilityAnalysisUnavailable, Field(discriminator="status")]


# Migrants that went from one island to another, counted from the migration events.
class MigrationRoute(BaseModel):
    source: int
    destination: int
    migrants: int


class MigrationArrival(BaseModel):
    generation: int
    source: int
    destination: int
    migrants: int
    source_generation: int


# Recorded generation_end statistics; no values are inferred from clustered nodes.
class GenerationSummary(BaseModel):
    island_id: int
    generation: int
    evaluations_total: int | None = None
    best_fitness: float | None = None
    best_so_far_fitness: float | None = None
    mean_fitness: float | None = None
    std_fitness: float | None = None
    diversity: float | None = None
    # Diversity depends on the representation; retain the runner's definition and sample size.
    diversity_metric: str | None = None
    diversity_sample_size: int | None = None


# Why and when an island stopped, as its island_end event said. termination_reason is the runner's TerminationReason:
# stagnation, max_evaluations, target_fitness_reached, max_generations, time_limit, error or aborted.
class IslandEnd(BaseModel):
    island_id: int
    termination_reason: str
    generations_completed: int
    evaluations_total: int
    generations_since_improvement: int | None = None


# An island's best evaluation: its best fitness, the first of its usable evaluations to reach it (by eval_index).
class IslandBest(BaseModel):
    island_id: int
    fitness: float
    individual_id: str
    generation: int
    evaluations: int | None
    # The graph node holding the evaluation; it is kept in the graph even when DenStream faded it out.
    node: int


# Where the run first had made a share of its improvement along one axis, and which island got there.
# x is a generation or that generation's evaluations_total, and fitness the island's best-so-far there.
class ConvergencePoint(BaseModel):
    island_id: int
    x: int
    fitness: float
    # Share of all islands' search along this axis that came after x.
    after: float


class ConvergenceLevel(BaseModel):
    share: float
    generation: ConvergencePoint
    evaluations: ConvergencePoint | None


# How the run's best moved from its best starting value to its final best
# Measured in orders of magnitude (log) when minimising with every value above 0, otherwise in fitness.
class Convergence(BaseModel):
    scale: Literal["log", "linear"]
    start_fitness: float
    final_fitness: float
    # One per share in CONVERGENCE_SHARES, in that order; empty when the best never moved.
    levels: list[ConvergenceLevel]


class Result(BaseModel):
    run: RunInfo
    layout: LayoutInfo
    graph: Graph
    clustering: ClusteringInfo
    separation: Separation
    migration_routes: list[MigrationRoute]
    # Sorted by (generation, source, destination).
    migration_arrivals: list[MigrationArrival]
    # Sorted by (island_id, generation). Empty for logs without generation summaries.
    generation_history: list[GenerationSummary]
    # One per island that logged island_end, sorted by island_id; an island that crashed has none.
    island_ends: list[IslandEnd] = []
    island_bests: list[IslandBest]
    run_best_island: int | None
    # None for logs without generation summaries
    convergence: Convergence | None
    explainability: Explainability
    malformed_rows: int
    warnings: list[str]


# --- streaming updates: what changed since the previous update ---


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
    in_degree: list[int]
    out_degree: list[int]
    islands_sharing: list[int]
    migration_endpoint: list[bool]
    faded: list[bool]


# Every node's rank drifts as each new row arrives, so percentiles travel on their own and only
# when one moved by more than DRIFT_TOLERANCE since it was last sent.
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


# Apply in this order: add new_nodes; overwrite updated_nodes, percentiles, weights and positions; drop
# removed_nodes with every edge and migration touching them; add new edges and migrations;
# overwrite their updates; set the bests and overlap.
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


class Update(BaseModel):
    status: Literal["warming_up", "live"]
    maximising: bool | None  # None while warming up
    migration_routes: list[MigrationRoute]
    layout: LayoutInfo | None
    clustering: ClusteringInfo
    malformed_rows: int
    warnings: list[str]
    graph: GraphDelta
