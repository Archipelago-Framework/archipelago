from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from .batch import final_result
from .config import (
    CALIBRATION_SAMPLE_SIZE,
    CHECKPOINT_FACTOR,
    HALF_LIFE_FRACTION,
    LSH_WIDTH_PERCENTILE,
    NEIGHBOUR_PERCENTILE,
    WARMUP_ROWS,
    Config,
)
from .encoding import genome as genome_mod
from .encoding.features import (
    Adapter,
    FeatureSet,
    FeatureStore,
    Metric,
    Unusable,
    build_adapter,
    build_features,
    store_rows,
    usable_encoding,
)
from .errors import ClusteringError, SchemaError, UnsupportedEncoding
from .models import (
    Counts,
    EdgeChanges,
    Edges,
    GraphDelta,
    History,
    Island,
    Issues,
    JaccardLayout,
    MigrationChanges,
    MigrationDelta,
    Migrations,
    NodeChanges,
    Nodes,
    NoLayout,
    PcaLayout,
    PercentileChanges,
    Pipeline,
    Resolved,
    Result,
    RunInfo,
    SearchDelta,
    Update,
    WeightChanges,
)
from .ordering import Item, Order, enqueue, ingest, release
from .records import (
    Evaluation,
    EventLog,
    Run,
    RunMeta,
    Seen,
    migration_pairs,
    run_meta,
)
from .result import build_issues, history_columns, island_bests, island_entries, migration_routes, pipeline, run_info
from .search.delta import Sent, diff
from .search.layout import (
    JaccardMap,
    Projection,
    fit,
    jaccard_info,
    layout_info,
    place_rows,
    record_new_nodes,
    refit_map,
    row_coords,
    transform,
    uses_jaccard_map,
)
from .search.stages.birch import StreamBirch
from .search.stages.calibrate import neighbour_distance, pair_distance
from .search.stages.denstream import StreamDenStream, auto_epsilon
from .search.stages.lsh import StreamLSH
from .search.state import (
    GraphState,
    add_edges,
    add_migrations,
    add_rows,
    columns,
    kill_labels,
    set_coords,
    shown_nodes,
)

# Distinct genomes whose features streaming keeps (~1-2 KiB each); the cache restarts empty when full.
FEATURE_CACHE_SIZE = 20_000


# Calibrated values are rounded so last-bit float differences between machines (BLAS builds)
# can't flip a clustering decision when a run is replayed elsewhere.
def _round(value: float) -> float:
    return float(f"{value:.9g}")


# A released usable row waiting for the stages.
@dataclass
class _Row:
    ev: Evaluation
    vector: np.ndarray
    ids: np.ndarray | None
    clock: float
    released: int


def _empty_delta(weighted: bool) -> GraphDelta:
    empty = Edges.model_construct(id=[], source=[], target=[], weight=[])
    fields = {name: [] for name in NodeChanges.model_fields}
    nodes = {name: [] for name in Nodes.model_fields}
    nodes["weight"] = [] if weighted else None
    return GraphDelta.model_construct(
        new_nodes=Nodes.model_construct(**nodes),
        updated_nodes=NodeChanges.model_construct(**fields),
        percentiles=PercentileChanges.model_construct(id=[], fitness_percentile=[]),
        weights=WeightChanges.model_construct(id=[], weight=[]) if weighted else None,
        removed_nodes=[],
        positions=None,
        new_edges=empty,
        edge_updates=EdgeChanges.model_construct(id=[], weight=[]),
        new_migrations=Migrations.model_construct(id=[], source=[], target=[], count=[]),
        migration_updates=MigrationChanges.model_construct(id=[], count=[]),
        island_best=[],
        overall_best=None,
        overlap=0.0,
    )


# Streaming mode: cluster a run while it is going. Feed every new batch of log rows and events
# to cluster(), which returns what changed since the last call; call finish() once the run has
# ended for the final Result. Records are put in one canonical order first, so the same logs
# give the same result however they were chunked, interleaved or redelivered.
class ClusterStream:
    def __init__(self, config: Config | Mapping[str, Any] | None = None):
        self.config = config if isinstance(config, Config) else Config.model_validate(config or {})
        self._order = Order()
        self._log = EventLog()
        self._seen = Seen()
        self._finished = False
        self._elapsed = 0.0
        self._rows_seen = 0
        self._adapter: Adapter | None = None
        # Features of recent text genomes, so a repeated genome is encoded once.
        self._encoded: dict[tuple[str, str], tuple[np.ndarray, np.ndarray | None]] = {}
        self._encoding: str | None = None
        self._dimension: int | None = None
        # The length of the first usable genome's vector; a row of another length is malformed.
        self._width: int | None = None
        self._t0: float | None = None
        self._last_clock = 0.0

        # Every released row, in release order.
        self._released: list[Evaluation] = []
        self._span: dict[int, int] = {}
        self._unusable = Unusable()
        self._unusable_ids: set[str] = set()

        self._buffer: list[_Row] = []
        self._segment: list[_Row] = []
        self._warmed = False
        self._store: FeatureStore | None = None
        self._row_release: list[int] = []
        self._row_clock: list[float] = []

        self._lsh: StreamLSH | None = None
        self._birch: StreamBirch | None = None
        self._den: StreamDenStream | None = None
        # genome_hash -> [lsh, birch, denstream] labels of the genome's first row.
        self._cache: dict[str, list[int | None]] = {}
        self._stage_labels: dict[str, list[int | None]] = {"lsh": [], "birch": []}

        self._state: GraphState | None = None
        self._projection: Projection | None = None
        # Tours and GP trees: the Jaccard map, which replaces the projection.
        self._jaccard: JaccardMap | None = None
        self._sent = Sent()
        self._refit = False
        self._checkpoints: list[dict[str, Any]] = []
        self._next_checkpoint = WARMUP_ROWS * CHECKPOINT_FACTOR
        self._resolved: dict[str, float | None] = dict.fromkeys(Resolved.model_fields)
        # The values behind the latest auto DenStream epsilon, for the diagnostics.
        self._calibration: dict[str, Any] = {}

        # Migrant pairs waiting for a row: individual id -> indices into _pairs.
        self._pairs: list[tuple[str, str]] = []
        self._waiting: dict[str, list[int]] = {}
        # Every released migration_arrive event, for finish() to put back in canonical order.
        self._arrivals: list[Item] = []
        # (island, generation) of the summaries already sent in an update.
        self._summaries_sent: set[tuple[int, int]] = set()

    # --- public API ---

    def cluster(self, rows: Sequence[Mapping[str, Any]], events: Sequence[Mapping[str, Any]]) -> Update:
        if self._finished:
            raise ClusteringError("This stream is finished. Start a new ClusterStream for another run.")
        started = time.perf_counter()
        self._rows_seen = ingest(self._order, self._log, self._seen, rows, events, self._rows_seen)
        self._take(release(self._order, self._log, final=False))
        return self._update(started)

    # The final Result: the run's rows re-clustered in one whole-run pass, exactly as cluster_run would.
    # Live updates are a preview; their node ids and positions don't carry over.
    # on_analysing is called once, when clustering is done and the analyses start.
    def finish(self, on_analysing: Callable[[], None] | None = None) -> Result:
        if self._finished:
            raise ClusteringError("This stream is already finished.")
        started = time.perf_counter()
        self._finished = True
        pending = self._buffer + self._segment
        for item in release(self._order, self._log, final=True):
            if item.row is not None:
                row = self._record_row(item.row)
                if row is not None:
                    pending.append(row)
            else:
                self._arrivals.append(item)
        meta = run_meta(self._log)
        encoding = self._encoding or meta.genome_encoding
        if encoding is None:
            raise SchemaError("The logs have no island_start events and no evaluations, so the genome encoding is unknown.")
        if encoding not in genome_mod.ENCODINGS:
            raise UnsupportedEncoding(f"The genome encoding {encoding!r} isn't supported.")

        # An island that starts late in a run without num_islands is released out of canonical order, so the final pass rebuilds it.
        order = Order()
        for ev in self._released:
            enqueue(order, Item(seq=ev.seq, island=ev.island_id, t_wall=ev.t_wall, row=ev))
        for arrival in self._arrivals:
            enqueue(order, arrival)
        canonical = release(order, self._log, final=True)
        evaluations = [item.row for item in canonical if item.row is not None]
        pairs = tuple(pair for item in canonical if item.event is not None for pair in migration_pairs(item.event))
        run = Run(
            meta=replace(meta, genome_encoding=encoding, migrations=pairs),
            evaluations=evaluations,
            islands=sorted(set(meta.started_islands) | set(self._span)),
            conflicts=tuple(self._seen.conflicts),
        )
        if evaluations == self._released:
            metric = (self._adapter or build_adapter(encoding, meta.benchmark_params, self.config.seed)).metric
            features, unusable = self._stored_features(meta, metric, pending), self._unusable
        else:
            # Which rows are malformed depends on the order too (a genome's length is checked against the first one).
            features, unusable = build_features(run, self.config.seed)

        # The live preview is done with; free it before the whole-run pass needs the memory.
        self._store = self._state = self._lsh = self._birch = self._den = self._jaccard = self._projection = None
        self._buffer, self._segment, self._cache, self._encoded = [], [], {}, {}
        self._stage_labels = {"lsh": [], "birch": []}

        # started is moved back by the time the stream already spent clustering, so the pipeline reports the total.
        result, _ = final_result(run, features, unusable, self.config, started - self._elapsed, on_analysing, trace=False)
        return result

    # Every released row with the features the stream already computed: the store's processed rows, then the pending ones.
    def _stored_features(self, meta: RunMeta, metric: Metric, pending: list[_Row]) -> FeatureSet:
        processed = self._store.count if self._store is not None else 0
        width = self._store.matrix.shape[1] if self._store is not None else max((r.vector.size for r in pending), default=0)
        matrix = np.zeros((len(self._released), width))
        usable = np.array(self._row_release + [r.released for r in pending], dtype=np.int64)
        if self._store is not None:
            matrix[usable[:processed]] = self._store.rows
        for r, index in zip(pending, usable[processed:].tolist()):
            matrix[index, : r.vector.size] = r.vector
        sets = None
        if metric is Metric.JACCARD:
            sets = [np.empty(0, dtype=np.uint64)] * len(self._released)
            stored = self._store.sets if self._store is not None and self._store.sets is not None else []
            for index, ids in zip(usable.tolist(), [*stored, *(r.ids for r in pending)]):
                sets[index] = ids if ids is not None else np.empty(0, dtype=np.uint64)
        mask = np.zeros(len(self._released), dtype=bool)
        mask[usable] = True
        return FeatureSet(
            matrix=matrix,
            metric=metric,
            hashes=[ev.genome_hash for ev in self._released],
            mask=mask,
            times=np.array([ev.t_wall + meta.clock_offsets.get(ev.island_id, 0.0) for ev in self._released], dtype=np.float64),
            islands=np.array([ev.island_id for ev in self._released], dtype=np.int64),
            generations=np.array([ev.generation for ev in self._released], dtype=np.int64),
            sets=sets,
        )

    # --- ingest and release ---

    def _take(self, items: list[Item]) -> None:
        for item in items:
            if item.row is not None:
                self._take_row(item.row)
            else:
                # Rows released before this event must be in the graph to resolve its pairs.
                self._flush()
                self._arrivals.append(item)
                assert item.event is not None
                for pair in migration_pairs(item.event):
                    self._pairs.append(pair)
                    self._resolve(len(self._pairs) - 1)
        self._flush()

    def _ensure_adapter(self, ev: Evaluation) -> Adapter:
        if self._adapter is None:
            meta = run_meta(self._log)
            encoding = meta.genome_encoding or ev.genome_encoding
            if encoding not in genome_mod.ENCODINGS:
                raise UnsupportedEncoding(f"The genome encoding {encoding!r} isn't supported.")
            self._encoding = encoding
            self._adapter = build_adapter(encoding, meta.benchmark_params, self.config.seed)
        if ev.genome_encoding != self._encoding:
            raise SchemaError(f"Evaluation {ev.individual_id} uses the genome encoding {ev.genome_encoding!r}, but the run uses {self._encoding!r}.")
        return self._adapter

    def _take_row(self, ev: Evaluation) -> None:
        row = self._record_row(ev)
        if row is None:
            return
        if self._warmed:
            self._segment.append(row)
        else:
            self._buffer.append(row)
            if len(self._buffer) == WARMUP_ROWS:
                self._warm_up()

    # Note a released row and encode it; None when the graph can't use it.
    def _record_row(self, ev: Evaluation) -> _Row | None:
        adapter = self._ensure_adapter(ev)
        released = len(self._released)
        self._released.append(ev)
        self._span[ev.island_id] = max(self._span.get(ev.island_id, 0), ev.eval_index + 1)
        if len(self._encoded) >= FEATURE_CACHE_SIZE:
            self._encoded.clear()
        encoded = usable_encoding(adapter, ev, self._encoded, self._width, self._unusable)
        if encoded is None:
            self._unusable_ids.add(ev.individual_id)
            for index in self._waiting.pop(ev.individual_id, []):
                self._resolve(index)
            return None

        corrected = ev.t_wall + self._log.clock_offsets.get(ev.island_id, 0.0)
        if self._t0 is None:
            self._t0 = corrected
        self._last_clock = max(corrected - self._t0, self._last_clock)
        vector, ids = encoded
        self._width = vector.size
        return _Row(ev, vector, ids, self._last_clock, released)

    # --- calibration ---

    def _detail(self, value: float) -> float:
        return value / self.config.detail

    def _birch_threshold(self, matrix: np.ndarray) -> float:
        if self.config.birch_threshold is not None:
            return float(self.config.birch_threshold)
        measured = max(neighbour_distance(matrix, CALIBRATION_SAMPLE_SIZE, NEIGHBOUR_PERCENTILE, self.config.seed), 1e-12)
        return _round(self._detail(measured))

    # DenStream's merge radius is measured on the points it effectively streams: the upstream
    # groups' centroids (rows themselves without an upstream stage).
    def _denstream_epsilon(self, count: int) -> float:
        if self.config.denstream_epsilon is not None:
            return float(self.config.denstream_epsilon)
        assert self._store is not None
        matrix = self._store.rows[:count]
        upstream = self._stage_labels["birch"] if self.config.birch else self._stage_labels["lsh"]
        if self.config.birch or self.config.lsh:
            labels = np.asarray(upstream[:count], dtype=np.int64)
            groups = int(labels.max()) + 1
            sums = np.zeros((groups, matrix.shape[1]))
            np.add.at(sums, labels, matrix)
            points = sums / np.bincount(labels, minlength=groups)[:, None]
        else:
            points = matrix
        epsilon, self._calibration = auto_epsilon(points, self.config)
        return _round(epsilon)

    # Auto half-life: a fraction of the run's time span, projected from how much of the
    # evaluation budget has been released so far.
    def _half_life(self, count: int) -> float:
        if self.config.denstream_half_life is not None:
            return float(self.config.denstream_half_life)
        span = self._row_clock[count - 1]
        budget = run_meta(self._log).evaluation_budget
        if budget:
            span *= max(1.0, float(budget) / (self._row_release[count - 1] + 1))
        return _round(max(span * HALF_LIFE_FRACTION, 1e-9))

    def _checkpoint_record(self, count: int) -> None:
        self._resolved = {
            "birch_threshold": self._birch.threshold if self._birch else None,
            "denstream_epsilon": self._den.epsilon if self._den else None,
            "denstream_half_life": self._den.half_life if self._den else None,
            "lsh_bucket_width": self._lsh.width if self._lsh else None,
        }
        self._checkpoints.append(
            {
                "rows": count,
                "clock": self._row_clock[count - 1],
                "lsh_width": self._resolved["lsh_bucket_width"],
                "birch_threshold": self._resolved["birch_threshold"],
                "denstream_epsilon": self._resolved["denstream_epsilon"],
                "denstream_half_life": self._resolved["denstream_half_life"],
            }
        )

    def _warm_up(self) -> None:
        rows = self._buffer
        self._buffer = []
        meta = run_meta(self._log)
        assert self._adapter is not None
        self._store = FeatureStore(metric=self._adapter.metric)
        store_rows(self._store, [r.vector for r in rows], [r.ids for r in rows])
        self._dimension = self._store.matrix.shape[1]
        matrix = self._store.rows
        config = self.config
        if config.lsh:
            width = None
            if self._store.metric is Metric.L2:
                width = _round(max(pair_distance(matrix, CALIBRATION_SAMPLE_SIZE, LSH_WIDTH_PERCENTILE, config.seed), 1e-12))
            self._lsh = StreamLSH(config, self._store.metric, self._dimension, width)
        if config.birch:
            self._birch = StreamBirch(self._birch_threshold(matrix))
        self._state = GraphState(maximising=meta.maximising, weighted=config.denstream)
        if uses_jaccard_map(meta, self._store.metric):
            self._jaccard = JaccardMap()
            self._process(rows, np.zeros((len(rows), 3)), stored=True)
            self._fit_layout()
        else:
            self._projection, coords = fit(matrix, config.seed)
            self._process(rows, coords, stored=True)
        self._warmed = True
        self._refit = True

    # --- processing ---

    # Push the waiting rows through the stages, split at checkpoints so every recalibration
    # happens at the same row whatever the chunking.
    def _flush(self) -> None:
        while self._segment:
            assert self._store is not None
            room = self._next_checkpoint - self._store.count
            chunk, self._segment = self._segment[:room], self._segment[room:]
            self._process(chunk, None, stored=False)
            if self._store.count == self._next_checkpoint:
                self._checkpoint()

    # Refits the layout over everything so far: the Jaccard map for tours and GP trees, PCA otherwise.
    def _fit_layout(self) -> None:
        assert self._store is not None and self._state is not None
        if self._jaccard is not None:
            assert self._store.sets is not None
            refit_map(self._jaccard, self._state, shown_nodes(self._state), self._store.sets)
            set_coords(self._state, row_coords(self._jaccard, self._state))
        else:
            self._projection, coords = fit(self._store.rows, self.config.seed)
            set_coords(self._state, coords)

    def _layout_info(self) -> PcaLayout | JaccardLayout | NoLayout:
        return jaccard_info(self._jaccard) if self._jaccard is not None else layout_info(self._projection)

    def _checkpoint(self) -> None:
        assert self._store is not None and self._state is not None
        count = self._store.count
        matrix = self._store.rows
        if self._birch is not None and self.config.birch_threshold is None:
            self._birch.set_threshold(self._birch_threshold(matrix))
        if self._den is not None:
            if self.config.denstream_epsilon is None:
                self._den.set_epsilon(self._denstream_epsilon(count))
            if self.config.denstream_half_life is None:
                self._den.set_half_life(self._half_life(count))
        self._fit_layout()
        self._refit = True
        self._checkpoint_record(count)
        self._next_checkpoint *= CHECKPOINT_FACTOR

    # Label rows stage by stage. Each stage only looks at earlier rows and earlier stages, so
    # running a stage over the whole chunk before the next equals going row by row.
    def _process(self, rows: list[_Row], coords: np.ndarray | None, stored: bool) -> None:
        assert self._store is not None and self._state is not None
        if not rows:
            return
        start = self._store.count - (len(rows) if stored else 0)
        if not stored:
            store_rows(self._store, [r.vector for r in rows], [r.ids for r in rows])
        matrix = self._store.rows[start : start + len(rows)]
        sets = self._store.sets[start : start + len(rows)] if self._store.sets is not None else None
        for r in rows:
            self._row_release.append(r.released)
            self._row_clock.append(r.clock)

        entries: list[list[int | None]] = []
        first: list[bool] = []
        for r in rows:
            entry = self._cache.get(r.ev.genome_hash)
            first.append(entry is None)
            if entry is None:
                entry = self._cache[r.ev.genome_hash] = [None, None, None]
            entries.append(entry)

        lsh_labels: list[int | None] = [None] * len(rows)
        if self._lsh is not None:
            keys = self._lsh.keys(matrix, sets)
            for i, entry in enumerate(entries):
                if first[i]:
                    entry[0] = self._lsh.assign(keys[i])
                else:
                    self._lsh.absorb(int(entry[0]))
                lsh_labels[i] = entry[0]

        birch_labels: list[int | None] = [None] * len(rows)
        if self._birch is not None:
            for i, entry in enumerate(entries):
                if first[i]:
                    entry[1] = self._birch.insert(matrix[i], lsh_labels[i] if lsh_labels[i] is not None else 0)
                else:
                    self._birch.absorb(matrix[i], int(entry[1]))
                birch_labels[i] = entry[1]
        self._stage_labels["lsh"].extend(lsh_labels)
        self._stage_labels["birch"].extend(birch_labels)

        den_labels: list[int | None] = [None] * len(rows)
        pruned: list[int] = []
        if self.config.denstream:
            if self._den is None:
                count = self._store.count
                self._den = StreamDenStream(self.config, self._denstream_epsilon(count), self._half_life(count), matrix.shape[1])
            upstream = birch_labels if self._birch is not None else lsh_labels
            for i, entry in enumerate(entries):
                cached = None if first[i] else entry[2]
                label, _, gone = self._den.insert(matrix[i], rows[i].clock, cached, upstream[i])
                entry[2] = den_labels[i] = label
                if gone is not None:
                    pruned.extend(gone)
        if not self._checkpoints:
            self._checkpoint_record(self._store.count)

        final = den_labels if self.config.denstream else birch_labels if self._birch is not None else lsh_labels
        labels = np.asarray(final, dtype=np.int64)
        state = self._state
        evs = [r.ev for r in rows]
        fresh = None
        if coords is None and self._jaccard is not None:
            assert sets is not None
            keys = [(ev.island_id, int(label)) for ev, label in zip(evs, labels.tolist())]
            coords, fresh = place_rows(self._jaccard, state, keys, sets)
        elif coords is None:
            coords = transform(self._projection, matrix)
        add_rows(
            state,
            [ev.individual_id for ev in evs],
            np.array([ev.island_id for ev in evs], dtype=np.int64),
            labels,
            np.array([ev.eval_index for ev in evs], dtype=np.int64),
            np.array([ev.fitness for ev in evs], dtype=np.float64),
            [ev.genome_hash for ev in evs],
            coords,
            np.array([ev.operator == "migration_arrival" for ev in evs], dtype=bool),
        )
        if fresh:
            assert self._jaccard is not None
            record_new_nodes(self._jaccard, state, fresh)
        lineage = []
        for offset, ev in enumerate(evs):
            child = start + offset
            for parent_id in ev.parent_ids:
                parent = state.row_of.get(parent_id)
                # Parents on another island are migrated copies; migrations cover those.
                if parent is not None and parent < child and self._released_island(parent) == ev.island_id:
                    lineage.append((parent, child))
        add_edges(state, lineage)
        kill_labels(state, pruned)
        for ev in evs:
            for index in self._waiting.pop(ev.individual_id, []):
                self._resolve(index)

    def _released_island(self, processed: int) -> int:
        return self._released[self._row_release[processed]].island_id

    # Resolve a migrant pair once both rows are in the graph; drop it if either genome is malformed.
    def _resolve(self, index: int) -> None:
        origin, arrived = self._pairs[index]
        if origin in self._unusable_ids or arrived in self._unusable_ids:
            return
        row_of = self._state.row_of if self._state is not None else {}
        for individual in (origin, arrived):
            if individual not in row_of:
                self._waiting.setdefault(individual, []).append(index)
                return
        assert self._state is not None
        add_migrations(self._state, [(row_of[origin], row_of[arrived])])

    # --- output ---

    def _set_weights(self) -> None:
        if self._den is None or self._state is None:
            return
        weights = self._den.weights()
        state = self._state
        alive = np.flatnonzero(state.alive[: state.nodes])
        state.weight[alive] = [weights[int(label)] for label in state.label[alive].tolist()]

    def _row_evaluations(self) -> list[Evaluation]:
        return [self._released[i] for i in self._row_release]

    def _diagnostics(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        if self._lsh is not None:
            out["lsh"] = self._lsh.diagnostics()
        if self._birch is not None:
            out["birch"] = self._birch.diagnostics()
        if self._den is not None:
            out["denstream"] = {**self._den.diagnostics(), **self._calibration}
        return out

    def _pipeline(self, diagnostics: dict[str, dict[str, Any]], nodes: int) -> Pipeline:
        counts = Counts(
            evaluations=len(self._released),
            rows_clustered=self._store.count if self._store is not None else 0,
            nodes=nodes,
            faded_nodes=(self._state.nodes - nodes if self._state is not None else 0) if self.config.denstream else None,
        )
        return pipeline(self.config.stages, counts, self._resolved, diagnostics, self._elapsed)

    def _issues(self, meta: RunMeta | None) -> Issues:
        return build_issues(meta, self._unusable, len(self._released), self._seen.conflicts)

    def _update(self, started: float) -> Update:
        meta = run_meta(self._log) if self._log.start is not None else None
        if not self._warmed or self._state is None:
            run, islands, history = self._progress(meta, None)
            self._elapsed += time.perf_counter() - started
            return Update.model_construct(
                status="warming_up",
                maximising=None,
                run=run,
                islands=islands,
                history=history,
                search=SearchDelta.model_construct(graph=_empty_delta(self.config.denstream), layout=None, pipeline=self._pipeline({}, 0)),
                migration=MigrationDelta(routes=migration_routes(self._log.route_migrants)),
                issues=self._issues(meta),
            )
        assert meta is not None
        self._set_weights()
        state = self._state
        budget = meta.budget_per_island
        span = {island: budget for island in self._span} if budget else dict(self._span)
        cols = columns(state, span)
        refit = self._refit
        self._refit = False
        delta = diff(self._sent, cols, state.nodes, state.edges, state.migrations, refit)
        diagnostics = self._diagnostics()
        run, islands, history = self._progress(meta, cols)
        self._elapsed += time.perf_counter() - started
        return Update.model_construct(
            status="live",
            maximising=meta.maximising,
            run=run,
            islands=islands,
            history=history,
            search=SearchDelta.model_construct(
                graph=delta,
                layout=self._layout_info() if refit else None,
                pipeline=self._pipeline(diagnostics, int(cols["id"].size)),
            ),
            migration=MigrationDelta(routes=migration_routes(self._log.route_migrants)),
            issues=self._issues(meta),
        )

    # The run's progress from the runner's own events, with island bests once the graph has them.
    def _progress(self, meta: RunMeta | None, cols: Mapping[str, Any] | None) -> tuple[RunInfo | None, list[Island], History]:
        summaries = self._log.generation_summaries
        new = {key: summaries[key] for key in summaries.keys() - self._summaries_sent}
        self._summaries_sent.update(new)
        history = history_columns(new)
        if meta is None:
            return None, [], history
        bests, best_island = (
            ({}, None) if cols is None or self._state is None else island_bests(self._state, cols, self._row_evaluations(), summaries)
        )
        # Islands are numbered from 0, so ones whose records haven't arrived yet are listed from the run's island count.
        known = set(meta.started_islands) | set(self._span) | set(range(meta.num_islands or 0))
        run = run_info(meta, known, best_island)
        return run, island_entries(meta, run.islands, bests), history
