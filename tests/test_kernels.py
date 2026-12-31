from types import SimpleNamespace

import numpy as np
import pytest

from archipelago import kernels
from archipelago.analyses.optima import gp
from archipelago.analyses.optima.tour import tour_problem
from archipelago.config import Config
from archipelago.encoding.features import ExpressionTreeAdapter, FeatureSet, Metric, PermutationAdapter
from archipelago.encoding.hashing import MinHasher
from archipelago.search.stages.denstream import BatchDenStream, StreamDenStream

pytestmark = pytest.mark.skipif(kernels.native is None, reason="the archipelago-kernels package isn't installed")

PRIMITIVES = ["add", "sub", "mul", "div", "sin", "cos", "exp", "log", "neg", "sqrt", "square", "abs", "min", "max"]


# Calls fn once on the Python paths and once on the kernels.
def _both(monkeypatch: pytest.MonkeyPatch, fn):
    native = kernels.native
    monkeypatch.setattr(kernels, "native", None)
    python = fn()
    monkeypatch.setattr(kernels, "native", native)
    return python, fn()


# The kernel must score trees as Python does and climb them to equally good local optima.
# Scores are compared within a tiny tolerance: on CPUs with AVX-512, numpy's exp, log, sin and cos can differ from Rust's in the last digit.
def test_the_gp_kernel_scores_and_climbs_like_python(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(0)
    x = rng.uniform(-3, 3, size=(150, 2))
    definition = {
        "training_x": x.tolist(),
        "training_y": (np.sin(x[:, 0]) * x[:, 1] + x[:, 0] ** 2).tolist(),
        "variables": ["a", "b"],
        "metric": "rmse",
        "invalid_fitness": 1e10,
        "max_depth": 8,
        "primitives": PRIMITIVES,
    }

    def run():
        problem = gp.gp_problem(definition)
        rng = np.random.default_rng(1)
        trees = [problem.perturb(problem.perturb(problem.start(rng, None), rng), rng) for _ in range(150)]
        return problem, [(problem.score(tree), problem.climb(tree)) for tree in trees]

    (python_problem, python), (_, rust) = _both(monkeypatch, run)
    np.testing.assert_allclose([score for score, _ in rust], [score for score, _ in python], rtol=1e-9, atol=1e-12)
    climbed = [python_problem.score(tree) for _, tree in rust]
    np.testing.assert_allclose(climbed, [python_problem.score(tree) for _, tree in python], rtol=1e-9, atol=1e-12)


def test_the_feature_kernels_encode_like_python(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(2)
    texts = ["sub(mul(x,-0.45799),add(1e-05,y))", "", "add(", "x,,)(", *("".join(rng.choice(list("ab1.-(),e _x9"), size=30)) for _ in range(300))]
    tours = [rng.permutation(n).tolist() for n in (1, 2, 5, 52, 100)]
    tree, tour = ExpressionTreeAdapter(3), PermutationAdapter(100, 3)

    python, rust = _both(monkeypatch, lambda: [tree.encode(t) for t in texts] + [tour.encode(t) for t in tours])
    for (python_vector, python_ids), (rust_vector, rust_ids) in zip(python, rust, strict=True):
        assert np.array_equal(python_vector, rust_vector)
        assert np.array_equal(python_ids, rust_ids) and python_ids.dtype == rust_ids.dtype


def test_the_minhash_kernel_matches_the_signatures() -> None:
    hasher = MinHasher(128, 0)
    rng = np.random.default_rng(3)
    sets = [np.unique(rng.integers(0, 2**64 - 1, size=int(size), dtype=np.uint64)) for size in rng.integers(0, 40, size=500)]

    keys = kernels.native.minhash(sets, hasher.a[:6], hasher.b[:6], MinHasher.MERSENNE_PRIME)

    assert np.array_equal(keys, np.array([hasher.signature(ids)[:6].astype(np.int64) for ids in sets]))


@pytest.mark.parametrize("n", [4, 5, 8, 32])
def test_tour_climb_matches_python(monkeypatch: pytest.MonkeyPatch, n: int) -> None:
    rng = np.random.default_rng(26)
    costs = rng.integers(1, 6, size=(n, n))
    distances = (costs + costs.T).astype(float)
    np.fill_diagonal(distances, 0)
    python, native = _both(monkeypatch, lambda: tour_problem({"distances": distances}))
    for _ in range(20):
        tour = tuple(map(int, rng.permutation(n)))
        expected = python.climb(tour)
        assert tuple(kernels.native.tour_climb(distances, tour)) == native.climb(tour) == expected


@pytest.mark.parametrize("gain", [1e-9, np.nextafter(1e-9, np.inf)])
def test_tour_climb_threshold(gain: float) -> None:
    distances = np.zeros((4, 4))
    distances[0, 1] = distances[1, 0] = gain
    tour = (0, 1, 2, 3)
    problem = tour_problem({"distances": distances})
    assert problem.climb(tour) == ((0, 2, 1, 3) if gain > 1e-9 else tour)


@pytest.mark.parametrize("tour", [(0, 1, 2), (0, 1, 2, 2), (0, 1, 2, 4)])
def test_tour_climb_rejects_invalid_tours(tour: tuple[int, ...]) -> None:
    with pytest.raises(ValueError):
        kernels.native.tour_climb(np.zeros((4, 4)), tour)


# Fractional distances round, so the kernel only picks the same moves if it adds them up in the same order as Python.
def test_tour_climb_matches_python_on_fractional_distances(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(27)
    for n in (5, 12, 40):
        cities = rng.random((n, 2)) * 100
        euclidean = np.linalg.norm(cities[:, None] - cities[None], axis=2)
        steps = np.triu(rng.integers(1, 5, size=(n, n)), 1) * 0.1
        for distances in (euclidean, steps + steps.T):
            python, native = _both(monkeypatch, lambda distances=distances: tour_problem({"distances": distances}))
            for _ in range(20):
                tour = tuple(map(int, rng.permutation(n)))
                assert native.climb(tour) == python.climb(tour)


# A float64 field of a packed struct: its strides (36, 9) aren't whole float64 steps.
def test_tour_climb_matches_python_on_unaligned_distances(monkeypatch: pytest.MonkeyPatch) -> None:
    packed = np.zeros((4, 4), dtype=[("distance", "f8"), ("other", "i1")])
    packed["distance"][0, 1] = packed["distance"][1, 0] = 1
    python, native = _both(monkeypatch, lambda: tour_problem({"distances": packed["distance"]}))
    assert native.climb((0, 1, 2, 3)) == python.climb((0, 1, 2, 3)) == (0, 2, 1, 3)


# Without the check this matrix makes the climb alternate between two tours forever.
def test_tour_climb_rejects_asymmetric_distances() -> None:
    distances = np.zeros((4, 4))
    distances[0, 1] = distances[2, 1] = 1
    with pytest.raises(ValueError):
        kernels.native.tour_climb(distances, (0, 1, 2, 3))


# Read with the wrong strides, this packed matrix still looks symmetric, so only the layout check stops a wrong tour.
def test_tour_climb_rejects_packed_and_misaligned_distances() -> None:
    packed = np.zeros((4, 4), dtype=[("distance", "f8"), ("other", "i2")])["distance"]
    packed[2, 3] = packed[3, 2] = 1
    misaligned = np.frombuffer(bytearray(4 * 4 * 8 + 1), dtype=np.float64, offset=1).reshape(4, 4)
    for distances in (packed, misaligned):
        with pytest.raises(ValueError, match="aligned, contiguous"):
            kernels.native.tour_climb(distances, (0, 1, 2, 3))


def test_tour_climb_falls_back_to_python_on_older_kernels(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    distances = np.zeros((4, 4))
    distances[0, 1] = distances[1, 0] = 1
    monkeypatch.setattr(kernels, "native", SimpleNamespace())
    assert tour_problem({"distances": distances}).climb((0, 1, 2, 3)) == (0, 2, 1, 3)
    assert "has no tour_climb" in caplog.text


@pytest.mark.parametrize("group_size", [1, 3])
def test_denstream_batch_matches_python(monkeypatch: pytest.MonkeyPatch, group_size: int) -> None:
    rng = np.random.default_rng(27)
    points = np.repeat(np.eye(12), 6, axis=0)
    points = np.vstack([points, np.zeros((3, 12)), points + rng.normal(0, 0.01, points.shape)])
    n = len(points)
    times = np.arange(n, dtype=float) / n
    times[75:] += 10
    features = FeatureSet(points, Metric.L2, list(map(str, range(n))), np.ones(n, bool), times, np.zeros(n, int), np.zeros(n, int))
    config = Config(denstream=True, denstream_epsilon=0.39, denstream_half_life=2)

    def run():
        stage = BatchDenStream(config)
        labels = stage.fit_predict(features, np.arange(n) // group_size)
        return labels, stage.row_weights, stage.diagnostics()

    assert hasattr(kernels.native, "denstream_batch")
    python, native = _both(monkeypatch, run)
    np.testing.assert_array_equal(native[0], python[0])
    np.testing.assert_array_equal(native[1], python[1])
    assert native[2] == python[2]


def test_denstream_stream_matches_python_at_every_step(monkeypatch: pytest.MonkeyPatch) -> None:
    config = Config(denstream=True)
    python, native = _both(monkeypatch, lambda: StreamDenStream(config, 0.4, 10.0, 80))
    assert isinstance(native._kernel, kernels.native.DenStream)
    points = np.vstack([np.eye(80), np.zeros((1, 80)), np.eye(80)])
    for i, point in enumerate(points):
        if i == 80:
            for stage in (python, native):
                stage.set_epsilon(0.5)
                stage.set_half_life(4.0)
        args = (point, float(i // 90) * 3, 0 if i == 91 else None, i % 4 if i > 80 else None)
        assert native.insert(*args) == python.insert(*args)
        assert native.weights() == python.weights()
        assert native.diagnostics() == python.diagnostics()


# Long enough to outgrow the first 64 centres, prune clusters from the middle and search among the ones that moved up.
# The uneven steps reach fading factors that a less exact power function rounds differently.
def test_denstream_stream_matches_python_through_growth_and_pruning(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(29)
    centres = rng.normal(size=(100, 3)) * 10
    visits = np.r_[np.arange(100), rng.integers(100, size=100), rng.choice(np.arange(0, 100, 7), size=400)]
    points = centres[visits] + rng.normal(0, 0.05, (len(visits), 3))
    times = np.r_[np.zeros(200), np.cumsum(rng.uniform(0, 0.5, 400))].tolist()
    python, native = _both(monkeypatch, lambda: StreamDenStream(Config(denstream=True), 0.3, 20.0, 3))
    for point, now in zip(points, times, strict=True):
        assert native.insert(point, now, None, None) == python.insert(point, now, None, None)
        assert native.weights() == python.weights()
    counts = native.diagnostics()
    assert counts == python.diagnostics()
    assert counts["micro_clusters_created"] > 64 and counts["micro_clusters_pruned"] > 0


def test_denstream_decay_matches_python_exactly(monkeypatch: pytest.MonkeyPatch) -> None:
    def run():
        stage = StreamDenStream(Config(denstream=True), 0.1, 20.0, 1)
        for i in range(40):
            stage.insert(np.array([float(i % 3)]), i * 0.01, None, None)
        return stage.weights()

    python, native = _both(monkeypatch, run)
    assert native == python


def test_denstream_rejects_wrong_dimension_without_changing_state() -> None:
    stage = StreamDenStream(Config(denstream=True), 0.1, 10.0, 2)
    stage.insert(np.zeros(2), 0.0, None, None)
    before = stage.diagnostics()
    with pytest.raises(ValueError, match="dimension"):
        stage.insert(np.zeros(1), 1.0, 0, None)
    assert stage.diagnostics() == before
    assert stage.weights() == {0: 1.0}


def test_denstream_only_skips_ordering_for_a_clear_match(monkeypatch: pytest.MonkeyPatch) -> None:
    from archipelago.search.stages import denstream

    searches = []
    nearest = denstream._stream_nearest

    def track(centres, live, point):
        searches.append(float(point[0]))
        return nearest(centres, live, point)

    monkeypatch.setattr(denstream, "_stream_nearest", track)
    stage = StreamDenStream(Config(denstream=True), 0.1, 10.0, 1)
    for x in (0.0, 2.0, 2.0, 0.0):
        stage.insert(np.array([x]), 0.0, None, None)
    assert searches == [2.0, 2.0]
    stage.set_epsilon(1.0)
    assert stage.insert(np.array([1.0]), 0.0, None, None)[:2] == (0, "search")
    assert searches == [2.0, 2.0, 1.0]


def test_denstream_falls_back_to_python_on_older_kernels(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.setattr(kernels, "native", SimpleNamespace())
    stage = StreamDenStream(Config(denstream=True), 0.1, 10.0, 1)
    assert stage.insert(np.zeros(1), 0.0, None, None) == (0, "new", None)
    assert "has no DenStream" in caplog.text


# float32 values this close only count as one cluster when the maths is done in float32, and the packed point's stride is 9 bytes.
def test_denstream_stream_matches_python_whatever_the_input_layout(monkeypatch: pytest.MonkeyPatch) -> None:
    packed = np.zeros(2, dtype=[("value", "f8"), ("other", "i1")])["value"]
    packed[1] = 2
    for size, points in ((1, [np.array([10000], np.float32), np.array([10001], np.float32)]), (2, [packed, packed])):
        python, native = _both(monkeypatch, lambda size=size: StreamDenStream(Config(denstream=True), 0.4, 10.0, size))
        for point in points:
            assert native.insert(point, 0.0, None, None) == python.insert(point, 0.0, None, None)
        assert native.weights() == python.weights()


def test_denstream_kernels_reject_packed_arrays() -> None:
    from archipelago.search.stages.denstream import _accept, _nearest

    packed = np.zeros((3, 2), dtype=[("value", "f8"), ("other", "i1")])["value"]
    plain, ones, params = np.zeros((3, 2)), np.ones(3), (0.4, 0.1, 5.0, 10.0)
    for points, weights, times in ((packed, ones, ones), (plain, packed[:, 0], ones), (plain, ones, packed[:, 0])):
        with pytest.raises(ValueError, match="packed"):
            kernels.native.denstream_batch(points, weights, times, params, _nearest, _accept)
    stage = kernels.native.DenStream(2, 0.1, 10.0, 5.0, _nearest, _accept)
    with pytest.raises(ValueError, match="packed"):
        stage.insert(packed[0], 0.0, 0.4, None, None)


def test_denstream_ignores_negative_cached_labels_like_python(monkeypatch: pytest.MonkeyPatch) -> None:
    for stage in _both(monkeypatch, lambda: StreamDenStream(Config(denstream=True), 0.4, 10.0, 1)):
        stage.insert(np.zeros(1), 0.0, None, 5)
        assert not stage.alive(-1)
        assert stage.insert(np.zeros(1), 0.0, -1, 5) == (0, "group", None)


# The dashboard lists the diagnostics in the order they arrive, so it must not change between updates.
def test_denstream_diagnostics_keep_the_python_order(monkeypatch: pytest.MonkeyPatch) -> None:
    python, native = _both(monkeypatch, lambda: StreamDenStream(Config(denstream=True), 0.4, 10.0, 1))
    assert all(list(native.diagnostics()) == list(python.diagnostics()) for _ in range(10))


def test_denstream_matches_python_across_gaps_of_many_half_lives(monkeypatch: pytest.MonkeyPatch) -> None:
    from archipelago.search.stages.denstream import _accept, _nearest, prune_period_for

    rng = np.random.default_rng(31)
    points, weights = rng.normal(size=(300, 3)), rng.integers(1, 20, 300).astype(float)
    times = np.cumsum(rng.choice([0.1, 1.0, 300.0, 700.0, 5000.0], size=300))
    for mu in (1.0, 10.0):
        config = Config(denstream=True, denstream_mu=mu, denstream_beta=1.0)
        python, native = _both(monkeypatch, lambda config=config: StreamDenStream(config, 0.6, 1.0, 3))
        for point, now in zip(points, times.tolist(), strict=True):
            assert native.insert(point, now, None, None) == python.insert(point, now, None, None)
            assert native.weights() == python.weights()
        params = (0.6, 1.0, mu, prune_period_for(mu, 1.0))
        labels, clusters, stats = BatchDenStream(config)._stream(points, weights, times, *params)
        native_labels, survivors, native_stats = kernels.native.denstream_batch(points, weights, times, params, _nearest, _accept)
        assert (native_labels, native_stats) == (labels, stats)
        assert [(row[0], row[1]) for row in survivors] == [(label, cluster.weight) for label, cluster in clusters.items()]
