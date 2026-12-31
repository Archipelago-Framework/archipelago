from __future__ import annotations

import math

import numpy as np
import pytest

from archipelago.config import EPSILON_RADIUS_CAP, Config
from archipelago.encoding.features import FeatureSet, Metric
from archipelago.search.stages.denstream import BatchDenStream, StreamDenStream, auto_epsilon


def one(x: float) -> np.ndarray:
    return np.array([x])


# Closed form: a row inserted at s weighs 2^(-integral of lambda over [s, now]), lambda piecewise constant.
def decayed(s: float, now: float, segments: list[tuple[float, float]]) -> float:
    exponent = 0.0
    for i, (start, lam) in enumerate(segments):
        end = segments[i + 1][0] if i + 1 < len(segments) else math.inf
        exponent += lam * max(0.0, min(now, end) - max(s, start))
    return 2.0**-exponent


def test_weights_follow_closed_form_across_half_life_change() -> None:
    # mu * beta = 0.5 <= 1 turns pruning off, so every cluster survives.
    config = Config(denstream=True, denstream_mu=1.0, denstream_beta=0.5)
    den = StreamDenStream(config, epsilon=0.5, half_life=20.0, dimension=1)
    rows = [(0.0, 0.0), (0.0, 10.0), (100.0, 20.0), (0.0, 30.0)]
    for x, t in rows:
        den.insert(one(x), t, None, None)
    den.set_half_life(40.0)
    later = [(100.0, 50.0), (0.0, 60.0)]
    for x, t in later:
        den.insert(one(x), t, None, None)
    # lambda = 1/20 up to t=30, 1/40 after. A row at t=0 weighs 2^-(30/20 + 30/40) = 2^-2.25 at t=60, etc.
    segments = [(0.0, 1 / 20), (30.0, 1 / 40)]
    weights = den.weights()
    assert sorted(weights) == [0, 1]
    for label, x in ((0, 0.0), (1, 100.0)):
        expected = sum(decayed(t, 60.0, segments) for px, t in rows + later if px == x)
        assert math.isclose(weights[label], expected, rel_tol=1e-12)
    assert math.isclose(decayed(0.0, 60.0, segments), 2**-2.25)


def test_prune_removes_exactly_the_faded_clusters_and_labels_are_not_reused() -> None:
    # beta * mu = 5 > 1, lambda = 0.1, prune period T = ceil(log2(5 / 4) / 0.1) = 4.
    config = Config(denstream=True, denstream_mu=10.0, denstream_beta=0.5)
    den = StreamDenStream(config, epsilon=0.5, half_life=10.0, dimension=1)
    assert den.prune_period == 4 and den.potential_threshold == 5.0
    lam, period, threshold = 0.1, 4.0, 5.0
    # A: one point at 0 (label 0). C: points at 0.0 and 2.0 (label 1). B: seven points 0.5..3.5 then the
    # trigger at 4.0 (label 2). D: two points at 3.9 and 3.95 (label 3), young and below beta * mu.
    inserts = [(0.0, 0.0), (200.0, 0.0)] + [(100.0, 0.5 * k) for k in range(1, 5)] + [(200.0, 2.0)]
    inserts += [(100.0, 0.5 * k) for k in range(5, 8)] + [(300.0, 3.9), (300.0, 3.95)]
    for x, t in inserts:
        assert den.insert(one(x), t, None, None)[2] is None
    label, _, pruned = den.insert(one(100.0), 4.0, None, None)
    assert label == 2

    def cutoff(created: float) -> float:
        age = 4.0 - created
        return (2 ** (-lam * (age + period)) - 1) / (2 ** (-lam * period) - 1)

    members = {0: [0.0], 1: [0.0, 2.0], 2: [0.5 * k for k in range(1, 8)] + [4.0], 3: [3.9, 3.95]}
    expected = []
    for cluster, times in members.items():
        weight = sum(2 ** (-lam * (4.0 - t)) for t in times)
        if weight < threshold and weight < cutoff(times[0]):
            expected.append(cluster)
    # By hand: A weighs 2^-0.4 = 0.76 < cutoff 1.76; C weighs 2^-0.4 + 2^-0.2 = 1.63, also below the
    # age-4 cutoff 1.76 (a cutoff that ignored the prune period would be 1.0 and keep C); B weighs
    # about 7 >= 5; D weighs 1.99 < 5 but is above its cutoff 1.02, so it stays.
    assert expected == [0, 1]
    assert pruned == expected
    assert sorted(den.clusters) == [2, 3]
    # A point back at A's place starts a new micro-cluster; the old label never returns, even if cached.
    label, how, _ = den.insert(one(0.0), 4.5, 0, None)
    assert (label, how) == (4, "new")
    assert sorted(den.clusters) == [2, 3, 4]


def test_cache_group_search_new_placement_rules() -> None:
    config = Config(denstream=True, denstream_mu=1.0, denstream_beta=0.5)
    den = StreamDenStream(config, epsilon=0.5, half_life=100.0, dimension=1)
    assert den.insert(one(0.0), 0.0, None, 5)[:2] == (0, "new")
    # The group's last micro-cluster is reused with no radius test, even 100 away.
    assert den.insert(one(100.0), 1.0, None, 5)[:2] == (0, "group")
    # A live cached label wins over everything.
    assert den.insert(one(50.0), 2.0, 0, 9)[:2] == (0, "cache")
    # No fed cluster for group 7, nothing within epsilon of 200: a new one, remembered for the group.
    assert den.insert(one(200.0), 3.0, None, 7)[:2] == (1, "new")
    # A dead cached label falls through to the group's micro-cluster.
    assert den.insert(one(300.0), 4.0, 99, 7)[:2] == (1, "group")
    # Without a group, a dead cache falls through to the search; the cluster at ~233 is too far for 200.
    assert den.insert(one(500.0), 5.0, 99, None)[:2] == (2, "new")
    assert den.insert(one(500.0), 6.0, 99, None)[:2] == (2, "search")
    # The cache beats the group.
    assert den.insert(one(500.0), 7.0, 0, 7)[:2] == (0, "cache")


# Unit vectors in many dimensions, like the edge sets of random tours: nearly orthogonal, so the nearest neighbour is about as far as any point.
def near_orthogonal(count: int, dimension: int = 64) -> np.ndarray:
    points = np.random.default_rng(3).normal(size=(count, dimension))
    return points / np.linalg.norm(points, axis=1, keepdims=True)


def test_epsilon_is_capped_below_the_radius_of_all_the_points() -> None:
    points = near_orthogonal(500)
    epsilon, calibration = auto_epsilon(points, Config(denstream=True))
    assert calibration["epsilon_capped"]
    assert calibration["epsilon_uncapped"] > calibration["radius_rms"] > epsilon
    assert epsilon == EPSILON_RADIUS_CAP * calibration["radius_rms"]

    clustered = BatchDenStream(Config(denstream=True))
    rows = len(points)
    features = FeatureSet(
        points,
        Metric.L2,
        [str(i) for i in range(rows)],
        np.ones(rows, bool),
        np.arange(rows, dtype=float),
        np.zeros(rows, np.int64),
        np.zeros(rows, np.int64),
    )
    labels = clustered.fit_predict(features, np.zeros(rows, np.int64))
    # Uncapped, one micro-cluster takes every point.
    assert clustered.diagnostics()["largest_share"] < 0.5
    assert np.unique(labels).size > 1


def test_points_without_spread_keep_the_neighbour_distance() -> None:
    config = Config(denstream=True, detail=2.0)
    # Fractional values, whose mean rounds to a hair off the value itself.
    for points in (np.full((2000, 8), 0.1), np.full((30, 8), 0.3), np.ones((1, 3))):
        epsilon, calibration = auto_epsilon(points, config)
        assert not calibration["epsilon_capped"]
        # neighbour_distance falls back to 1.0 when no two points are apart.
        assert epsilon == calibration["epsilon_uncapped"] == 0.5


def test_radius_on_epsilon_is_accepted() -> None:
    for epsilon, label in [(np.nextafter(0.5, 0), 1), (0.5, 0), (np.nextafter(0.5, 1), 0)]:
        stage = StreamDenStream(Config(denstream=True), epsilon, 10.0, 1)
        stage.insert(one(0.0), 0.0, None, None)
        assert stage.insert(one(1.0), 0.0, None, None)[0] == label


def test_stream_ties_use_lowest_label_in_numpy_shortlist() -> None:
    # Two farther centres first, so numpy's shortlist of the nine tied ones comes back out of order.
    distances = np.array([2.0] * 2 + [1.0] * 9)
    stage = StreamDenStream(Config(denstream=True), 0.5, 10.0, 11)
    for point in np.diag(distances):
        stage.insert(point, 0.0, None, None)
    nearest = np.argpartition(distances, 7)[:8]
    assert stage.insert(np.zeros(11), 0.0, None, None) == (min(nearest), "search", None)


# New points weigh 2^(half-lives since the last rescale), which overflowed when that passed about 1,000 half-lives.
# A gap of 100,000 half-lives must place points as one of 400 does, which a float can still hold.
@pytest.mark.parametrize("mu", [1.0, 10.0])
def test_a_gap_of_many_half_lives_only_fades_the_past(mu: float) -> None:
    config = Config(denstream=True, denstream_mu=mu, denstream_beta=1.0)
    points = np.array([[0.0], [3.0], [0.1], [3.0], [0.1], [9.0], [3.1]])

    def run(gap: float):
        times = np.array([0.0, 1.0, 2.0, gap, gap + 1, gap + 2, gap + 3])
        stage = StreamDenStream(config, 0.5, 1.0, 1)
        placed = [stage.insert(point, now, None, None) for point, now in zip(points, times.tolist(), strict=True)]
        rows = FeatureSet(points, Metric.L2, list("abcdefg"), np.ones(7, bool), times, np.zeros(7, int), np.zeros(7, int))
        batch = BatchDenStream(config.model_copy(update={"denstream_epsilon": 0.5, "denstream_half_life": 1.0}))
        return placed, batch.fit_predict(rows, np.arange(7)).tolist(), stage.weights(), batch.row_weights

    short, long = run(400.0), run(100_000.0)
    assert long[:2] == short[:2]
    assert long[2] == pytest.approx(short[2]) and long[3] == pytest.approx(short[3])


# With pruning off nothing else rescales the weights, so a 1 s half-life used to fail after 1,023 s.
def test_a_long_run_without_pruning_keeps_its_weights_finite() -> None:
    stage = StreamDenStream(Config(denstream=True, denstream_mu=1.0, denstream_beta=1.0), 0.5, 1.0, 1)
    for second in range(3000):
        assert stage.insert(one(3.0 * (second % 5)), float(second), None, None)[0] == second % 5
    # Each cluster gets a point every 5 half-lives, so its weight settles at 1 / (1 - 2^-5) after each one.
    assert stage.weights() == pytest.approx({k: 2.0 ** (k - 4) / (1 - 2.0**-5) for k in range(5)})
