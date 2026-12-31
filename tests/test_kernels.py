import numpy as np
import pytest

from archipelago import kernels
from archipelago.analyses.optima import gp
from archipelago.analyses.optima.tour import tour_problem
from archipelago.encoding.features import ExpressionTreeAdapter, PermutationAdapter
from archipelago.encoding.hashing import MinHasher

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
