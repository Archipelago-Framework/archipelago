import ast
import re
from collections.abc import Iterator
from functools import lru_cache
from math import isclose, isfinite

import numpy as np

from ... import kernels
from ...encoding.features import DECODE_ERRORS
from ...encoding.genome import EXPRESSION_TREE, decode
from ...records import Evaluation
from .problems import STARTS, Problem

# GP trees above this many nodes are left out: a climb scores every single-node edit, which grows with the tree.
GP_MAX_NODES = 120

# The runner's protected GP operations (gp_tree.py), so trees score exactly as they did in the run.
UNARY = {
    "sin": np.sin,
    "cos": np.cos,
    "exp": lambda x: np.exp(np.clip(x, -60, 60)),
    "log": lambda x: np.log(np.where(np.abs(x) < 1e-12, 1.0, np.abs(x))),
    "neg": np.negative,
    "sqrt": lambda x: np.sqrt(np.abs(x)),
    "square": np.square,
    "abs": np.abs,
}
BINARY = {
    "add": np.add,
    "sub": np.subtract,
    "mul": np.multiply,
    "div": lambda x, y: np.where(np.abs(y) < 1e-12, 1.0, x / np.where(np.abs(y) < 1e-12, 1.0, y)),
    "min": np.minimum,
    "max": np.maximum,
}

_CONSTANT = re.compile(r"(?:(?<=\()|(?<=,)|^)-?\d+(?:\.\d+)?(?:e[+-]\d+)?(?=[,)]|$)")


# The logged tree prints constants to 6 significant digits; the runner logs the exact values separately.
def restore_constants(text: str, corrections: object) -> str:
    if corrections is None:
        return text
    if not isinstance(corrections, list):
        raise TypeError("Invalid GP constant corrections")
    constants = list(_CONSTANT.finditer(text))
    if len(corrections) > len(constants):
        raise ValueError("Too many GP constant corrections")
    parts: list[str] = []
    end = 0
    previous_index = -1
    for correction in corrections:
        if not isinstance(correction, list) or len(correction) != 2:
            raise ValueError("Invalid GP constant correction")
        index, value = correction
        if type(index) is not int or not previous_index < index < len(constants) or type(value) not in (int, float) or not isfinite(value):
            raise ValueError("Invalid GP constant index or value")
        constant = constants[index]
        if format(value, ".6g") != constant.group():
            raise ValueError("GP constant correction does not match the logged tree")
        parts.extend((text[end : constant.start()], repr(float(value))))
        end = constant.end()
        previous_index = index
    parts.append(text[end:])
    return "".join(parts)


# GP trees as nested tuples: (operation, *children) for calls, a str for a variable and a float for a constant.
Tree = tuple | str | float


def _tree(node: ast.expr) -> Tree:
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        return (node.func.id, *map(_tree, node.args))
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
        return -float(node.operand.value)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return float(node.value)
    raise ValueError("Unsupported GP expression")


# Parse only: this never evaluates Python code or resolves attributes.
def _parse(text: str) -> Tree:
    return _tree(ast.parse(text, mode="eval").body)


def _text(tree: Tree) -> str:
    if isinstance(tree, tuple):
        return f"{tree[0]}({','.join(map(_text, tree[1:]))})"
    return tree if isinstance(tree, str) else repr(tree)


def _size(tree: Tree) -> int:
    return 1 + sum(map(_size, tree[1:])) if isinstance(tree, tuple) else 1


def _depth(tree: Tree) -> int:
    return 1 + max(map(_depth, tree[1:]), default=0) if isinstance(tree, tuple) else 0


def _leaves(tree: Tree) -> Iterator[str | float]:
    if isinstance(tree, tuple):
        for child in tree[1:]:
            yield from _leaves(child)
    else:
        yield tree


def _paths(tree: Tree, path: tuple[int, ...] = ()) -> Iterator[tuple[int, ...]]:
    yield path
    if isinstance(tree, tuple):
        for i, child in enumerate(tree[1:], start=1):
            yield from _paths(child, (*path, i))


def _replace(tree: Tree, path: tuple[int, ...], branch: Tree) -> Tree:
    if not path:
        return branch
    assert isinstance(tree, tuple)
    head, *rest = path
    return (*tree[:head], _replace(tree[head], tuple(rest), branch), *tree[head + 1 :])


def gp_problem(snapshot: dict) -> Problem | None:
    x = np.asarray(snapshot["training_x"], dtype=float)
    y = np.asarray(snapshot["training_y"], dtype=float)
    variables = tuple(snapshot["variables"])
    metric = snapshot["metric"]
    invalid = float(snapshot["invalid_fitness"])
    max_depth = int(snapshot["max_depth"])
    names = snapshot["primitives"]
    if (
        x.shape != (y.size, len(variables))
        or y.ndim != 1
        or not y.size
        or not variables
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or any(not isinstance(v, str) or not v.isidentifier() for v in variables)
        or not 1 <= max_depth <= 64
        or metric not in {"rmse", "mse", "mae"}
        or not isfinite(invalid)
        or not names
        or any(name not in UNARY and name not in BINARY for name in names)
    ):
        raise ValueError("Invalid symbolic objective snapshot")
    primitives = {name: 1 if name in UNARY else 2 for name in names}
    terminals = (*variables, "-1", "0", "1")
    columns = {name: x[:, i] for i, name in enumerate(variables)}

    # A random tree in the logged grammar, written as the runner writes them.
    def random_tree(rng: np.random.Generator, depth: int) -> str:
        if depth == 0 or rng.random() < 0.3:
            return str(rng.choice(terminals))
        name = str(rng.choice(tuple(primitives)))
        children = ",".join(random_tree(rng, depth - 1) for _ in range(primitives[name]))
        return f"{name}({children})"

    # Cached per subtree, so scoring an edit only recomputes the path from the edited node to the root.
    @lru_cache(maxsize=400_000)
    def evaluate(tree: Tree) -> np.ndarray | float:
        if isinstance(tree, str):
            return columns[tree]
        if isinstance(tree, float):
            return tree
        operation = UNARY.get(tree[0]) or BINARY[tree[0]]
        return operation(*map(evaluate, tree[1:]))

    @lru_cache(maxsize=200_000)
    def score(tree: Tree) -> float:
        with np.errstate(all="ignore"):
            predictions = evaluate(tree)
            if not np.isfinite(predictions).all():
                return invalid
            residual = predictions - y
            if metric == "mae":
                value = float(np.mean(np.abs(residual)))
            else:
                mse = float(np.mean(residual * residual))
                value = float(np.sqrt(mse)) if metric == "rmse" else mse
        return value if isfinite(value) else invalid

    def edits(tree: Tree, leaves: tuple[str | float, ...]) -> Iterator[Tree]:
        if not isinstance(tree, tuple):
            yield from (leaf for leaf in leaves if leaf != tree)
            return
        name, *children = tree
        yield from ((other, *children) for other, arity in primitives.items() if arity == len(children) and other != name)
        yield from children
        for i, child in enumerate(children):
            for edited in edits(child, leaves):
                yield (name, *children[:i], edited, *children[i + 1 :])

    # Steepest descent over single-node edits anywhere in the tree: swap an operation, promote a branch, swap a leaf.
    @lru_cache(maxsize=20_000)
    def climb(tree: Tree) -> Tree:
        constants = {node for node in _leaves(tree) if isinstance(node, float)}
        leaves = (*variables, -1.0, 0.0, 1.0, *sorted(constants - {-1.0, 0.0, 1.0}))
        current = tree
        while True:
            best = min(edits(current, leaves), key=lambda edit: (score(edit), _text(edit)), default=None)
            if best is None or score(best) >= score(current) - 1e-12:
                return current
            current = best

    if kernels.native is not None:
        kernel = kernels.native.GpKernel(
            [x[:, i].tolist() for i in range(x.shape[1])], y.tolist(), metric, invalid, list(primitives), list(primitives.values()), list(variables)
        )
        score = lru_cache(maxsize=200_000)(kernel.score)
        climb = lru_cache(maxsize=20_000)(kernel.climb)

    # Replace a random branch with a fresh small one, the way subtree mutation does.
    def perturb(tree: Tree, rng: np.random.Generator) -> Tree:
        nodes = list(_paths(tree))
        for _ in range(10):
            path = nodes[int(rng.integers(len(nodes)))]
            kicked = _replace(tree, path, _parse(random_tree(rng, 2)))
            if _depth(kicked) <= max_depth and _size(kicked) <= GP_MAX_NODES:
                return kicked
        return tree

    def locate(row: Evaluation) -> Tree | None:
        if row.genome_encoding != EXPRESSION_TREE:
            return None
        try:
            tree = _parse(restore_constants(decode(row.genome_repr, row.genome_repr_mode, row.genome_encoding), row.gp_exact_constants))
        except (*DECODE_ERRORS, SyntaxError, KeyError, RecursionError, OverflowError, TypeError, ValueError):
            return None
        if _size(tree) > GP_MAX_NODES or not isclose(score(tree), row.fitness, rel_tol=1e-10, abs_tol=1e-9):
            return None
        return climb(tree)

    return Problem(
        "GP",
        "Subtree kick + best single-node edit anywhere in the tree",
        False,
        STARTS,
        lambda rng, _: _parse(random_tree(rng, min(max_depth, 3))),
        perturb,
        climb,
        score,
        _text,
        locate,
    )
