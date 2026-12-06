"""Root-edit local search over the runner's logged symbolic regression grammar."""

import ast
import re
from functools import lru_cache
from math import isfinite

import numpy as np

from .standard_lons import steepest

_CONSTANT = re.compile(r"(?:(?<=\()|(?<=,)|^)-?\d+(?:\.\d+)?(?:e[+-]\d+)?(?=[,)]|$)")


def restore_constants(point: str, corrections: object) -> str:
    """Restore the evaluated constants without changing the STN's prefix tree."""
    if corrections is None:
        return point
    if not isinstance(corrections, list):
        raise TypeError("Invalid GP constant corrections")
    constants = list(_CONSTANT.finditer(point))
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
        parts.extend((point[end : constant.start()], repr(float(value))))
        end = constant.end()
        previous_index = index
    parts.append(point[end:])
    return "".join(parts)


# The runner logs both the allowed grammar and its training matrix. These
# protected operations implement the runner's GP scoring contract (gp_tree.py).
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


class SymbolicSearch:
    maximising = False
    description = "Symbolic regression · best root primitive substitution, child hoist, or root terminal replacement"

    def __init__(self, metadata: dict):
        self.x = np.asarray(metadata["training_x"], dtype=float)
        self.y = np.asarray(metadata["training_y"], dtype=float)
        self.variables = tuple(metadata["variables"])
        self.metric = metadata["metric"]
        self.invalid = float(metadata["invalid_fitness"])
        self.max_depth = int(metadata["max_depth"])
        names = metadata["primitives"]
        if (
            self.x.shape != (self.y.size, len(self.variables))
            or self.y.ndim != 1
            or not self.y.size
            or not self.variables
            or not np.isfinite(self.x).all()
            or not np.isfinite(self.y).all()
            or any(not isinstance(v, str) or not v.isidentifier() for v in self.variables)
            or not 1 <= self.max_depth <= 64
            or self.metric not in {"rmse", "mse", "mae"}
            or not isfinite(self.invalid)
            or not names
            or any(n not in UNARY and n not in BINARY for n in names)
        ):
            raise ValueError("Invalid symbolic objective snapshot")
        self.primitives = {name: 1 if name in UNARY else 2 for name in names}
        self.terminals = (*self.variables, "-1", "0", "1")
        self.columns = {name: self.x[:, i] for i, name in enumerate(self.variables)}
        self.score = lru_cache(maxsize=16000)(self._score)
        self.climb = lru_cache(maxsize=7000)(self._climb)

    def parse(self, point: str) -> ast.expr:
        # Parse only. This never evaluates Python code or resolves attributes.
        return ast.parse(point, mode="eval").body

    def _evaluate(self, node: ast.expr):
        if isinstance(node, ast.Name):
            return self.columns[node.id]
        if isinstance(node, ast.Constant) and type(node.value) in (float, int) and isfinite(node.value):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
            return -self._evaluate(node.operand)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            symbol = node.func.id
            if len(node.args) == self.primitives.get(symbol):
                operation = UNARY.get(symbol) or BINARY[symbol]
                return operation(*(self._evaluate(arg) for arg in node.args))
        raise ValueError("Unsupported GP expression")

    def _score(self, point: str) -> float:
        with np.errstate(all="ignore"):
            predictions = self._evaluate(self.parse(point))
            if not np.isfinite(predictions).all():
                return self.invalid
            residual = predictions - self.y
            if self.metric == "mae":
                score = float(np.mean(np.abs(residual)))
            else:
                mse = float(np.mean(residual * residual))
                score = float(np.sqrt(mse)) if self.metric == "rmse" else mse
        return score if isfinite(score) else self.invalid

    def _better(self, point: str) -> str | None:
        root = self.parse(point)
        if isinstance(root, ast.Call) and isinstance(root.func, ast.Name):
            children = [ast.get_source_segment(point, child) for child in root.args]
            if any(child is None for child in children):
                raise ValueError("Missing symbolic child")
            arguments = ",".join(children)
            neighbours = [*children, *(f"{name}({arguments})" for name, arity in self.primitives.items() if arity == len(children))]
        else:
            neighbours = self.terminals
        best = min(neighbours, key=lambda p: (self.score(p), p))
        return best if self.score(best) < self.score(point) - 1e-12 else None

    def _climb(self, point: str) -> str:
        return steepest(point, self._better)

    @staticmethod
    def identify(point: str) -> str:
        from hashlib import sha256

        return "tree:" + sha256(point.encode()).hexdigest()

    def _tree(self, rng: np.random.Generator, depth: int) -> str:
        if depth == 0 or rng.random() < 0.3:
            return str(rng.choice(self.terminals))
        name = str(rng.choice(tuple(self.primitives)))
        children = ",".join(self._tree(rng, depth - 1) for _ in range(self.primitives[name]))
        return f"{name}({children})"

    def start(self, rng: np.random.Generator) -> str:
        return self._tree(rng, min(self.max_depth, 3))

    def perturb(self, point: str, rng: np.random.Generator) -> str:
        # Independent perturbations stay in the logged grammar and depth limit.
        stack = [(self.parse(point), 0)]
        while stack:
            node, depth = stack.pop()
            if depth >= self.max_depth:
                return self.start(rng)
            if isinstance(node, ast.Call):
                stack.extend((child, depth + 1) for child in node.args)
        name = str(rng.choice(tuple(self.primitives)))
        return f"{name}({point})" if self.primitives[name] == 1 else f"{name}({point},{rng.choice(self.terminals)})"
