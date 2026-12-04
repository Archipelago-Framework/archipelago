"""Resolve the stock Runner instances recorded before landscape snapshots existed."""

from functools import cache
from importlib.resources import files
from json import loads
from typing import Any


@cache
def _catalog() -> list[dict[str, Any]]:
    return loads(files("archipelago").joinpath("data", "reference_instances.json").read_text(encoding="utf-8"))


def reference_instance(benchmark: str, params: dict[str, Any], algorithm: dict[str, Any], instance: str | None) -> dict[str, Any] | None:
    for entry in _catalog():
        if entry["benchmark"] != benchmark:
            continue
        asset = entry.get("instance_sha256")
        if asset is not None and instance != asset:
            continue
        if asset is None and instance is not None:
            continue
        if asset is None:
            if params != entry["params"]:
                continue
        elif (
            any(params.get(key) != value for key, value in entry["params"].items() if key not in {"instance_file", "csv_path"})
            or params.keys() - entry["params"].keys()
        ):
            continue
        if "grammar" in entry and (algorithm.get("function_set") != entry["grammar"] or algorithm.get("max_depth") != entry["max_depth"]):
            continue
        return entry
    return None
