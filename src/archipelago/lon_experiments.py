"""Summarise already completed LON results by controlled design and seed."""

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import StatisticsError, correlation, mean

from .models import Result


@dataclass(frozen=True)
class Design:
    algorithm: str
    maximising: bool
    search_config_id: str
    migration_config_id: str
    topology: str | None
    migration_interval: int | None
    migration_size: int | None
    response_window: int
    mode: str
    reference_method_version: str
    checkpoint_accounting_version: int
    migration_outcome_version: int


@dataclass(frozen=True)
class Instance:
    benchmark: str
    id: str
    landscape_id: str
    reference_method: str


@dataclass
class Measurement:
    run_id: str
    success: bool | None
    bridge_ratio: float | None
    synchronization: int | None
    outcomes: dict[str, int]
    funnel_count: int
    global_incoming_strength: int


def _mean(values: Iterable[int | float | None]) -> float | None:
    observed = [value for value in values if value is not None]
    return mean(observed) if observed else None


def _correlations(points: list[dict], outcomes: list[str]) -> dict[str, dict[str, float | int | None]]:
    result = {}
    for landscape in ("funnel_count", "global_incoming_strength"):
        for response in ("success_rate", "mean_bridge_ratio", "mean_synchronization_generation", *outcomes):
            pairs = [(point[landscape], point[response]) for point in points if point[response] is not None]
            value = None
            if len(pairs) >= 3:
                try:
                    value = correlation(*zip(*pairs, strict=True))
                except StatisticsError:
                    pass  # A constant series has no Pearson correlation.
            result[f"{landscape}/{response}"] = {"instances": len(pairs), "pearson_r": value}
    return result


def summarize(results: Iterable[Result]) -> dict:
    groups: dict[tuple[Design, Instance], dict[int, Measurement]] = defaultdict(dict)
    excluded: dict[str, str] = {}
    duplicate_seeds: set[tuple[Design, Instance, int]] = set()
    seen_runs: set[str] = set()
    for result in results:
        run, lon = result.run, result.lon
        if run.run_id in seen_runs:
            continue
        seen_runs.add(run.run_id)
        if lon is None or lon.trajectory is None or lon.comparison is None or lon.reference is None or lon.experiment is None:
            excluded[run.run_id] = "missing_trajectory_comparison"
            continue
        experiment, trajectory, comparison = lon.experiment, lon.trajectory, lon.comparison
        if experiment.seed is None or not experiment.search_config_id or not experiment.migration_config_id or not experiment.landscape_id:
            excluded[run.run_id] = "missing_seed_or_configuration"
            continue
        signature = Design(
            run.algorithm,
            run.maximising,
            experiment.search_config_id,
            experiment.migration_config_id,
            run.migration_topology,
            trajectory.migration_interval,
            trajectory.migration_size,
            trajectory.nominal_response_window,
            trajectory.mode,
            comparison.reference.method_version,
            1 if trajectory.checkpoint_self_loops is None else 2,
            2 if "retained_same_basin" in comparison.metrics.migration_outcomes else 1,
        )
        instance = Instance(run.benchmark, lon.instance or experiment.landscape_id, experiment.landscape_id, lon.reference.method)
        group = groups[signature, instance]
        seed = experiment.seed
        if seed in group:
            duplicate_seeds.add((signature, instance, seed))
            excluded[group[seed].run_id] = "duplicate_seed_in_design"
            excluded[run.run_id] = "duplicate_seed_in_design"
            continue
        group[seed] = Measurement(
            run.run_id,
            bool(lon.target_evaluations or lon.target_copy_evaluations) if lon.target is not None else None,
            comparison.metrics.bridge_ratio,
            comparison.metrics.synchronization_generation,
            comparison.metrics.migration_outcomes,
            comparison.reference.funnel_count,
            comparison.reference.global_funnel_incoming_strength,
        )

    # Neither entry in a duplicate-seed group counts as an independent replicate.
    for signature, instance, seed in duplicate_seeds:
        del groups[signature, instance][seed]
    cohorts: dict[tuple[Design, tuple[int, ...]], list[dict]] = defaultdict(list)
    summaries = []
    for (signature, instance), replicates in groups.items():
        if not replicates:
            continue
        observations = list(replicates.values())
        if len({(item.funnel_count, item.global_incoming_strength) for item in observations}) != 1:
            raise ValueError(f"Reference metrics differ across seeds for {instance}")
        seed_set = tuple(sorted(replicates))
        categories: Counter[str] = Counter()
        for item in observations:
            categories.update(item.outcomes)
        total = categories.total()
        proportions = {key: count / total if total else None for key, count in sorted(categories.items())}
        point = {
            "funnel_count": observations[0].funnel_count,
            "global_incoming_strength": observations[0].global_incoming_strength,
            "success_rate": _mean(item.success for item in observations),
            "mean_bridge_ratio": _mean(item.bridge_ratio for item in observations),
            "mean_synchronization_generation": _mean(item.synchronization for item in observations),
        }
        summaries.append(
            {
                "design": asdict(signature),
                "instance": asdict(instance),
                "seeds": seed_set,
                **point,
                "runs_with_known_target": sum(item.success is not None for item in observations),
                "runs_with_bridge_ratio": sum(item.bridge_ratio is not None for item in observations),
                "runs_with_synchronization": sum(item.synchronization is not None for item in observations),
                "migration_outcome_counts": dict(sorted(categories.items())),
                "migration_outcome_proportions": proportions,
            }
        )
        cohorts[signature, seed_set].append({**point, **proportions})

    return {
        "instance_summaries": summaries,
        "correlations": [
            {
                "design": asdict(signature),
                "seeds": seeds,
                "instances": len(points),
                "associations": _correlations(
                    points,
                    sorted(
                        {key for point in points for key in point}
                        - {
                            "funnel_count",
                            "global_incoming_strength",
                            "success_rate",
                            "mean_bridge_ratio",
                            "mean_synchronization_generation",
                        }
                    ),
                ),
            }
            for (signature, seeds), points in cohorts.items()
        ],
        "excluded_runs": excluded,
        "duplicate_seed_groups_excluded": len(duplicate_seeds),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+", help="Completed result JSON files")
    args = parser.parse_args()
    output = summarize(Result.model_validate_json(path.read_bytes()) for path in args.results)
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
