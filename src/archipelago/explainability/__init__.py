import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from ..config import Config
from ..models import Explainability, ExplainabilityAnalysisUnavailable, IslandBest, RunInfo
from ..records import Evaluation, RunMeta
from .attractors import analyse_attractors
from .lineage import attribute_lineage
from .migration_outcomes import build_migration_outcomes
from .optima import build_lon
from .rows import LineageRow, lineage_row
from .shapley import attribute_improvement


@dataclass
class Analyses:
    rows: list[LineageRow] = field(default_factory=list)


def add(analyses: Analyses, rows: Sequence[Mapping[str, Any]]) -> None:
    analyses.rows.extend(lineage_row(row) for row in rows)


def finish(
    analyses: Analyses,
    run: RunInfo,
    evaluations: Sequence[Evaluation],
    meta: RunMeta,
    config: Config,
    bests: Sequence[IslandBest],
    pairs: Sequence[tuple[str, str]],
) -> Explainability:
    return Explainability(
        shapley=_result("Shapley analysis", lambda: attribute_improvement(analyses.rows, run)),
        attractors=_result("Attractor analysis", lambda: analyse_attractors(evaluations, meta, config)),
        lineage=_result("Lineage analysis", lambda: attribute_lineage(analyses.rows, bests, meta.island_algorithm_params, run.maximising)),
        lon=_result("LON analysis", lambda: build_lon(meta, evaluations, pairs)),
        migration_outcomes=_result("Migration outcomes", lambda: build_migration_outcomes(meta, evaluations, pairs)),
    )


# A failing analysis must not fail clustering or the other analyses, so we make it unavailable instead.
def _result[T: BaseModel](name: str, compute: Callable[[], T]) -> T | ExplainabilityAnalysisUnavailable:
    try:
        output = compute()
        json.dumps(output.model_dump(), allow_nan=False)
    except Exception as error:  # noqa: BLE001
        return ExplainabilityAnalysisUnavailable(detail=f"{name} unavailable: {error}")
    return output
