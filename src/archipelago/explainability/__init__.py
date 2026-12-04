import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from ..config import Config
from ..models import Explainability, ExplainabilityAnalysisUnavailable, RunInfo, ShapleyAttribution
from ..records import Evaluation, RunMeta
from .attractors import analyse_attractors
from .lineage import LineageRow, lineage_row
from .shapley import attribute_improvement


@dataclass
class Analyses:
    shapley: list[LineageRow] = field(default_factory=list)


def add(analyses: Analyses, rows: Sequence[Mapping[str, Any]]) -> None:
    analyses.shapley.extend(lineage_row(row) for row in rows)


def shapley_result(analyses: Analyses, run: RunInfo) -> ShapleyAttribution | ExplainabilityAnalysisUnavailable:
    return _result("Shapley analysis", lambda: attribute_improvement(analyses.shapley, run))


def finish(analyses: Analyses, run: RunInfo, evaluations: Sequence[Evaluation], meta: RunMeta, config: Config) -> Explainability:
    return Explainability(
        shapley=shapley_result(analyses, run),
        attractors=_result("Attractor analysis", lambda: analyse_attractors(evaluations, meta, config)),
    )


# A failing analysis must not fail clustering or the other analyses, so we make it unavailable instead.
def _result[T: BaseModel](name: str, compute: Callable[[], T]) -> T | ExplainabilityAnalysisUnavailable:
    try:
        output = compute()
        json.dumps(output.model_dump(), allow_nan=False)
    except Exception as error:  # noqa: BLE001
        return ExplainabilityAnalysisUnavailable(detail=f"{name} unavailable: {error}")
    return output
