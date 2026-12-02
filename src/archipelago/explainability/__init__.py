import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from ..config import Config
from ..models import Explainability, ExplainabilityAnalysisUnavailable, RunInfo
from ..records import Evaluation, RunMeta
from .attractors import analyse_attractors
from .attractors.episodes import EvaluationDeliveries
from .lineage import LineageRow, lineage_row
from .shapley import attribute_improvement


@dataclass
class Analyses:
    shapley: list[LineageRow] = field(default_factory=list)


@dataclass(frozen=True)
class AttractorContext:
    evaluations: Sequence[Evaluation]
    meta: RunMeta
    config: Config
    deliveries: EvaluationDeliveries | None = None


def add(analyses: Analyses, rows: Sequence[Mapping[str, Any]]) -> None:
    analyses.shapley.extend(lineage_row(row) for row in rows)


def finish(analyses: Analyses, run: RunInfo, *, attractor_context: AttractorContext | None = None) -> Explainability:
    shapley = _result("Shapley analysis", lambda: attribute_improvement(analyses.shapley, run))
    if attractor_context is None:
        return Explainability(shapley=shapley)
    attractors = _result(
        "Attractor analysis",
        lambda: analyse_attractors(attractor_context.evaluations, attractor_context.meta, attractor_context.config, attractor_context.deliveries),
    )
    return Explainability(shapley=shapley, attractors=attractors)


# A failing analysis must not fail clustering or the other analyses, so we make it unavailable instead.
def _result[T: BaseModel](name: str, compute: Callable[[], T]) -> T | ExplainabilityAnalysisUnavailable:
    try:
        output = compute()
        json.dumps(output.model_dump(), allow_nan=False)
    except Exception as error:  # noqa: BLE001
        return ExplainabilityAnalysisUnavailable(detail=f"{name} unavailable: {error}")
    return output
