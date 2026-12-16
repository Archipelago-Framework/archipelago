import json
import logging
from collections.abc import Callable, Mapping, Sequence
from functools import cache

from pydantic import BaseModel

from ..config import Config
from ..errors import AnalysisError
from ..models import Analyses, Divergence, IslandBest, RunInfo, Unavailable
from ..records import Evaluation, RunMeta
from .ancestry import lineage_graph
from .attractors import analyse_attractors
from .attribution import attribute_improvement
from .convergence import convergence
from .lineage import attribute_lineage
from .migration_outcomes import build_migration_outcomes
from .optima import build_optima

logger = logging.getLogger(__name__)


def run_analyses(
    run: RunInfo,
    evaluations: Sequence[Evaluation],
    meta: RunMeta,
    config: Config,
    bests: Mapping[int, IslandBest],
    pairs: Sequence[tuple[str, str]],
    divergence: Callable[[], Divergence],
) -> Analyses:
    # Attribution and lineage start from the same parent graph, built once; an error building it makes both unavailable.
    graph = cache(lambda: lineage_graph(evaluations))
    summaries, ends = list(meta.generation_summaries.values()), list(meta.island_ends.values())
    return Analyses(
        convergence=_result("Convergence", lambda: convergence(summaries, run.maximising, ends)),
        divergence=_result("Divergence", divergence),
        attribution=_result("Attribution", lambda: attribute_improvement(graph(), run)),
        lineage=_result("Lineage analysis", lambda: attribute_lineage(evaluations, graph(), bests, meta.island_algorithm_params, run.maximising)),
        attractors=_result("Attractor analysis", lambda: analyse_attractors(evaluations, meta, config)),
        optima=_result("Optima analysis", lambda: build_optima(meta, evaluations, pairs)),
        migration_outcomes=_result("Migration outcomes", lambda: build_migration_outcomes(meta, evaluations, pairs)),
    )


# A failing analysis must not fail clustering or the other analyses, so we make it unavailable instead.
def _result[T: BaseModel](name: str, compute: Callable[[], T]) -> T | Unavailable:
    try:
        output = compute()
    except AnalysisError as error:
        return Unavailable(detail=str(error))
    except Exception:
        logger.exception("%s failed", name)
        return Unavailable(detail=f"{name} ran into an unexpected error.")
    try:
        json.dumps(output.model_dump(), allow_nan=False)
    except ValueError:
        logger.exception("%s produced values JSON can't hold", name)
        return Unavailable(detail=f"{name} produced values that can't be saved.")
    return output
