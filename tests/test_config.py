import json
from pathlib import Path

import pytest
from conftest import make_run
from pydantic import ValidationError

from archipelago import AttractorAnalysis, AttractorConfig, ClusterStream, Config, Explainability, ExplainabilityAnalysisUnavailable, cluster_run


def test_config_requires_an_enabled_stage() -> None:
    with pytest.raises(ValidationError, match="enable at least one clustering stage"):
        Config()


@pytest.mark.parametrize("name", ["stream", "birch_thresold"])
def test_unknown_or_misplaced_settings_are_rejected(name: str) -> None:
    with pytest.raises(ValidationError) as error:
        Config(lsh=True, **{name: True})

    assert error.value.errors()[0]["loc"] == (name,)
    assert error.value.errors()[0]["type"] == "extra_forbidden"


@pytest.mark.parametrize("seed", [-1, 2**32])
def test_seed_outside_supported_range_is_rejected(seed: int) -> None:
    with pytest.raises(ValidationError) as error:
        Config(lsh=True, seed=seed)

    assert error.value.errors()[0]["loc"] == ("seed",)


@pytest.mark.parametrize("seed", [0, 2**32 - 1])
@pytest.mark.parametrize("streaming", [False, True])
def test_seed_boundaries_work_in_both_modes(seed: int, streaming: bool) -> None:
    run = make_run(per_island=10, islands=2)
    config = Config(lsh=True, seed=seed)
    if streaming:
        stream = ClusterStream(config)
        stream.cluster(run.rows, run.events)
        result = stream.finish()
    else:
        result = cluster_run(run.rows, run.events, config)

    assert result.clustering.counts.rows_clustered == 20
    assert result.clustering.counts.nodes > 0


def test_attractor_settings_default_and_round_trip() -> None:
    assert Config(lsh=True).attractors == AttractorConfig(enabled=True, min_stall_evaluations=100, coordinate_epsilon=1e-5)
    config = Config.model_validate({"lsh": True, "attractors": {"enabled": False, "min_stall_evaluations": 25, "coordinate_epsilon": 0.01}})
    assert Config.model_validate_json(config.model_dump_json()) == config
    assert config.attractors == AttractorConfig(enabled=False, min_stall_evaluations=25, coordinate_epsilon=0.01)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("min_stall_evaluations", 0),
        ("min_stall_evaluations", 1.5),
        ("min_stall_evaluations", True),
        ("coordinate_epsilon", -0.1),
        ("coordinate_epsilon", float("inf")),
        ("coordinate_epsilon", float("nan")),
        ("extra", 1),
    ],
)
def test_attractor_settings_reject_invalid_values(name: str, value: object) -> None:
    with pytest.raises(ValidationError) as error:
        Config.model_validate({"lsh": True, "attractors": {name: value}})
    assert error.value.errors()[0]["loc"] == ("attractors", name)


def test_attractor_result_examples_round_trip() -> None:
    fixture = Path(__file__).parent / "fixtures" / "attractors-explainability.json"
    examples = json.loads(fixture.read_text())
    for name, raw in examples.items():
        explainability = Explainability.model_validate(raw)
        assert Explainability.model_validate_json(explainability.model_dump_json()) == explainability
        attractors = explainability.attractors
        if name == "legacy":
            assert isinstance(attractors, ExplainabilityAnalysisUnavailable)
        else:
            assert isinstance(attractors, AttractorAnalysis)
            assert bool(attractors.episodes) == (name == "ready")
