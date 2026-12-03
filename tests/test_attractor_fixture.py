import json
from pathlib import Path

from archipelago import AttractorAnalysis, Explainability, Result, cluster_run

FIXTURES = Path(__file__).parent / "fixtures"
RESULT_PATH = FIXTURES / "attractors-result.json"


def example_result(*, empty: bool = False) -> Result:
    """Produce the A1 examples through the package's public batch API."""
    totals = (2,) if empty else (251, 121)
    first_improvement = 2 if empty else 101
    events = [
        {
            "type": "run_start",
            "run_id": "run-20261202T000000Z-00000001",
            "algorithm": "de",
            "benchmark": "attractor-fixture",
            "num_islands": len(totals),
            "datasets": {"maximising": False},
            "migration": {"enabled": False},
        }
    ]
    rows = []
    for island, total in enumerate(totals):
        events.extend(
            [
                {"type": "island_start", "island_id": island, "genome_encoding": "real_vector", "benchmark_params": {"dimension": 2}},
                {
                    "type": "island_end",
                    "island_id": island,
                    "termination_reason": "max_evaluations",
                    "generations_completed": total // 10,
                    "evaluations_total": total,
                },
            ]
        )
        for count in range(1, total + 1):
            node = int(island == 0 and count >= first_improvement)
            rows.append(
                {
                    "island_id": island,
                    "seq": count,
                    "eval_index": count - 1,
                    "generation": count // 10,
                    "t_wall": count + island / 2,
                    "individual_id": f"candidate-{island}-{count}",
                    "parent_ids": [] if count == 1 else [f"candidate-{island}-{count - 1}"],
                    "operator": "init" if count == 1 else "trial",
                    "fitness": 5 + island - node,
                    "genome_encoding": "real_vector",
                    "genome_repr_mode": "full",
                    "genome_hash": f"hash-{node}",
                    "genome_repr": [1.0 - node, 2.0],
                }
            )

    rows.sort(key=lambda row: row["t_wall"])
    result = cluster_run(rows, events, {"birch": True, "birch_threshold": 0.001})
    analysis = result.explainability.attractors
    assert isinstance(analysis, AttractorAnalysis), analysis
    # Runtime depends on the machine. Keep the committed fixture reproducible.
    analysis.elapsed_seconds = result.clustering.elapsed_seconds = 0.0
    return result


def test_produced_and_committed_fixtures_match_the_attractor_contract() -> None:
    examples = json.loads((FIXTURES / "attractors-explainability.json").read_text())
    committed = Result.model_validate_json(RESULT_PATH.read_text())
    produced = example_result()

    expected = AttractorAnalysis.model_validate(examples["ready"]["attractors"])
    assert committed.explainability.attractors == produced.explainability.attractors == expected
    assert committed.run == produced.run

    empty = Result.model_validate_json(example_result(empty=True).model_dump_json())
    assert empty.explainability.attractors == AttractorAnalysis.model_validate(examples["empty"]["attractors"])

    older_result = committed.model_dump()
    older_result["explainability"].pop("attractors")
    assert Result.model_validate(older_result).explainability.attractors == Explainability.model_validate(examples["legacy"]).attractors


if __name__ == "__main__":
    RESULT_PATH.write_text(example_result().model_dump_json(indent=2) + "\n")
