# Attractor integration fixture

[attractors-result.json](attractors-result.json) is a complete `Result` from `cluster_run`. It contains one completed stall, two censored stalls, a shared location on two islands, and a drawable transition on island 0. Timing fields are set to zero for fixture comparisons.

[test_attractor_fixture.py](../test_attractor_fixture.py) compares the generated result with the ready, empty, and older-result cases in [attractors-explainability.json](attractors-explainability.json). Regenerate the complete fixture and run the checks from the package root.

```bash
uv run --locked python tests/test_attractor_fixture.py
uv run --locked pytest
uv run --locked ruff check .
uv run --locked ruff format --check .
```

The verified package tree contains this fixture and the A7 resource limits on top of `e4292c9cf227e8f2a9481293a3b957eb72584cae`. Pin the commit containing the fixture and limits when integrating the backend.

## Profiling evidence

Runner revision `523e701368b657d8dff2da3467dad625eb5de807` produced run `run-20261202T094121Z-ff9f557e` with the `DE_Rastrigin` preset, seed 14, and stagnation termination disabled. The run logged 99,725 evaluations across five islands in 10 dimensions. The package profile used LSH, the default 100-evaluation stall threshold, and `coordinate_epsilon=0.00001`. Timings are from Python 3.12.3 on x86-64 with one BLAS thread.

| Mode | Time to build final result | Attractor computation | Attractor JSON | Gzipped attractor JSON |
| --- | ---: | ---: | ---: | ---: |
| Batch | 14.64 s | 0.95 s | 191 kB | 30 kB |
| Streaming | 12.86 s | 1.21 s | 191 kB | 30 kB |

The streamed final-result time begins at `finish()`. Stream ingestion took 5.60 s, and the attractor computation column includes the replay checks performed during ingestion. Both modes produced identical attractor data after removing elapsed time, with 117 episodes and 92 locations.

Stress inputs used five islands, a strict improvement on every evaluation, and a stall threshold of one. A 20,000-evaluation 10D case produced 19,995 locations and 33.2 MB of attractor JSON before the limits. A 5,000-evaluation 64D case with a fixed first coordinate took 6.00 s before the limits. With the limits, a 5,000-evaluation 10D case with spread-out positions still produced 4,995 locations and 8.2 MB of JSON in 0.54 s. The 64D case exceeded the work limit in 0.69 s.

The package permits up to 5,000 qualifying episodes and 100 million coordinate checks during continuous matching. Exceeding either limit returns an `unavailable` attractor result while the final clustering and Shapley results remain available.

The smaller runner capture `run-20261202T092315Z-e3002321` verified migration with 456 evaluations, including 14 migrant evaluations. One migrant closed a 16-evaluation stall on island 2 at elapsed evaluation 27. Batch and streamed results matched after removing elapsed time.
