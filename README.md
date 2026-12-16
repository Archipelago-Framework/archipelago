# archipelago

**Archipelago** is an explainability platform for distributed (island-model) evolutionary algorithms.

This module is its clustering and analysis engine. Standard search trajectory networks (STNs) are built for a single population and don't scale to large runs. The module builds them for island-model runs with per-island trajectories, migration edges, and genotypic clustering using LSH, BIRCH, DenStream or any combination of them. Its analyses measure how separated the islands are in genome space using MMD with random Fourier features, trace the lineage of each island's best, find the attractors where islands stall, and build a reference local optima network (LON) of the problem with each island's path across it. Runs can be clustered after they finish, or live with the network updating as the run progresses.

## TSP network layout

For symmetric TSP, live updates after warm-up and final results include optional
`search.layout.jaccard_mds` coordinates (x, y, z) in visible node ID order. The graph and its
base projection stay intact. The variance figures describe that base projection.

Each visible cluster contributes the tour nearest its visit-weighted centroid in hashed feature space.
Classical MDS followed by up to 60 metric SMACOF steps fits Jaccard distances between undirected
tour edge sets, including the closing edge. Live fits align to the same warm-up clusters to reduce
rotations and reflections. All three axes share one scale.

The fit requires 3–1,000 visible clusters and usable, distinct tours. A failed eigensolve or a recorded
asymmetric distance matrix disables the layout. Older logs without a matrix use the runner's symmetric
TSP convention.

## Package Installation

Requires Python 3.12+

```bash
pip install git+https://github.com/Archipelago-Framework/archipelago
```

or, in a `uv` project:

```bash
uv add git+https://github.com/Archipelago-Framework/archipelago
```

### Rust Kernels (optional)

Parts of the clustering and analysis are also built in Rust, through the optional `archipelago-kernels` package. They work exactly the same as the Python code and run significantly faster, since they are compiled and spread their work over all CPU cores. `archipelago` uses them when the package is installed and falls back to its Python code otherwise.

The kernels are compiled from source when they are installed, which requires:

- the Rust toolchain, from [rustup](https://rustup.rs)
- a C compiler and linker: `gcc` or `clang` on Linux (`build-essential` on Debian and Ubuntu), the Xcode Command Line Tools on macOS, or the Visual Studio C++ Build Tools on Windows

Then add the `kernels` extra:

```bash
pip install "archipelago[kernels] @ git+https://github.com/Archipelago-Framework/archipelago"
```

or, in a `uv` project:

```bash
uv add "archipelago[kernels] @ git+https://github.com/Archipelago-Framework/archipelago"
```

To check that they are in use:

```bash
python -c "from archipelago import kernels; print(kernels.native is not None)"
```

`ARCHIPELAGO_KERNELS=0` turns installed kernels off, and `RAYON_NUM_THREADS` limits how many CPU cores they use (all of them by default).

## Development

1. Clone the repository:

   ```bash
   git clone https://github.com/Archipelago-Framework/archipelago
   cd archipelago
   ```

2. Install the dependencies:

   ```bash
   uv sync
   ```

   Run `uv sync --extra kernels` to build the Rust kernels too.

3. Install the pre-commit hooks:

   ```bash
   uv run pre-commit install
   ```

## Tests

To run the unit tests:

```bash
uv run pytest
```

If the Rust kernels are installed, `tests/test_kernels.py` checks that each one works exactly the same as the Python code it replaces. Without the kernels installed, those tests are skipped.

To run the whole test suite on the Python code alone, even with the kernels installed:

```bash
ARCHIPELAGO_KERNELS=0 uv run pytest
```

## LICENSE

The project is licensed under the [MIT License](LICENSE).
