# archipelago-kernels

Optional Rust kernels for the [archipelago](https://github.com/Archipelago-Framework/archipelago) module, providing compiled versions of parts of its clustering and analysis. They work exactly the same as the module's Python code and run significantly faster.

`archipelago` checks whether this package can be imported. If it can, the parts that have a kernel use it; if not, the module runs its own Python version. Setting `ARCHIPELAGO_KERNELS=0` forces it to use the Python code even when the kernels are installed.

The kernels are written with [PyO3](https://pyo3.rs), which lets Python call Rust functions, and built with [maturin](https://www.maturin.rs), which packages them as an ordinary Python package.

| File | What it speeds up |
|---|---|
| `src/optima/tsp/climb.rs` | Best-improvement 2-opt for TSP tours in the Optima analysis (`analyses/optima/tour.py`) |
| `src/optima/gp/` | The GP local search the Optima analysis uses to build a run's reference LON (`analyses/optima/gp.py`) |
| `src/encoding/features.rs` | The features GP trees and TSP tours are clustered on (`encoding/features.py`) |
| `src/encoding/hashing.rs` | Feature hashing and the MinHash keys of the LSH stage (`encoding/hashing.py`) |
| `src/search/denstream/` | Batch and streaming DenStream updates, fading and pruning. Rust tries a clear nearest centre first. NumPy handles ties, fallback ordering and all radius decisions (`search/stages/denstream.py`). |
| `src/numeric.rs` | Sums done in the same order as numpy |

## Package Installation

See "Rust Kernels" under "Package Installation" in the module's [README](../README.md).

## Development

1. Install the Rust toolchain from [rustup](https://rustup.rs).

2. From the module's repository, build the kernels into its virtual environment:

   ```bash
   uv sync --extra kernels
   ```

3. After making any changes to the Rust code, rebuild them:

   ```bash
   uv sync --extra kernels --reinstall-package archipelago-kernels
   ```

When changing a kernel, change the Python code it mirrors in the same way, so both versions keep working exactly the same.

## LICENSE

The project is licensed under the [MIT License](../LICENSE).
