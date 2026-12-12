import os

# The optional Rust kernels from the archipelago-kernels package; None runs the pure-Python paths.
try:
    import archipelago_kernels as native
except ImportError:
    native = None

# ARCHIPELAGO_KERNELS=0 turns them off as well if required
if os.environ.get("ARCHIPELAGO_KERNELS") == "0":
    native = None
