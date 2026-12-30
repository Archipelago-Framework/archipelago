import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

# The optional Rust kernels from the archipelago-kernels package; None runs the pure-Python paths.
try:
    import archipelago_kernels as native
except ImportError:
    native = None

# ARCHIPELAGO_KERNELS=0 turns them off as well if required
if os.environ.get("ARCHIPELAGO_KERNELS") == "0":
    native = None


def find(name: str) -> Any | None:
    kernel = getattr(native, name, None)
    if kernel is None and native is not None:
        logger.warning("archipelago-kernels has no %s, so the Python fallback runs instead. Update the package to use the Rust kernel.", name)
    return kernel
