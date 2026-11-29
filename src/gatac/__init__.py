"""
GATAC - GPU-accelerated ATAC-seq processing toolkit.

Public API:
    - io: Fragment files (reading, writing, conversion)
    - pp: Preprocessing functions
    - dr: Dimensionality reduction
    - peak: Peak calling and marker peaks
    - motif: Motif enrichment and chromVAR
    - tobias: TOBIAS footprinting and differential TF binding
    - pl: Plotting
    - gpu: GPU helpers for code built on GATAC

Installed extensions (packages with a ``gatac.ext`` entry point) are reached
as ``gatac.<name>``, imported on first use; see :func:`extensions`.
"""

import importlib
import logging
import os
from importlib.metadata import EntryPoint, entry_points, version
from typing import TYPE_CHECKING

# QUIRK(libcudf / kvikio): libcudf opens the first file before defaulting KvikIO to POSIX,
# probing cuFile/GPUDirect Storage for seconds on nodes without it; set it up front.
os.environ.setdefault("KVIKIO_COMPAT_MODE", "ON")
# QUIRK(kvikio 26.10): direct I/O writes fail with illegal memory access on WSL2
# (via cuDF to_csv/to_parquet); keep page-cache writes as before 26.10.
os.environ.setdefault("KVIKIO_AUTO_DIRECT_IO_WRITE", "OFF")

_SUBMODULES = ("io", "pp", "dr", "peak", "motif", "tobias", "pl", "gpu")

if TYPE_CHECKING:
    from . import dr, gpu, io, motif, peak, pl, pp, tobias

__version__ = version("gatac")
__all__ = ["io", "pp", "dr", "peak", "motif", "tobias", "pl", "gpu", "extensions", "set_verbosity"]


def extensions() -> dict[str, EntryPoint]:
    """
    Installed GATAC extensions, by the name they are reached at (``gatac.<name>``).

    Examples
    --------
    >>> import gatac as ga
    >>> ga.extensions()
    {'chromafold': EntryPoint(name='chromafold', value='gatac_chromafold', group='gatac.ext')}
    """
    return {ep.name: ep for ep in entry_points(group="gatac.ext")}


def __getattr__(name: str):
    if name in _SUBMODULES:
        return importlib.import_module(f".{name}", __name__)
    ep = extensions().get(name) if not name.startswith("_") else None
    if ep is None:
        raise AttributeError(f"module 'gatac' has no attribute {name!r}")
    module = ep.load()
    globals()[name] = module
    return module


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_SUBMODULES) | set(extensions()))


class _DefaultHandler(logging.StreamHandler):
    """GATAC's messages on stderr, while the root logger has no handler of its own."""

    def emit(self, record: logging.LogRecord) -> None:
        if not logging.getLogger().handlers:
            super().emit(record)


_logger = logging.getLogger("gatac")
_logger.setLevel(logging.INFO)
_handler = _DefaultHandler()
_handler.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s", datefmt="%H:%M:%S"))
_logger.addHandler(_handler)


def set_verbosity(level: str | int) -> None:
    """
    Set the logging verbosity for all GATAC submodules.

    Parameters
    ----------
    level
        A standard logging level name (``"DEBUG"``, ``"INFO"``,
        ``"WARNING"``, ``"ERROR"``) or the corresponding integer constant.

    Examples
    --------
    >>> import gatac
    >>> gatac.set_verbosity("DEBUG")  # show all messages
    >>> gatac.set_verbosity("WARNING")  # silence info messages
    """
    if isinstance(level, str):
        level = getattr(logging, level.upper())
    logging.getLogger("gatac").setLevel(level)
