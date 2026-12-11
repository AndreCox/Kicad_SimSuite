__version__ = "0.4.10"

import logging

from simsuite.errors import (
    BoardDataError,
    ExtractionError,
    SimSuiteError,
    SimulationConfigError,
    SolverConvergenceError,
    SolverError,
    ValidationError,
)

__all__ = [
    'BoardDataError',
    'ExtractionError',
    'SimSuiteError',
    'SimSuitePlugin',
    'SimulationConfigError',
    'SolverConvergenceError',
    'SolverError',
    'ValidationError',
]

# ---------------------------------------------------------------------------
#  Vendor openEMS bootstrap
# ---------------------------------------------------------------------------
# If openEMS shared libraries + Python wheels were bundled inside the plugin
# (simsuite/vendor/openems/), make them importable *before* any user code runs.
# This is a best-effort convenience: if the vendor dir is empty/missing we
# simply skip — the runtime detection in app/config.py will report
# openems_available=False and the UI falls back to analytical models.
#
# The bundled layout mirrors a standard openEMS install prefix:
#   vendor/openems/lib/              → libopenEMS.so, libCSXCAD.so, …
#   vendor/openems/lib/pythonX.Y/site-packages/  → openEMS/, CSXCAD/
# ---------------------------------------------------------------------------

import os as _os
import sys as _sys
from pathlib import Path as _Path


def _bootstrap_vendor_openems() -> bool:
    """Add bundled vendor libs to sys.path / LD_LIBRARY_PATH if present.

    Returns True *only* if both openEMS and CSXCAD are importable afterwards.
    An empty vendor dir (just .keep) is silently skipped.
    """
    _vendor = _Path(__file__).with_name("vendor") / "openems"
    if not _vendor.is_dir():
        return False

    _lib_dir = _vendor / "lib"
    if not _lib_dir.is_dir():
        return False

    # Python bindings — ABI-tagged (cpython-3XX .so): only a directory
    # whose pythonX.Y tag matches the RUNNING interpreter can ever be
    # imported. An ABI-mismatched bundle must not shadow a working
    # install, so bail out WITHOUT side effects instead of falling back
    # to an arbitrary python* dir.
    _py_tag = f"python{_sys.version_info.major}.{_sys.version_info.minor}"
    _site_pkg = _lib_dir / _py_tag / "site-packages"
    if not _site_pkg.is_dir():
        return False

    # Shared-library search path (Linux: LD_LIBRARY_PATH, macOS: DYLD_LIBRARY_PATH)
    for _ld_key in ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH"):
        _cur = _os.environ.get(_ld_key, "")
        _lib_str = str(_lib_dir)
        if _lib_str not in _cur:
            _os.environ[_ld_key] = f"{_lib_str}:{_cur}" if _cur else _lib_str

    _sp = str(_site_pkg)
    if _sp not in _sys.path:
        _sys.path.insert(0, _sp)

    # Also add the raw lib dir (some builds drop .so files there)
    _lib_str = str(_lib_dir)
    if _lib_str not in _sys.path:
        _sys.path.insert(0, _lib_str)

    # Verify
    try:
        import CSXCAD  # noqa: F401
        import openEMS  # noqa: F401
        return True
    except ImportError:
        return False

_bootstrap_vendor_openems()
del _bootstrap_vendor_openems  # clean up namespace


def _configure_logging() -> None:
    """Send SimSuite diagnostics to stderr once (idempotent).

    KiCad's plugin console captures stderr.  Without a handler, INFO calls
    on module loggers would be silently dropped (WARNING+ still reach
    logging.lastResort).  The format mirrors the historical ``[SimSuite]``
    stdout prints this replaced.
    """
    logger = logging.getLogger("simsuite")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("[SimSuite] %(levelname)s: %(message)s"))
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)


_configure_logging()


def __getattr__(name: str):
    """Lazy-import SimSuitePlugin to avoid hard wx dependency at package import time."""
    if name == 'SimSuitePlugin':
        from simsuite.plugin import SimSuitePlugin
        return SimSuitePlugin
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
