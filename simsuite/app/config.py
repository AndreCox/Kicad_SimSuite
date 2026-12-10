from __future__ import annotations

import logging
import os
import shutil
import sys
from pathlib import Path

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
#  Vendor (bundled) openEMS layout
# ---------------------------------------------------------------------------
_THIS_FILE = Path(__file__).resolve()
# project_root/simsuite/app/config.py  →  project_root/simsuite/
_SUITE_DIR = _THIS_FILE.parent.parent
_VENDOR_PREFIX = _SUITE_DIR / "vendor" / "openems"

_VENDOR_LIB_DIR = _VENDOR_PREFIX / "lib"
_VENDOR_PYTHON: Path | None = None  # resolved lazily


def _bindings_for(prefix: Path, py_version: tuple[int, int]) -> Path | None:
    """Return ``prefix/lib/python<maj>.<min>/site-packages`` when present.

    Cython bindings are ABI-tagged (cpython-3XX .so files): a directory
    whose tag does not match the interpreter can never be imported, so
    callers must gate on an EXACT version match — never fall back to an
    arbitrary ``python*`` directory.
    """
    sp = (prefix / "lib" / f"python{py_version[0]}.{py_version[1]}"
          / "site-packages")
    return sp if sp.is_dir() else None


def _resolve_vendor_python() -> Path | None:
    """Find the vendor bundle's site-packages for the CURRENT interpreter.

    Exact ABI match only (see _bindings_for). An ABI-mismatched vendor
    binding must never shadow a working install — prefix detection falls
    through to the standard search paths instead.
    """
    global _VENDOR_PYTHON
    if _VENDOR_PYTHON is not None:
        return _VENDOR_PYTHON  # already resolved

    sp = _bindings_for(_VENDOR_PREFIX, (sys.version_info.major,
                                        sys.version_info.minor))
    if sp is not None:
        _VENDOR_PYTHON = sp
    return _VENDOR_PYTHON


# ---------------------------------------------------------------------------
#  openEMS installation detection
# ---------------------------------------------------------------------------

def _detect_openems_python() -> str | None:
    """Return the path to a Python interpreter that can `import openEMS`,
    or None if not found.

    Search order:
      1. Vendor (bundled) openEMS
      2. OPENEMS_PYTHON environment variable
      3. System python3 (if openEMS importable)
      4. Common openEMS build prefixes (/opt/openems, /usr/local/openems,
         ~/.local/openems, /tmp/openems-build)
    """
    # 1. Vendor bundle — already bootstrapped by __init__.py
    if _VENDOR_PREFIX.is_dir() and _resolve_vendor_python() is not None:
        import importlib
        try:
            importlib.import_module("openEMS")
            return sys.executable
        except (ImportError, OSError):
            # OSError: bindings .so present but a shared library failed
            # to load (missing libopenEMS.so, bad RUNPATH, …)
            pass

    # 2. Environment variable
    env_python = os.environ.get("OPENEMS_PYTHON")
    if env_python and Path(env_python).is_file():
        return env_python

    # 3. System python3
    python3 = shutil.which("python3")
    if python3:
        try:
            import openEMS  # noqa: F401
            return python3
        except (ImportError, OSError):
            pass

    # 4. Common prefixes
    for prefix in [
        "/opt/openems",
        "/usr/local/openems",
        str(Path.home() / ".local" / "openems"),
        "/tmp/openems-build",
    ]:
        pp = Path(prefix) / "bin" / "python3"
        if pp.is_file():
            return str(pp)

    return None


def _vendor_bundle_is_populated() -> bool:
    """True when the vendor bundle actually contains files.

    An empty ``vendor/openems/lib`` placeholder (the tracked README stub,
    or a partially cleaned bundle) must NOT shadow a working system/user
    install — see the bundle README: the vendor copy is used *when
    populated*.
    """
    try:
        return any(_VENDOR_LIB_DIR.iterdir())
    except OSError:
        return False


def _standard_prefixes() -> list[str]:
    """Standard openEMS install prefixes, in search order."""
    return [
        "/opt/openems",
        "/usr/local/openems",
        str(Path.home() / ".local" / "openems"),
        "/tmp/openems-build",
    ]


def _detect_openems_prefix() -> str | None:
    """Return the openEMS install prefix, or None.

    The vendor bundle takes precedence only when it is populated AND its
    Python bindings match the running interpreter's ABI — an
    ABI-mismatched bundle (e.g. python3.11 bindings in a 3.12 venv) must
    not shadow a working install.  Standard prefixes are scanned in
    order; a candidate whose bindings match the current ABI is preferred
    over one that merely has lib+bin.
    """
    cur = (sys.version_info.major, sys.version_info.minor)

    # Vendor bundle (ABI-gated)
    if (_VENDOR_PREFIX.is_dir() and _VENDOR_LIB_DIR.is_dir()
            and _vendor_bundle_is_populated()
            and _bindings_for(_VENDOR_PREFIX, cur) is not None):
        return str(_VENDOR_PREFIX)

    env_prefix = os.environ.get("OPENEMS_PREFIX")
    if env_prefix and Path(env_prefix).is_dir():
        return env_prefix

    # Standard prefixes: prefer ABI-matching bindings, else first lib+bin.
    fallback = None
    for prefix in _standard_prefixes():
        p = Path(prefix)
        if not ((p / "lib").is_dir() and (p / "bin").is_dir()):
            continue
        if _bindings_for(p, cur) is not None:
            return prefix
        if fallback is None:
            fallback = prefix
    return fallback


def _build_env_for_subprocess(prefix: str | Path,
                              py_version: tuple[int, int] | None = None,
                              ) -> dict[str, str]:
    """Return an environment dict suitable for subprocess.Popen() / run()
    that makes `import openEMS` / `import CSXCAD` work for *any* child
    Python, not just the currently running interpreter.

    ``py_version`` selects which ``lib/python<maj><min>/site-packages``
    directory goes on PYTHONPATH — it must describe the CHILD interpreter,
    since Cython bindings are ABI-tagged (a 3.11 child cannot load
    cpython-312 .so files). Defaults to the parent's version, which is
    correct for the common case (run() spawns sys.executable).
    """
    env = os.environ.copy()
    prefix = Path(prefix)
    if py_version is None:
        py_version = (sys.version_info.major, sys.version_info.minor)

    # Shared-library search path
    lib_dir = str(prefix / "lib")
    for ld_key in ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH"):
        cur = env.get(ld_key, "")
        if lib_dir not in cur.split(os.pathsep):
            env[ld_key] = f"{lib_dir}:{cur}" if cur else lib_dir

    # Python bindings — ABI-tagged: only the site-packages directory
    # matching the CHILD interpreter's version can ever be imported by
    # it.  No "any python*" fallback: a mismatched directory would put
    # unloadable cpython-3XX .so files on the child's path (and shadow
    # the correct install).
    sp = _bindings_for(prefix, py_version)
    if sp is not None:
        sp_str = str(sp)
        pypath = env.get("PYTHONPATH", "")
        if sp_str not in pypath.split(os.pathsep):
            env["PYTHONPATH"] = f"{sp_str}:{pypath}" if pypath else sp_str

    # Also add raw lib dir (some builds drop .so files there)
    raw_lib = str(prefix / "lib")
    if raw_lib not in env.get("PYTHONPATH", "").split(os.pathsep):
        env["PYTHONPATH"] = f"{raw_lib}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else raw_lib

    return env


def configure_openems_env(prefix: str | Path) -> bool:
    """Configure sys.path / os.environ so that `import openEMS` and
    `import CSXCAD` work.

    Returns True if both packages import successfully.
    """
    prefix = Path(prefix)

    # Apply to *this* process
    lib_dir = str(prefix / "lib")
    if lib_dir not in sys.path:
        sys.path.insert(0, lib_dir)

    # Python site-packages — exact ABI match only. A pythonX.Y directory
    # tagged for a different interpreter can never be imported here;
    # falling back to one would shadow the working install.
    sp = _bindings_for(prefix, (sys.version_info.major,
                                sys.version_info.minor))
    if sp is not None:
        sp_str = str(sp)
        if sp_str not in sys.path:
            sys.path.insert(0, sp_str)

    # LD_LIBRARY_PATH for this process
    ld_key = "LD_LIBRARY_PATH"
    cur = os.environ.get(ld_key, "")
    if lib_dir not in cur.split(os.pathsep):
        os.environ[ld_key] = f"{lib_dir}:{cur}" if cur else lib_dir

    # Verify
    try:
        import CSXCAD  # noqa: F401
        import openEMS  # noqa: F401
        return True
    except (ImportError, OSError):
        return False


class SimSuiteConfig:
    """Application configuration — paths, solver settings, openEMS status."""

    def __init__(self):
        self.refresh_openems()

        # Default simulation settings
        self.default_fdtd_resolution_mm: float = 0.5
        self.default_max_freq_ghz: float = 10.0
        self.default_sim_timeout_s: int = 900
        self.default_mesh_cells_min: int = 10
        self.default_mesh_cells_max: int = 60

    def refresh_openems(self) -> None:
        """(Re-)detect openEMS availability and the bundled-prefix flag.

        Safe to call more than once: after a runtime dependency install
        (the EM panel offers h5py point-of-use) the fresh imports pick up
        the user deps dir that ``install_missing()`` added to sys.path,
        flipping ``openems_available`` without a KiCad restart.
        """
        # Detect prefix first (vendor-takes-precedence)
        self.openems_prefix: str | None = _detect_openems_prefix()
        self.openems_python: str | None = _detect_openems_python()
        self.openems_available: bool = self.openems_python is not None

        if not self.openems_available and self.openems_prefix:
            # Try to configure from the detected prefix
            self.openems_available = configure_openems_env(self.openems_prefix)
            if self.openems_available:
                self.openems_python = sys.executable

        # Pre-compute the subprocess env so callers don't have to re-derive it
        self._subprocess_env: dict[str, str] | None = None
        if self.openems_prefix and self.openems_available:
            self._subprocess_env = _build_env_for_subprocess(self.openems_prefix)

        # Whether we're using the bundled vendor copy
        self.openems_is_vendor: bool = (
            self.openems_prefix is not None
            and Path(self.openems_prefix) == _VENDOR_PREFIX
        )

        logger.info(
            "SimSuiteConfig: openEMS %s (vendor=%s, prefix=%s, python=%s)",
            "available" if self.openems_available else "NOT available",
            self.openems_is_vendor,
            self.openems_prefix,
            self.openems_python,
        )

    def openems_unavailable_reason(self) -> str:
        """Short reason string for the EM panel when openEMS is unavailable.

        Distinguishes the h5py case — openEMS.pyx imports h5py at module
        init, and h5py is an OPTIONAL_DEPS entry that is never
        auto-installed — from generic absence, so the indicator can show
        an actionable hint instead of a bare ✗.  The full exception text
        is captured in ``_openems_import_error`` for
        :meth:`openems_diagnostics`; an OSError (bindings .so found but a
        shared library missing) is reported separately from an ImportError.
        """
        try:
            import openEMS  # noqa: F401
        except ImportError as exc:
            if "h5py" in str(exc):
                return "h5py missing"
            self._openems_import_error = f"{type(exc).__name__}: {exc}"
            return "openEMS import error"
        except Exception as exc:  # OSError (.so load) and anything else
            self._openems_import_error = f"{type(exc).__name__}: {exc}"
            return "openEMS load error"
        self._openems_import_error = None
        return "analytical only"

    def openems_diagnostics(self) -> str:
        """Multi-line detail for the EM panel log when openEMS is down.

        Call after :meth:`openems_unavailable_reason` so the captured
        import/load exception is included.  Surfaces exactly what the
        user's interpreter sees — the difference between "works in my
        harness" and "fails inside KiCad" is almost always one of these
        lines (prefix, ABI, h5py visibility).
        """
        err = getattr(self, "_openems_import_error", None)
        lines = [
            f"  prefix: {self.openems_prefix}",
            f"  python: {self.openems_python} (running {sys.version.split()[0]})",
            f"  vendor bundle: {'yes' if self.openems_is_vendor else 'no'}",
            f"  import error: {err or '(none captured)'}",
        ]
        try:
            import h5py
            lines.append(f"  h5py: {h5py.__version__} @ {h5py.__file__}")
        except Exception as exc:
            lines.append(f"  h5py: UNAVAILABLE ({type(exc).__name__}: {exc})")
        return "\n".join(lines)

    def subprocess_env(self, py_version: tuple[int, int] | None = None,
                       ) -> dict[str, str] | None:
        """Return an env dict for subprocess.Popen() that makes openEMS
        importable in the CHILD interpreter, or None if openEMS is not
        available.

        ``py_version`` (major, minor) should describe the child when it
        differs from the parent — Cython bindings are ABI-tagged. When the
        child is sys.executable (the run() default) omit it.
        """
        if py_version is None:
            return self._subprocess_env
        if not self.openems_prefix:
            return None
        return _build_env_for_subprocess(self.openems_prefix, py_version)

    def ensure_openems(self) -> bool:
        """Try to make openEMS importable. Returns True on success."""
        if self.openems_available:
            return True
        if self.openems_prefix:
            self.openems_available = configure_openems_env(self.openems_prefix)
        else:
            self.openems_prefix = _detect_openems_prefix()
            if self.openems_prefix:
                self.openems_available = configure_openems_env(self.openems_prefix)
        if self.openems_available:
            self.openems_python = _detect_openems_python()
            self._subprocess_env = (
                _build_env_for_subprocess(self.openems_prefix)
                if self.openems_prefix else None
            )
        return self.openems_available


# Global singleton
config = SimSuiteConfig()
