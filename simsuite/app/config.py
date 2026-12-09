from __future__ import annotations

import os
import shutil
import sys
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
#  Vendor (bundled) openEMS layout
# ---------------------------------------------------------------------------
_THIS_FILE = Path(__file__).resolve()
# project_root/simsuite/app/config.py  →  project_root/simsuite/
_SUITE_DIR = _THIS_FILE.parent.parent
_VENDOR_PREFIX = _SUITE_DIR / "vendor" / "openems"

_VENDOR_LIB_DIR = _VENDOR_PREFIX / "lib"
_VENDOR_PYTHON: Optional[Path] = None  # resolved lazily


def _resolve_vendor_python() -> Optional[Path]:
    """Find site-packages inside the vendor bundle (first call only)."""
    global _VENDOR_PYTHON
    if _VENDOR_PYTHON is not None:
        return _VENDOR_PYTHON  # already resolved (possibly to False-sentinel)

    lib = _VENDOR_LIB_DIR
    if not lib.is_dir():
        _VENDOR_PYTHON = None
        return None

    py_tag = f"python{sys.version_info.major}.{sys.version_info.minor}"
    sp = lib / py_tag / "site-packages"
    if sp.is_dir():
        _VENDOR_PYTHON = sp
        return sp

    # Fallback: any python* dir
    for candidate in sorted(lib.glob("python*/site-packages")):
        _VENDOR_PYTHON = candidate
        return candidate

    _VENDOR_PYTHON = None
    return None


# ---------------------------------------------------------------------------
#  openEMS installation detection
# ---------------------------------------------------------------------------

def _detect_openems_python() -> Optional[str]:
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
        except ImportError:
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
        except ImportError:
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


def _detect_openems_prefix() -> Optional[str]:
    """Return the openEMS install prefix, or None.

    Vendor bundle takes precedence — but only when it is actually
    populated (see _vendor_bundle_is_populated).
    """
    # Vendor bundle
    if (_VENDOR_PREFIX.is_dir() and _VENDOR_LIB_DIR.is_dir()
            and _vendor_bundle_is_populated()):
        return str(_VENDOR_PREFIX)

    env_prefix = os.environ.get("OPENEMS_PREFIX")
    if env_prefix and Path(env_prefix).is_dir():
        return env_prefix

    for prefix in ["/opt/openems", "/usr/local/openems",
                   str(Path.home() / ".local" / "openems"),
                   "/tmp/openems-build"]:
        p = Path(prefix)
        if (p / "lib").is_dir() and (p / "bin").is_dir():
            return prefix

    return None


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

    # Python bindings
    py_tag = f"python{py_version[0]}.{py_version[1]}"
    sp = prefix / "lib" / py_tag / "site-packages"
    if not sp.is_dir():
        candidates = sorted((prefix / "lib").glob("python*/site-packages"))
        if candidates:
            sp = candidates[0]
    if sp.is_dir():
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
    env_dict = _build_env_for_subprocess(prefix)

    # Apply to *this* process
    lib_dir = str(prefix / "lib")
    if lib_dir not in sys.path:
        sys.path.insert(0, lib_dir)

    # Python site-packages — pick the best match
    sp = _resolve_vendor_python() or prefix / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    if not (sp and sp.is_dir()):
        for candidate in sorted((prefix / "lib").glob("python*/site-packages")):
            sp = candidate
            break
    if sp and sp.is_dir():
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
        import openEMS  # noqa: F401
        import CSXCAD  # noqa: F401
        return True
    except ImportError:
        return False


class SimSuiteConfig:
    """Application configuration — paths, solver settings, openEMS status."""

    def __init__(self):
        # Detect prefix first (vendor-takes-precedence)
        self.openems_prefix: Optional[str] = _detect_openems_prefix()
        self.openems_python: Optional[str] = _detect_openems_python()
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

        # Default simulation settings
        self.default_fdtd_resolution_mm: float = 0.5
        self.default_max_freq_ghz: float = 10.0
        self.default_sim_timeout_s: int = 900
        self.default_mesh_cells_min: int = 10
        self.default_mesh_cells_max: int = 60

        logger.info(
            "SimSuiteConfig: openEMS %s (vendor=%s, prefix=%s, python=%s)",
            "available" if self.openems_available else "NOT available",
            self.openems_is_vendor,
            self.openems_prefix,
            self.openems_python,
        )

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
