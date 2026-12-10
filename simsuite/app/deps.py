"""Runtime dependency bootstrap for KiCad SimSuite.

KiCad PCM packages ship as pure Python; heavy third-party dependencies
(kipy, numpy, scipy, ...) are not bundled in the package.  On first run
SimSuite installs whatever is missing with pip into a *user-writable*
cache directory and appends it to ``sys.path`` — the system Python and
KiCad itself are never modified.

This module is deliberately wx-free so the bootstrap logic can be
exercised headlessly (see ``tests/test_deps.py``).  The interactive
dialogs live in the UI layer (``simsuite.plugin`` / ``simsuite.ui``).

Layout of the cache directory (platform-appropriate, overridable with
the ``SIMSUITE_DEPS_DIR`` environment variable for testing):

- Linux:   ``~/.local/share/kicad/simsuite/_deps`` (honors XDG_DATA_HOME)
- macOS:   ``~/Library/Application Support/kicad/simsuite/_deps``
- Windows: ``%LOCALAPPDATA%\\kicad\\simsuite\\_deps``
"""
from __future__ import annotations

import contextlib
import importlib.util
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

log = logging.getLogger(__name__)

# pip distribution name -> module import name (only where they differ).
# matplotlib probes the WXAgg backend submodule, not just the top-level
# package: Fedora's python3-matplotlib rpm ships 89 backend files but ZERO
# backend_wx* files, and KiCad's embedded interpreter resolves that rpm copy
# (user site invisible) — a presence-only check passed while
# `from matplotlib.backends.backend_wxagg import FigureCanvasWxAgg` died.
_IMPORT_NAMES: dict[str, str] = {
    "kicad-python": "kipy",
    "scikit-rf": "scikit_rf",
    "protobuf": "google.protobuf",
    "matplotlib": "matplotlib.backends.backend_wxagg",
}

#: Version-pinned dependencies (pip name -> PEP 444 specifier).
#: kipy (kicad-python) 0.7.x declares ``protobuf>=5.29,<6``,
#: ``pynng>=0.9,<0.10.0`` and ``jsonschema>=4.23,<5``.  Stale system copies
#: (Fedora ships a python3-protobuf 3.19.6 rpm in system site-packages)
#: satisfy a presence-only check but break kipy's generated protobuf code
#: at import time (``cannot import name 'runtime_version'``), so the
#: bootstrap verifies versions and pip-installs with these pins.
_REQ_SPECS: dict[str, str] = {
    "protobuf": ">=5.29,<6",
    "pynng": ">=0.9,<0.10.0",
    "jsonschema": ">=4.23,<5",
}

#: Hard requirements — the plugin cannot start without these.
REQUIRED_DEPS: list[str] = [
    "kicad-python",  # imports as `kipy`
    "numpy",
    "scipy",
    "shapely",
    "matplotlib",
    "pynng",         # kicad-python IPC transport
    "protobuf",      # imports as google.protobuf
    "jsonschema",
]

#: Optional — features degrade gracefully without these (lazy imports).
#: Never auto-installed at startup; users can add them manually if desired.
#: h5py IS offered point-of-use: the EM panel's Run button triggers a
#: one-click install when an FDTD mode needs it (see em_sim_panel).
OPTIONAL_DEPS: list[str] = [
    "scikit-rf",     # imports as scikit_rf (S-parameter analysis)
    "h5py",          # openEMS bindings import it at module init — FDTD hard prereq
    "vtk",
]

# NOTE: wxPython is provided by KiCad itself (or by the system Python for
# standalone `python -m simsuite` use) and is intentionally NOT bundled.

_MARKER_NAME = ".simsuite-deps.json"
_INSTALL_TIMEOUT_S = 1800
_PROBE_TIMEOUT_S = 20


def import_name(pip_name: str) -> str:
    """Map a pip distribution name to the module name it provides."""
    return _IMPORT_NAMES.get(pip_name, pip_name.replace("-", "_"))


def deps_dir() -> Path:
    """User-writable directory where bootstrapped packages are installed."""
    override = os.environ.get("SIMSUITE_DEPS_DIR")
    if override:
        return Path(override)
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support" / "kicad" / "simsuite"
    elif os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "kicad" / "simsuite"
    else:
        xdg = os.environ.get("XDG_DATA_HOME")
        base = Path(xdg) / "kicad" / "simsuite" if xdg else Path.home() / ".local" / "share" / "kicad" / "simsuite"
    return base / "_deps"


def _module_available(mod_name: str) -> bool:
    """Is *mod_name* importable — without importing it.

    Dotted names are probed on the filesystem: ``find_spec()`` imports the
    parent package, which pins whichever copy sys.path resolves first into
    ``sys.modules``.  If that copy is the wrong one (Fedora's matplotlib rpm
    lacks the wx backend), the pinned import survives the deps-cache install
    and every later ``from matplotlib.backends.backend_wxagg import ...``
    keeps failing on the stale copy.
    """
    if "." in mod_name:
        parts = mod_name.split(".")
        for entry in sys.path:
            if not entry:
                continue
            base = Path(entry, *parts[:-1])
            if (base / f"{parts[-1]}.py").is_file():
                return True
            if (base / parts[-1] / "__init__.py").is_file():
                return True
        return False
    try:
        return importlib.util.find_spec(mod_name) is not None
    except (ImportError, ValueError):
        # A broken parent package (e.g. missing `google`) counts as absent.
        return False


def _parse_version(v: str) -> tuple[int, ...]:
    """Leading numeric components of a version string.

    ``"5.29.6"`` → ``(5, 29, 6)``; ``"6.33.6rc1"`` → ``(6, 33, 6)``.
    Unparseable input yields ``(0,)``.
    """
    parts: list[int] = []
    for chunk in v.split("."):
        digits = ""
        for ch in chunk:
            if ch.isdigit():
                digits += ch
            else:
                break
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts) if parts else (0,)


def _spec_range(spec: str) -> tuple[tuple[int, ...], tuple[int, ...] | None]:
    """Parse a PEP 440-ish specifier into ``(floor, ceiling_or_None)``.

    ``">=5.29,<6"`` → ``((5, 29), (6,))``.
    """
    floor: tuple[int, ...] = (0,)
    ceiling: tuple[int, ...] | None = None
    for clause in spec.split(","):
        clause = clause.strip()
        if clause.startswith(">="):
            floor = _parse_version(clause[2:])
        elif clause.startswith("<") and not clause.startswith("<="):
            ceiling = _parse_version(clause[1:])
    return floor, ceiling


def _pkg_version(pip_name: str) -> str | None:
    """Installed distribution version for *pip_name*, or None if unknown."""
    try:
        from importlib.metadata import PackageNotFoundError, version

        try:
            return version(pip_name)
        except PackageNotFoundError:
            return None
    except Exception:  # pragma: no cover — metadata backend unavailable
        return None


def _dep_available(pip_name: str) -> bool:
    """Presence AND, for version-sensitive deps, a compatible version.

    A presence-only check passes against stale system copies: Fedora's
    protobuf 3.19.6 satisfies ``find_spec("google.protobuf")`` yet dies at
    import inside kipy's generated code.  Floors/ceilings come from kipy's
    own declared requirements (``_REQ_SPECS``).
    """
    if not _module_available(import_name(pip_name)):
        return False
    spec = _REQ_SPECS.get(pip_name)
    if spec is None:
        return True
    installed = _pkg_version(pip_name)
    if installed is None:
        return True  # importable but no distribution metadata — cannot judge
    floor, ceiling = _spec_range(spec)
    got = _parse_version(installed)
    width = max(len(got), len(floor))
    if got + (0,) * (width - len(got)) < floor + (0,) * (width - len(floor)):
        return False
    if ceiling is not None:
        width = max(len(got), len(ceiling))
        if got + (0,) * (width - len(got)) >= ceiling + (0,) * (width - len(ceiling)):
            return False
    return True


def _pip_spec(pip_name: str) -> str:
    """pip install argument for a dependency (version-pinned when known)."""
    spec = _REQ_SPECS.get(pip_name)
    return f"{pip_name}{spec}" if spec else pip_name


def _add_deps_dir_to_path() -> None:
    """Make the deps cache + user site-packages visible, ahead of system site.

    KiCad's embedded interpreter may not run the normal user-site startup,
    and system package managers may ship stale copies of our dependencies
    (Fedora's protobuf 3.19.6 rpm is the proven case).  CPython's own
    ``site.py`` places user site *before* system site-packages; mirror that
    ordering — cache first (SimSuite-managed, freshest), then user site —
    so working versions win over stale system copies.  stdlib and KiCad's
    own modules occupy earlier sys.path slots and are never shadowed.
    """
    candidates = [str(deps_dir())]
    try:
        import site

        user_site = site.getusersitepackages()
        if user_site:
            candidates.append(user_site)
    except Exception:
        pass

    # Insertion point: just before the first system site-packages directory.
    insert_at = len(sys.path)
    try:
        import site

        system_dirs = {str(p) for p in site.getsitepackages()}
        for i, p in enumerate(sys.path):
            if p in system_dirs:
                insert_at = i
                break
    except Exception:
        pass

    offset = 0
    for d in candidates:
        if Path(d).is_dir() and d not in sys.path:
            sys.path.insert(insert_at + offset, d)
            offset += 1


def check_deps() -> tuple[list[str], list[str]]:
    """Return ``(missing_required, missing_optional)`` pip distribution names."""
    _add_deps_dir_to_path()
    missing_required: list[str] = []
    for d in REQUIRED_DEPS:
        if not _dep_available(d):
            missing_required.append(d)
            spec = _REQ_SPECS.get(d)
            installed = _pkg_version(d) if spec else None
            if spec and installed and _module_available(import_name(d)):
                log.warning(
                    "Dependency %s present but incompatible: %s (need %s)",
                    d, installed, spec,
                )
    missing_optional = [d for d in OPTIONAL_DEPS if not _module_available(import_name(d))]
    return missing_required, missing_optional


def _probe_interpreter(exe: str) -> tuple[int, int] | None:
    """Return (major, minor) of *exe* if it is a working Python, else None.

    Inside KiCad, ``sys.executable`` may point at the KiCad binary rather
    than a Python interpreter, so candidates are probed instead of trusted.
    """
    try:
        out = subprocess.run(
            [exe, "-c", "import sys; print(*sys.version_info[:2])"],
            capture_output=True, text=True, timeout=_PROBE_TIMEOUT_S,
        )
        if out.returncode == 0:
            major, minor = out.stdout.split()
            return int(major), int(minor)
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return None


def _probe_pip(pip_cmd: list[str]) -> bool:
    try:
        out = subprocess.run([*pip_cmd, "--version"], capture_output=True,
                             text=True, timeout=_PROBE_TIMEOUT_S)
        return out.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _ensurepip(pip_cmd: list[str]) -> None:
    """Best-effort `ensurepip --upgrade --default-pip` for stripped Pythons."""
    exe = pip_cmd[0]
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        subprocess.run(
            [exe, "-m", "ensurepip", "--upgrade", "--default-pip"],
            capture_output=True, timeout=300,
        )


def _pip_command() -> list[str] | None:
    """Find a usable ``<python> -m pip`` invocation.

    Prefers an interpreter whose major.minor matches the running process
    (wheel ABI compatibility for binary packages), falling back to any
    working Python on PATH.  Returns None if nothing works.
    """
    candidates: list[list[str]] = []
    if sys.executable:
        candidates.append([sys.executable, "-m", "pip"])
    for name in ("python3", "python"):
        found = shutil.which(name)
        if found:
            cmd = [found, "-m", "pip"]
            if cmd not in candidates:
                candidates.append(cmd)

    wanted = sys.version_info[:2]
    exact_match = [c for c in candidates if _probe_interpreter(c[0]) == wanted]
    others = [c for c in candidates if c not in exact_match]

    for cmd in exact_match + others:
        if _probe_pip(cmd):
            return cmd
        _ensurepip(cmd)
        if _probe_pip(cmd):
            return cmd
    return None


def _write_marker(packages: list[str]) -> None:
    """Record what was installed (informational; used for diagnostics)."""
    try:
        marker = {
            "python": sys.version.split()[0],
            "installed": sorted(packages),
            "timestamp": time.time(),
        }
        (deps_dir() / _MARKER_NAME).write_text(json.dumps(marker, indent=2))
    except OSError:
        pass  # marker is informational only — never fatal


def install_missing(
    packages: list[str],
    progress=None,
) -> tuple[bool, str]:
    """pip-install *packages* into the user deps dir (single invocation).

    *progress* is an optional callable receiving status lines (str).
    Returns ``(ok, message)``; on success the deps dir is added to
    ``sys.path`` so the packages are importable in this process.
    """
    if not packages:
        return True, "Nothing to install — all dependencies are available."

    target = deps_dir()
    try:
        target.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        return False, f"Cannot create dependency directory {target}: {e}"

    pip_cmd = _pip_command()
    if pip_cmd is None:
        return False, (
            "No usable Python/pip installation found.\n"
            "Install the dependencies manually, e.g.:\n"
            f"  python3 -m pip install --target {target} {' '.join(packages)}"
        )

    if progress:
        progress(f"Using interpreter: {pip_cmd[0]}")
        progress(f"Installing into: {target}")

    cmd = [
        *pip_cmd,
        "install",
        "--target", str(target),
        "--upgrade",
        *(_pip_spec(p) for p in packages),
    ]

    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
    except OSError as e:
        return False, f"Failed to start pip: {e}"

    output_lines: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip()
        if line:
            output_lines.append(line)
            if progress:
                progress(line)
    rc = proc.wait(timeout=_INSTALL_TIMEOUT_S)

    if rc != 0:
        tail = "\n".join(output_lines[-15:])
        return False, f"pip install failed (exit code {rc}):\n{tail}"

    _add_deps_dir_to_path()
    _write_marker(packages)

    # Verify the packages are actually importable now.
    still_missing = [p for p in packages if not _module_available(import_name(p))]
    if still_missing:
        return False, (
            f"pip succeeded but these packages still cannot be imported: "
            f"{', '.join(still_missing)}\nCheck {target}"
        )

    return True, f"Successfully installed: {', '.join(packages)}"


def ensure_deps(progress=None) -> tuple[bool, str]:
    """Check + install missing REQUIRED deps.  Returns ``(ok, message)``.

    Fast path: when everything is importable, no subprocess is spawned.
    """
    missing_required, _missing_optional = check_deps()
    if not missing_required:
        return True, "All required dependencies are available."
    return install_missing(missing_required, progress=progress)


def bootstrap_dependencies(progress=None) -> tuple[bool, str]:
    """Public entry point for first-run dependency bootstrap.

    Thin wrapper around :func:`ensure_deps` — the name used by the
    interactive UI flow and the ``test_bootstrapper.py`` smoke script.
    Returns ``(ok, message)``.
    """
    return ensure_deps(progress=progress)
