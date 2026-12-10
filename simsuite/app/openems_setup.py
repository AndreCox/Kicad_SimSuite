"""On-demand openEMS build/install for the Signal Integrity module.

openEMS is a compiled C++ FDTD solver — it is NOT available via pip.
When the user triggers a simulation and openEMS is missing, this module
can build it from source with the bundled ``scripts/build_openems.sh``
into ``~/.local/openems``, which ``simsuite.app.config`` auto-detects.

wx-free by design: the SI panel drives the dialogs and calls
:func:`build_openems` from a worker thread.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

#: Default install prefix — already in config.py's detection list.
DEFAULT_PREFIX = Path.home() / ".local" / "openems"

_BUILD_PREREQS = ("git", "cmake", "python3")
_BUILD_TIMEOUT_S = 3600

_MANUAL_INSTRUCTIONS = """\
Manual openEMS installation:
  1. Install build tools:
     - Fedora:       sudo dnf install git cmake gcc-c++ boost-devel hdf5-devel \
vtk-devel pugixml-devel rapidjson-devel fparser-devel python3-devel
     - Ubuntu/Debian: sudo apt install git cmake g++ libboost-dev libhdf5-dev \
libvtk9-dev libpugixml-dev nlohmann-json3-dev fparser-dev python3-dev
     - macOS (Homebrew): brew install cmake git boost hdf5 vtk pugixml rapidjson \
fparser python
  2. Build:  bash scripts/build_openems.sh ~/.local/openems
  3. Restart KiCad (or reopen the Signal Integrity panel).

Alternative: use "Export Script" to run the simulation with your own
openEMS installation.
"""


def find_build_script() -> Path | None:
    """Locate ``scripts/build_openems.sh`` (dev repo or installed package).

    Checks up to four levels above this file so both the dev layout
    (``<repo>/simsuite/app/``) and the installed PCM layout
    (``<plugins>/simsuite/app/`` with the script bundled under
    ``simsuite/scripts/``) are covered.
    """
    here = Path(__file__).resolve()
    for base in here.parents[:4]:
        candidate = base / "scripts" / "build_openems.sh"
        if candidate.is_file():
            return candidate
    return None


def check_build_prereqs() -> list[str]:
    """Return the list of missing build tools (empty list = ready)."""
    return [tool for tool in _BUILD_PREREQS if shutil.which(tool) is None]


def manual_instructions() -> str:
    return _MANUAL_INSTRUCTIONS


def build_openems(
    prefix: Path | str = DEFAULT_PREFIX,
    progress=None,
    timeout: int = _BUILD_TIMEOUT_S,
) -> tuple[bool, str]:
    """Build openEMS from source into *prefix*.  Returns ``(ok, message)``.

    Streams build output to *progress* (callable taking a str).  On
    success, re-runs config detection so the fresh install is picked up
    without restarting KiCad.
    """
    if os.name == "nt":
        return False, (
            "Automated openEMS builds are not supported on Windows.\n"
            + _MANUAL_INSTRUCTIONS
        )

    script = find_build_script()
    if script is None:
        return False, (
            "Build script scripts/build_openems.sh not found.\n"
            + _MANUAL_INSTRUCTIONS
        )

    missing = check_build_prereqs()
    if missing:
        return False, (
            f"Missing build tools: {', '.join(missing)}.\n" + _MANUAL_INSTRUCTIONS
        )

    prefix = Path(prefix)
    if progress:
        progress(f"Building openEMS into {prefix} — this can take 10-30 minutes.")
        progress(f"Using build script: {script}")
        progress("")

    cmd = ["bash", str(script), str(prefix)]
    try:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
        )
    except OSError as e:
        return False, f"Failed to start build: {e}"

    lines: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip()
        if line:
            lines.append(line)
            if progress:
                progress(line)
    try:
        rc = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        return False, f"Build timed out after {timeout} seconds."

    if rc != 0:
        tail = "\n".join(lines[-20:])
        return False, f"Build failed (exit code {rc}):\n{tail}\n\n" + _MANUAL_INSTRUCTIONS

    # Re-detect so the running app picks up the fresh install.
    try:
        from simsuite.app.config import config
        config.ensure_openems()
        if config.openems_available:
            return True, f"openEMS installed successfully at {prefix}."
    except Exception:
        pass
    return True, (
        f"Build finished — openEMS installed at {prefix}. "
        "Restart KiCad if it is not detected automatically."
    )
