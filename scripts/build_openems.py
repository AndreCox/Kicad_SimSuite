#!/usr/bin/env python3
"""Build openEMS + CSXCAD from source and install into the vendor bundle.

This is the "Phase 2" build script: compile openEMS and CSXCAD from source
and install directly into simsuite/vendor/openems/ so the plugin ships with
zero-setup EM simulation support.

Usage:
  python3 scripts/build_openems.py [--clean] [--openems-version 0.0.36] [--csxcad-version 0.6.2]

Requirements (Fedora 43):  sudo dnf install cmake gcc-c++ boost-devel hdf5-devel \
    vtk-devel pugixml-devel rapidjson-devel fparser-devel python3-dev
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

# ---------------------------------------------------------------------------
#  Configuration
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent            # .../scripts/
PROJECT_DIR = SCRIPT_DIR.parent                          # repo root
SUITE_DIR = PROJECT_DIR / "simsuite"
VENDOR_DIR = SUITE_DIR / "vendor" / "openems"

# Pinned to the exact upstream master commits that produced the working
# vendor bundle (Dec 2026 build): the former tag defaults (openEMS 0.0.36 /
# CSXCAD 0.6.2) predate the VTK 9.5 const-correctness fixes and fail to
# compile against Fedora 44's vtk-9.5.2 (CSPrimPolyhedronReader GetNextCell
# binding).  Upstream ships newer tags (CSXCAD v0.7.0, openEMS v0.37.0) —
# evaluate an upgrade with the full e2e battery before moving these pins.
DEFAULT_OPENEMS_VERSION = "be4d436e0c9f0a5821d83e44d2a7776ed032aec9"
DEFAULT_CSXCAD_VERSION = "8fb6dd467a1de0e1e09e708a0f641a03935272de"
DEFAULT_BUILD_DIR = Path("/tmp/openems-build-src")

log = logging.getLogger("build_openems")


# ---------------------------------------------------------------------------
#  Prerequisite checks
# ---------------------------------------------------------------------------

def check_prerequisites() -> list[str]:
    """Return list of missing prerequisites (empty = all good)."""
    missing: list[str] = []

    for cmd in ("git", "cmake", "g++", "python3"):
        if not shutil.which(cmd):
            missing.append(f"command not found: {cmd}")

    # Python headers
    import sysconfig
    inc = Path(sysconfig.get_path("include"))
    if not (inc / "Python.h").exists():
        missing.append(f"Python headers not found ({inc}/Python.h) — install python3-devel")

    # C++ library headers (best-effort; not every one is strictly required).
    # Fedora moves versioned include dirs around (vtk-9.2 → vtk by 9.5), so
    # each check carries candidate paths — any hit satisfies it.
    vtk_candidates = ["/usr/include/vtk/vtkSmartPointer.h"]
    vtk_candidates += [str(p) for p in Path("/usr/include").glob("vtk-*/vtkSmartPointer.h")]
    header_checks: list[tuple[list[str], str]] = [
        (["/usr/include/boost/version.hpp"], "boost-devel"),
        (["/usr/include/hdf5.h"], "hdf5-devel"),
        (vtk_candidates, "vtk-devel"),
        (["/usr/include/pugixml.hpp"], "pugixml-devel"),
        (["/usr/include/rapidjson/rapidjson.h"], "rapidjson-devel"),
    ]

    for paths, pkg in header_checks:
        if not any(Path(p).exists() for p in paths):
            missing.append(
                f"header not found (tried {len(paths)} path(s), e.g. {paths[0]}) — install {pkg}")

    # NOTE: fparser is deliberately NOT checked — CSXCAD ships it in
    # third_party/ (cloned with the source tree), and a previously built
    # install prefix may provide it.  The old system-header requirement
    # false-failed on Fedora 44 (no fparser-devel package in play).

    return missing


# ---------------------------------------------------------------------------
#  Subprocess helpers
# ---------------------------------------------------------------------------

def run(cmd: list[str], *, cwd: Path, env: dict | None = None, check: bool = True) -> subprocess.CompletedProcess:
    """Run a command, streaming output to the log."""
    log.info("  $ %s", " ".join(str(c) for c in cmd))
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)

    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=merged_env,
        capture_output=True,
        text=True,
    )
    if proc.stdout:
        for line in proc.stdout.rstrip().splitlines():
            log.info("    %s", line)
    if proc.stderr:
        for line in proc.stderr.rstrip().splitlines():
            log.warning("    %s", line)
    if check and proc.returncode != 0:
        raise SystemExit(
            f"Command failed (exit {proc.returncode}): {' '.join(str(c) for c in cmd)}\n"
            f"  cwd: {cwd}\n"
            f"  stderr tail:\n{textwrap.indent(proc.stderr[-2000:], '    ')}"
        )
    return proc


# ---------------------------------------------------------------------------
#  Build stages
# ---------------------------------------------------------------------------

_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


def _ref(version: str) -> str:
    """Git ref for a version string: SHAs pass through, tags get the 'v'."""
    return version if _SHA_RE.match(version) else f"v{version}"


def clone_or_update(repo_url: str, tag: str, dest: Path) -> None:
    """Shallow-clone or fetch a git repo at the given tag or commit SHA."""
    is_sha = bool(_SHA_RE.match(tag))
    if (dest / ".git").is_dir():
        log.info("Updating existing clone: %s", dest)
        if is_sha:
            # GitHub serves reachable SHA fetches even on shallow repos.
            run(["git", "fetch", "--depth", "1", "origin", tag], cwd=dest)
        else:
            run(["git", "fetch", "--tags", "--depth", "1", "origin", tag], cwd=dest)
        run(["git", "checkout", tag], cwd=dest)
    elif is_sha:
        dest.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", "--depth", "1", repo_url, str(dest)],
            cwd=dest.parent)
        run(["git", "fetch", "--depth", "1", "origin", tag], cwd=dest)
        run(["git", "checkout", tag], cwd=dest)
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        run([
            "git", "clone", "--depth", "1", "--branch", tag,
            repo_url, str(dest),
        ], cwd=dest.parent)


def build_csxcad(version: str, build_dir: Path, install_prefix: Path, nproc: int) -> None:
    """Clone, configure, build, and install CSXCAD."""
    src = build_dir / "CSXCAD"
    clone_or_update(
        "https://github.com/thliebig/CSXCAD.git",
        _ref(version),
        src,
    )

    bld = src / "build"
    bld.mkdir(exist_ok=True)

    py_exe = sys.executable
    run([
        "cmake", "..",
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DCMAKE_INSTALL_PREFIX={install_prefix}",
        "-DENABLE_PYTHON=ON",
        f"-DPYTHON_EXECUTABLE={py_exe}",
    ], cwd=bld)

    run(["make", f"-j{nproc}"], cwd=bld)
    run(["make", "install"], cwd=bld)
    log.info("CSXCAD installed → %s", install_prefix)


def build_openems(version: str, build_dir: Path, install_prefix: Path, csxcad_cmake_dir: str, nproc: int) -> None:
    """Clone, configure, build, and install openEMS."""
    src = build_dir / "openEMS"
    clone_or_update(
        "https://github.com/thliebig/openEMS.git",
        _ref(version),
        src,
    )

    bld = src / "build"
    bld.mkdir(exist_ok=True)

    # Let openEMS find CSXCAD via its cmake config
    env = {
        "PKG_CONFIG_PATH": f"{install_prefix}/lib/pkgconfig:{os.environ.get('PKG_CONFIG_PATH', '')}",
        "LD_LIBRARY_PATH": f"{install_prefix}/lib:{os.environ.get('LD_LIBRARY_PATH', '')}",
        "CMAKE_PREFIX_PATH": str(install_prefix),
    }

    run([
        "cmake", "..",
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DCMAKE_INSTALL_PREFIX={install_prefix}",
        "-DENABLE_PYTHON=ON",
        f"-DPYTHON_EXECUTABLE={sys.executable}",
        f"-DCSXCAD_DIR={csxcad_cmake_dir}",
    ], cwd=bld, env=env)

    run(["make", f"-j{nproc}"], cwd=bld)
    run(["make", "install"], cwd=bld)
    log.info("openEMS installed → %s", install_prefix)


# ---------------------------------------------------------------------------
#  Python bindings
# ---------------------------------------------------------------------------

def install_python_bindings(prefix: Path, build_dir: Path) -> None:
    """Build CSXCAD + openEMS Cython bindings for the running interpreter.

    cmake only builds bindings under CSXCAD_BUNDLED (a flat lib/CSXCAD
    layout for pip wheels); the vendor bundle needs the classic per-ABI
    site-packages layout, which only setup.py produces.  openEMS.pyx
    cimports CSXCAD/*.pxd, so the CSXCAD package dir is symlinked into
    the openEMS tree for the build and removed afterwards.  Note:
    openEMS.pyx imports h5py at module init — h5py is an OPTIONAL_DEPS
    entry and is deliberately NOT bundled here; verify_install reports
    its absence as a hint rather than a build failure.
    """
    py = sys.executable
    csxcad_py = build_dir / "CSXCAD" / "python"
    openems_py = build_dir / "openEMS" / "python"
    env = os.environ.copy()
    env["CSXCAD_INSTALL_PATH"] = str(prefix)
    env["OPENEMS_INSTALL_PATH"] = str(prefix)
    env["CSXCAD_PYSRC_PATH"] = str(csxcad_py)

    log.info("CSXCAD bindings (%s)", py)
    run([py, "setup.py", "build_ext", "--inplace"], cwd=csxcad_py, env=env)

    log.info("openEMS bindings (%s)", py)
    created = []
    for target in (openems_py / "CSXCAD", openems_py / "openEMS" / "CSXCAD"):
        if not target.exists():
            target.symlink_to(csxcad_py / "CSXCAD")
            created.append(target)
    try:
        run([py, "setup.py", "build_ext", "--inplace"], cwd=openems_py, env=env)
    finally:
        for target in created:
            target.unlink(missing_ok=True)

    # Install into the per-ABI site-packages dir, skipping foreign-ABI .so
    # files, Cython-generated .cpp, and caches (the vendor layout keeps none
    # of those — compare the python3.11 tree).
    py_tag = f"python{sys.version_info.major}.{sys.version_info.minor}"
    abi_tag = f"cpython-{sys.version_info.major}{sys.version_info.minor}"
    sp = prefix / "lib" / py_tag / "site-packages"
    sp.mkdir(parents=True, exist_ok=True)

    def _ignore(_root: str, names: list[str]) -> set[str]:
        drop = {"__pycache__"}
        for n in names:
            if n.endswith(".cpp") or ("cpython-" in n and abi_tag not in n):
                drop.add(n)
        return drop

    for pkg_dir in (csxcad_py / "CSXCAD", openems_py / "openEMS"):
        dest = sp / pkg_dir.name
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(pkg_dir, dest, ignore=_ignore)
        log.info("installed %s → %s", pkg_dir.name, dest)


def slim_vendor(prefix: Path) -> None:
    """Shrink the vendor bundle: drop unused docs/plugins, strip debug info.

    - share/openEMS/matlab (~13 MB of MATLAB toolbox docs/GIFs) is
      irrelevant to the Python plugin runtime.
    - The HIP/CUDA GPU-engine plugin (lib/openEMS/plugins/openEMS_gpu_*.so,
      ~7 MB) is auto-built whenever a HIP compiler is found; SimSuite only
      runs the CPU engine and upstream offers no disable option.  It was
      absent from the proven Dec-2026 bundle.
    - Debug symbols and .symtab bloat the C++ libs and bindings; a full
      `strip` (which subsumes --strip-debug — Release builds carry no debug
      sections, only .symtab) keeps .dynsym, so dlopen and exported-name
      resolution still work; only internal backtrace frames lose names.
      The build tree keeps full symbols for debugging.
    """
    freed = 0
    # MATLAB toolbox docs (13 MB of tutorials/GIFs) are irrelevant to the
    # Python plugin runtime; keep the small python tutorials + resources.
    matlab_doc = prefix / "share" / "openEMS" / "matlab"
    if matlab_doc.is_dir():
        size = sum(f.stat().st_size for f in matlab_doc.rglob("*") if f.is_file())
        shutil.rmtree(matlab_doc)
        freed += size
        log.info("removed MATLAB docs (%.1f MB)", size / 1e6)

    plugins = prefix / "lib" / "openEMS" / "plugins"
    if plugins.is_dir():
        for gpu in plugins.glob("openEMS_gpu_*.so"):
            size = gpu.stat().st_size
            gpu.unlink()
            freed += size
            log.info("removed GPU plugin %s (%.1f MB)", gpu.name, size / 1e6)

    n = 0
    for so in prefix.rglob("*.so*"):
        if so.is_symlink() or not so.is_file():
            continue
        with open(so, "rb") as fh:
            if fh.read(4) != b"\x7fELF":
                continue
        before = so.stat().st_size
        proc = run(["strip", str(so)], cwd=prefix, check=False)
        if proc.returncode == 0:
            n += 1
            freed += before - so.stat().st_size
    log.info("stripped %d ELF files; total freed %.1f MB", n, freed / 1e6)


# ---------------------------------------------------------------------------
#  Verification
# ---------------------------------------------------------------------------

def _find_site_packages(prefix: Path) -> Path | None:
    """Locate the ABI-matched site-packages directory under a vendor prefix."""
    py_tag = f"python{sys.version_info.major}.{sys.version_info.minor}"
    candidates = [
        prefix / "lib" / py_tag / "site-packages",
        *(prefix / "lib").glob("python*/site-packages"),
    ]
    for c in candidates:
        if c.is_dir():
            return c
    return None


def verify_install(prefix: Path) -> bool:
    """Try importing openEMS and CSXCAD with the given prefix on sys.path."""
    # Temporarily modify sys.path for this check
    lib = str(prefix / "lib")
    saved_path = sys.path.copy()
    if lib not in sys.path:
        sys.path.insert(0, lib)

    # Also set LD for the dlopen
    ld_key = "LD_LIBRARY_PATH"
    cur_ld = os.environ.get(ld_key, "")
    if lib not in cur_ld.split(os.pathsep):
        os.environ[ld_key] = f"{lib}:{cur_ld}" if cur_ld else lib

    # Find site-packages directory
    sp_dir = _find_site_packages(prefix)

    if sp_dir and str(sp_dir) not in sys.path:
        sys.path.insert(0, str(sp_dir))

    try:
        # Force re-import
        for mod_name in list(sys.modules):
            if "openEMS" in mod_name or "CSXCAD" in mod_name:
                del sys.modules[mod_name]

        import CSXCAD  # noqa: F401 — availability probe
        import openEMS
        log.info("✓ openEMS imported successfully (versionDir=%s)", getattr(openEMS, "versionDir", "N/A"))
        log.info("✓ CSXCAD imported successfully")
        return True
    except ImportError as e:
        if "h5py" in str(e):
            log.warning(
                "⚠ bindings load fine but h5py is missing — openEMS.pyx "
                "imports it at module init and h5py is an OPTIONAL_DEPS "
                "entry (pip install h5py); the plugin degrades to "
                "analytical EM until it is present")
            return True
        log.error("✗ Import failed: %s", e)
        return False
    finally:
        sys.path[:] = saved_path


# ---------------------------------------------------------------------------
#  Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build openEMS + CSXCAD into the vendor bundle",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--openems-version", default=DEFAULT_OPENEMS_VERSION)
    parser.add_argument("--csxcad-version", default=DEFAULT_CSXCAD_VERSION)
    parser.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD_DIR)
    parser.add_argument("--clean", action="store_true",
                        help="Wipe vendor dir + build dir before starting")
    parser.add_argument("--nproc", type=int, default=os.cpu_count() or 4)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-7s  %(message)s",
        datefmt="%H:%M:%S",
    )

    log.info("=" * 60)
    log.info("Build openEMS v%s + CSXCAD v%s → %s",
             args.openems_version, args.csxcad_version, VENDOR_DIR)
    log.info("=" * 60)

    # 1. Prerequisites
    log.info("")
    log.info("--- Checking prerequisites ---")
    missing = check_prerequisites()
    if missing:
        for m in missing:
            log.error("  MISSING: %s", m)
        log.error("")
        log.error("Install missing deps on Fedora:")
        log.error("  sudo dnf install git cmake gcc-c++ boost-devel hdf5-devel \\")
        log.error("                   vtk-devel pugixml-devel rapidjson-devel \\")
        log.error("                   fparser-devel python3-devel")
        raise SystemExit(1)
    log.info("  All prerequisites found ✓")

    # 2. Clean (optional)
    if args.clean:
        log.info("")
        log.info("--- Cleaning ---")
        if VENDOR_DIR.exists():
            shutil.rmtree(VENDOR_DIR)
            log.info("  Removed %s", VENDOR_DIR)
        if args.build_dir.exists():
            shutil.rmtree(args.build_dir)
            log.info("  Removed %s", args.build_dir)

    VENDOR_DIR.mkdir(parents=True, exist_ok=True)
    args.build_dir.mkdir(parents=True, exist_ok=True)

    # 3. Build CSXCAD
    log.info("")
    log.info("--- Building CSXCAD v%s ---", args.csxcad_version)
    build_csxcad(args.csxcad_version, args.build_dir, VENDOR_DIR, args.nproc)

    # 4. Build openEMS (find CSXCAD cmake config in the vendor prefix it was installed to)
    csxcad_cmake = VENDOR_DIR / "lib" / "cmake" / "csxcad"
    if not csxcad_cmake.is_dir():
        # Some versions install it under lib64
        csxcad_cmake = VENDOR_DIR / "lib64" / "cmake" / "csxcad"

    log.info("")
    log.info("--- Building openEMS v%s ---", args.openems_version)
    build_openems(
        args.openems_version, args.build_dir, VENDOR_DIR,
        str(csxcad_cmake), args.nproc,
    )

    # 4b. Python bindings for the running interpreter (setup.py route —
    #     cmake only builds bindings under CSXCAD_BUNDLED, flat wheel layout)
    log.info("")
    log.info("--- Building Python bindings (cpython-%d%d) ---",
             sys.version_info.major, sys.version_info.minor)
    install_python_bindings(VENDOR_DIR, args.build_dir)

    # 4c. Slim the bundle (drop unused GPU plugin, strip debug symbols)
    log.info("")
    log.info("--- Slimming vendor bundle ---")
    slim_vendor(VENDOR_DIR)

    # 5. Verification
    log.info("")
    log.info("--- Verification ---")
    if verify_install(VENDOR_DIR):
        log.info("")
        log.info("=" * 60)
        log.info("SUCCESS — openEMS + CSXCAD bundled in %s", VENDOR_DIR)
        log.info("")
        log.info("Shared libs:")
        for so in sorted(VENDOR_DIR.rglob("*.so*")):
            size = so.stat().st_size
            log.info("  %s  (%.1f MB)", so.relative_to(VENDOR_DIR), size / 1e6)
        sp_dir = _find_site_packages(VENDOR_DIR)
        if sp_dir:
            log.info("")
            log.info("Python packages:")
            for pkg in sorted(sp_dir.iterdir()):
                if pkg.is_dir() and not pkg.name.startswith(("__", ".")):
                    log.info("  %s/", pkg.name)
        log.info("=" * 60)

        # Show disk usage
        total = sum(f.stat().st_size for f in VENDOR_DIR.rglob("*") if f.is_file())
        log.info("")
        log.info("Total vendor bundle size: %.1f MB", total / 1e6)
    else:
        log.error("")
        log.error("=" * 60)
        log.error("FAILED — openEMS could not be imported from the vendor bundle")
        log.error("Check the build logs above for errors.")
        log.error("=" * 60)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
