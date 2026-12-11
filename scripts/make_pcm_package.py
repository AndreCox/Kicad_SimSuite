#!/usr/bin/env python3
"""Build a KiCad PCM-compatible .zip package for distribution.

KiCad's Plugin and Content Manager (PCM) expects a .zip whose ROOT holds
metadata.json, with plugins/ and resources/ alongside it.  There must be NO
wrapping top-level folder — PCM reads metadata.json from the archive root:
  metadata.json
  plugins/
    __init__.py          <- PCM entry shim (scripts/pcm_entrypoint.py)
    simsuite/
      __init__.py
      plugin.py
      kicad_plugin.py
      ...
  resources/
    icon.png

Usage:
  python3 scripts/make_pcm_package.py [--output /path/to/output.zip] [--version 0.1.0]

Requirements:
  - C++ extension built for the target Python version
  - project-root-relative vendor/ directory (optional)
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

# ---------------------------------------------------------------------------
#  Configuration
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
SUITE_DIR = PROJECT_DIR / "simsuite"
NATIVE_DIR = SUITE_DIR / "pi" / "native"
DIST_DIR = PROJECT_DIR / "dist"
METADATA_PATH = PROJECT_DIR / "metadata.json"
PYPROJECT_PATH = PROJECT_DIR / "pyproject.toml"

# Directory structure inside the zip
PLUGIN_SUBDIR = "plugins"       # Python plugin code goes here
RESOURCES_SUBDIR = "resources"  # Icons, binaries, etc. go here

# Files/directories in the repo root to include verbatim at the plugin root
ROOT_INCLUDE = ["metadata.json"]

# -----------------------------------------------------------------------
#  Helpers
# -----------------------------------------------------------------------


def read_version() -> str:
    """Read the version string from pyproject.toml."""
    text = PYPROJECT_PATH.read_text()
    m = re.search(r'^version\s*=\s*"([^"]+)"', text, re.M)
    if not m:
        raise RuntimeError("Could not find version in pyproject.toml")
    return m.group(1)


def build_cpp(so_dir: Path, python_exe: str) -> list[Path]:
    """Rebuild the C++ extension into so_dir.

    Returns every ABI-specific ``_fast_solver*.so`` present afterwards: the
    fresh build plus any other-ABI builds already in ``so_dir``.  Python's
    import machinery picks the file matching the running interpreter, so one
    package serves every Linux KiCad Python version (3.11 / 3.12 / 3.14 ...).
    """
    print("[packager] Building C++ extension ...")
    cmake = shutil.which("cmake")
    if not cmake:
        raise RuntimeError("cmake not found — install cmake")

    build_dir = so_dir / "_build"
    build_dir.mkdir(parents=True, exist_ok=True)

    def run(*cmd):
        print(f"  $ {' '.join(str(c) for c in cmd)}")
        subprocess.run([str(c) if isinstance(c, Path) else c for c in cmd],
                       cwd=str(build_dir), check=True)

    # (CMake probes the numpy include dir itself via PYTHON_EXECUTABLE)
    run(cmake, "..",
        f"-DPYTHON_EXECUTABLE={python_exe}",
        f"-DPython_EXECUTABLE={python_exe}",
        "-DCMAKE_BUILD_TYPE=Release")
    run(cmake, "--build", ".", "--config", "Release")

    # The fresh build lands in build_dir; prefer it over any stale .so that
    # already sits in so_dir (globbing so_dir first used to bundle the stale
    # files and silently ignore the build that was just run).
    built_files = sorted(build_dir.glob("_fast_solver*.so"))
    if not built_files:
        built_files = sorted(so_dir.glob("_fast_solver*.so"))
    if not built_files:
        raise RuntimeError("C++ extension build failed — no .so found")

    # Copy the fresh build(s) back into so_dir, overwriting same-ABI stale files.
    for built in built_files:
        dest = so_dir / built.name
        if built != dest:
            shutil.copy2(built, dest)

    all_so = sorted(so_dir.glob("_fast_solver*.so"))
    print(f"[packager] C++ extensions → {[p.name for p in all_so]}")
    return all_so


def find_all_native_so(src_dir: Path) -> list[Path]:
    """Return every _fast_solver*.so under src_dir."""
    return sorted(src_dir.glob("_fast_solver*.so"))


def zip_write_dir(zf: zipfile.ZipFile, src: Path, arc_prefix: str) -> None:
    """Add an entire directory tree into the zip with the given arc prefix."""
    for f in sorted(src.rglob("*")):
        if not f.is_file():
            continue
        arcname = f"{arc_prefix}/{f.relative_to(src)}"
        zf.write(str(f), arcname)


def zip_write_file(zf: zipfile.ZipFile, src: Path, arc_name: str) -> None:
    """Add a single file into the zip with arc_name."""
    zf.write(str(src), arc_name)


# ---------------------------------------------------------------------------
#  Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a KiCad PCM .zip for KiCad SimSuite",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--output", type=Path, default=None,
                        help="Output .zip path (default: dist/kicad-simsuite-<ver>.zip)")
    parser.add_argument("--version", type=str, default=None,
                        help="Override version string (default: read from pyproject.toml)")
    parser.add_argument("--python", type=str, default="/usr/bin/python3",
                        help="Python executable for C++ build (default: /usr/bin/python3)")
    parser.add_argument("--skip-cpp", action="store_true",
                        help="Skip rebuilding the C++ extension")
    parser.add_argument("--include-vendor", action="store_true",
                        help="(default) Include vendor/openems/ bundle")
    parser.add_argument("--no-vendor", action="store_true",
                        help="Exclude the vendor/openems/ bundle even when populated")
    args = parser.parse_args()

    version = args.version or read_version()
    output: Path = args.output or (DIST_DIR / f"kicad-simsuite-{version}.zip")

    print(f"[packager] KiCad SimSuite v{version}")
    print(f"[packager] Output → {output}")

    # ── 1. Build C++ extension ────────────────────────────────────────────
    native_so_paths: list[Path] = []
    if args.skip_cpp:
        # Pure-Python package: do NOT bundle pre-built .so files — users of
        # this package run the pure-Python solver fallback by design (e.g.
        # platforms without a matching ABI build).
        print("[packager] --skip-cpp: pure-Python package (no .so bundled)")
    else:
        try:
            native_so_paths.extend(build_cpp(NATIVE_DIR, args.python))
        except Exception as exc:
            print(f"[packager] WARNING: C++ build failed — {exc}")
            print("[packager] Falling back to existing .so files (if any)")
        if not native_so_paths:
            native_so_paths = find_all_native_so(NATIVE_DIR)
            if native_so_paths:
                print(f"[packager] Using existing .so: {[p.name for p in native_so_paths]}")
            else:
                print("[packager] WARNING: No C++ .so found — only pure-Python fallback will work")

    # ── 2. Create the .zip ────────────────────────────────────────────────
    tmp = Path(tempfile.mkdtemp(prefix="simsuite_pkg_"))
    plugin_root = tmp / f"kicad-simsuite-{version}"
    plugins_dir = plugin_root / PLUGIN_SUBDIR
    resources_dir = plugin_root / RESOURCES_SUBDIR / "binaries"

    try:
        # ── metadata.json ───────────────────────────────────────────────────
        metadata = json.loads(METADATA_PATH.read_text())
        # Always reflect the packaged version in the versions array — the
        # on-disk metadata can lag pyproject (the v0.4.4–0.4.6 zips shipped
        # a stale 0.4.3 entry, so PCM/KiCad reported the wrong version).
        versions = metadata.setdefault("versions", [])
        if versions:
            versions[0]["version"] = version
        else:
            versions.append({
                "version": version,
                "status": "stable",
                "kicad_version": "9.0",
                "kicad_version_max": "10.99",
                "platforms": ["linux"],
            })
        meta_dest = plugin_root / "metadata.json"
        meta_dest.parent.mkdir(parents=True, exist_ok=True)
        meta_dest.write_text(
            json.dumps(metadata, indent=2) + "\n"
        )

        # ── 3. Plugin source code (simsuite/) ───────────────────────────────
        def ignore_filter(src: str, names: list[str]) -> set[str]:
            ignored: set[str] = set()
            for n in names:
                if n == "__pycache__" or n == "_build" or n.startswith("build"):
                    # build, build314, build.poisoned-*, build.stale-* — no
                    # CMake scratch trees belong in a PCM package.
                    ignored.add(n)
                elif n.startswith(".egg-info") or n.endswith((".pyc", ".pyo", ".o", ".o.d")):
                    ignored.add(n)
                elif n.endswith(".so"):
                    # Never copy stale native binaries via copytree — .so
                    # files enter the package ONLY when the packager
                    # bundles them explicitly (fresh build, or existing
                    # binaries when not --skip-cpp). A stale .so lacking
                    # the truncated-CV boundary fix would silently
                    # activate the buggy fast path on matching ABIs.
                    # (The vendor bundle's .so files are copied separately
                    # by the section-5 overlay, which has no ignore filter.)
                    ignored.add(n)
            return ignored

        plugin_pkg = plugins_dir / "simsuite"
        shutil.copytree(
            str(SUITE_DIR),
            str(plugin_pkg),
            ignore=ignore_filter,
        )

        # ── 3a. Stamp the package version into simsuite/__init__.py ────────
        # kicad_plugin.Run() logs simsuite.__version__ into the KiCad plugin
        # console, and copytree takes the repo string verbatim — a release
        # that forgets the manual bump ships a wrong version string (the
        # v0.4.11/v0.4.12 zips carried "0.4.10"; audit §33). Same
        # single-source-of-truth logic as the metadata.json stamp above:
        # pyproject (or --version) is authoritative.
        init_path = plugin_pkg / "__init__.py"
        init_text = init_path.read_text()
        stamped_text, n_sub = re.subn(
            r'^__version__\s*=\s*"[^"]*"',
            f'__version__ = "{version}"',
            init_text,
            count=1,
            flags=re.M,
        )
        if n_sub != 1:
            raise RuntimeError(
                "could not stamp __version__ into simsuite/__init__.py"
            )
        init_path.write_text(stamped_text)
        print(f'[packager] Stamped __version__ = "{version}" -> plugins/simsuite/__init__.py')

        # ── 3b. PCM entry shim (plugins/__init__.py) ───────────────────────
        # KiCad imports the PCM-managed folder (3rdparty/plugins/<id>/) as a
        # Python package.  The shim (generated from scripts/pcm_entrypoint.py)
        # puts that folder on sys.path so the bundled simsuite package
        # resolves under its absolute import name, and registers the native
        # ActionPlugin at import time so the PCB editor gets its toolbar
        # entry.  Without it, KiCad imports an empty namespace package and
        # the plugin never shows up.
        entry_src = SCRIPT_DIR / "pcm_entrypoint.py"
        if not entry_src.is_file():
            raise RuntimeError(f"missing PCM entry shim template: {entry_src}")
        (plugins_dir / "__init__.py").write_text(
            entry_src.read_text().replace("@VERSION@", version)
        )
        print("[packager] Wrote PCM entry shim -> plugins/__init__.py")

        # ── 4. C++ native extensions ────────────────────────────────────────
        dest_native = plugin_pkg / "pi" / "native"
        dest_native.mkdir(parents=True, exist_ok=True)
        for so in native_so_paths:
            shutil.copy2(so, dest_native / so.name)
            print(f"[packager] Bundled {so.name}")

        # ── Resources ───────────────────────────────────────────────────────
        icon_dir_res = resources_dir / "icons"
        src_icon_dir = SUITE_DIR / "resources" / "icons"
        if src_icon_dir.exists():
            shutil.copytree(str(src_icon_dir), str(icon_dir_res))

        # ── 5. Vendor bundle (default-on when populated) ────────────────────
        # Runtime detection (app/config.py) looks for the bundle INSIDE the
        # package at simsuite/vendor/openems/ — NOT under resources/. The
        # copytree above deliberately excludes *.so (stale-binary guard), so
        # here we overlay the populated vendor tree including binaries.
        # This overlay used to be opt-in (--include-vendor): a bare build
        # silently shipped a zip whose openEMS python bindings (all *.so)
        # were dropped by the ignore filter — v0.4.8 caught that before
        # release. Default-on now, plus the section-6b zip guard below.
        vendor_src = SUITE_DIR / "vendor" / "openems"
        vendor_included = (args.include_vendor or not args.no_vendor)
        if vendor_included:
            if (vendor_src / "lib").is_dir():
                size_mb = sum(f.stat().st_size for f in vendor_src.rglob("*") if f.is_file()) / 1e6
                print(f"[packager] Including vendor bundle ({size_mb:.1f} MB) -> plugins/simsuite/vendor/openems")
                shutil.copytree(str(vendor_src), str(plugin_pkg / "vendor" / "openems"),
                                dirs_exist_ok=True,
                                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            else:
                print("[packager] WARNING: vendor/openems/lib not populated — "
                      "zip will lack openEMS bindings (use scripts/build_openems.py)")

        # ── 6. Write the .zip ────────────────────────────────────────────────
        # KiCad PCM looks for metadata.json at the ARCHIVE ROOT, with plugins/
        # and resources/ alongside it.  Wrapping everything in a top-level
        # kicad-simsuite-<ver>/ folder makes PCM report "archive does not
        # contain a valid metadata.json file", so write the entries un-prefixed.
        output.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(str(output), "w", zipfile.ZIP_DEFLATED) as zf:
            zip_write_file(zf, plugin_root / "metadata.json", "metadata.json")
            zip_write_dir(zf, plugins_dir, PLUGIN_SUBDIR)
            zip_write_dir(zf, resources_dir.parent, RESOURCES_SUBDIR)

        # ── 6b. Zip contents guard ───────────────────────────────────────────
        # Fail the build rather than release a zip missing required binaries:
        # openEMS python bindings for every ABI dir in the source tree, and
        # the native fast solver when it exists on disk.  (The v0.4.8 build
        # initially dropped ALL bindings *.so files when the vendor overlay
        # was skipped — this guard makes that impossible to ship.)
        with zipfile.ZipFile(str(output)) as zf:
            zip_names = zf.namelist()
        pkg_prefix = f"{PLUGIN_SUBDIR}/simsuite/"
        missing: list[str] = []
        if vendor_included and (vendor_src / "lib").is_dir():
            for pydir in sorted((vendor_src / "lib").glob("python3.*")):
                rel = f"vendor/openems/lib/{pydir.name}/site-packages/openEMS/"
                if not any(n.startswith(pkg_prefix + rel) and n.endswith(".so")
                           for n in zip_names):
                    missing.append(pkg_prefix + rel + "*.so")
        native_src = SUITE_DIR / "pi" / "native"
        if (any(native_src.glob("_fast_solver*.so"))
                and not any(n.startswith(pkg_prefix + "pi/native/_fast_solver")
                            for n in zip_names)):
            missing.append(pkg_prefix + "pi/native/_fast_solver*.so")
        if missing:
            raise RuntimeError(
                "zip guard FAILED — required binaries missing from package:\n  "
                + "\n  ".join(missing))
        print("[packager] zip guard: OK (openEMS bindings + native solver present)")

        size = output.stat().st_size
        print(f"\n[packager] ✓ Package written  {output}")
        print(f"[packager]   Size: {size / 1e6:.1f} MB")

        # ── 7. Print install help ──────────────────────────────────────────
        print("""
[packager] Installation:
  KiCad → Tools → Plugin and Content Manager → Install from File...
  PCM extracts plugins/ into:
    ~/.local/share/kicad/<ver>/3rdparty/plugins/<identifier>/
  The entry shim registers the "KiCad SimSuite" toolbar action on import
  (KiCad 9/10).  Board data is read over the KiCad IPC API.
""")

    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
