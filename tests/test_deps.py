"""Unit tests for ``simsuite.app.deps`` — the runtime dependency bootstrap.

Headless by design: the module is wx-free, and every test here avoids real
network/pip activity — ``subprocess.Popen``, ``_pip_command`` and
``_module_available`` are monkeypatched where a real run would otherwise
be spawned.  The deps directory is redirected with the documented
``SIMSUITE_DEPS_DIR`` environment override into ``tmp_path``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from simsuite.app import deps

# ---------------------------------------------------------------------------
# import_name mapping
# ---------------------------------------------------------------------------

class TestImportNames:
    def test_known_mappings(self):
        assert deps.import_name("kicad-python") == "kipy"
        assert deps.import_name("scikit-rf") == "scikit_rf"
        assert deps.import_name("protobuf") == "google.protobuf"

    def test_default_replaces_hyphen(self):
        assert deps.import_name("json-schema") == "json_schema"

    def test_plain_name_unchanged(self):
        assert deps.import_name("numpy") == "numpy"

    def test_matplotlib_probes_wx_backend(self):
        # Fedora's python3-matplotlib rpm ships without backend_wx* files;
        # the presence check must probe the WXAgg submodule, not the top
        # package, or a feature-less system copy passes the check.
        assert (
            deps.import_name("matplotlib") == "matplotlib.backends.backend_wxagg"
        )


class TestIncompleteSystemCopy:
    """Regression: KiCad's python may not see user-site, resolving Fedora's
    RPM matplotlib (which ships without the wx backends) — board_canvas then
    died on backend_wxagg while check_deps reported everything fine.  The
    dotted-name probe must classify the incomplete copy as missing so the
    first-run installer fetches a complete matplotlib into the deps cache.
    """

    @staticmethod
    def _fake_site(tmp_path: Path, with_wxagg: bool) -> Path:
        site = tmp_path / "site"
        backends = site / "matplotlib" / "backends"
        backends.mkdir(parents=True)
        (site / "matplotlib" / "__init__.py").write_text("")
        (backends / "__init__.py").write_text("")
        if with_wxagg:
            (backends / "backend_wxagg.py").write_text("")
        return site

    def test_dotted_probe_detects_missing_wxagg(self, tmp_path, monkeypatch):
        site = self._fake_site(tmp_path, with_wxagg=False)
        monkeypatch.setattr(sys, "path", [str(site)])
        probe = deps.import_name("matplotlib")
        assert deps._module_available(probe) is False
        # Completing the tree flips the probe — the file check, not luck.
        (site / "matplotlib" / "backends" / "backend_wxagg.py").write_text("")
        assert deps._module_available(probe) is True

    def test_dep_available_false_for_rpm_style_matplotlib(self, tmp_path, monkeypatch):
        site = self._fake_site(tmp_path, with_wxagg=False)
        monkeypatch.setattr(sys, "path", [str(site)])
        assert deps._dep_available("matplotlib") is False
        # A complete copy passes the presence half.
        (site / "matplotlib" / "backends" / "backend_wxagg.py").write_text("")
        assert deps._module_available(deps.import_name("matplotlib")) is True


# ---------------------------------------------------------------------------
# deps_dir platform layout
# ---------------------------------------------------------------------------

class TestDepsDir:
    def test_env_override_wins(self, tmp_path, monkeypatch):
        target = tmp_path / "custom-deps"
        monkeypatch.setenv("SIMSUITE_DEPS_DIR", str(target))
        assert deps.deps_dir() == target

    def test_linux_xdg_layout(self, tmp_path, monkeypatch):
        monkeypatch.delenv("SIMSUITE_DEPS_DIR", raising=False)
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
        assert deps.deps_dir() == (
            tmp_path / "xdg" / "kicad" / "simsuite" / "_deps"
        )

    def test_linux_default_home_layout(self, monkeypatch):
        monkeypatch.delenv("SIMSUITE_DEPS_DIR", raising=False)
        monkeypatch.delenv("XDG_DATA_HOME", raising=False)
        assert deps.deps_dir() == (
            Path.home() / ".local" / "share" / "kicad" / "simsuite" / "_deps"
        )

    def test_darwin_layout(self, tmp_path, monkeypatch):
        monkeypatch.delenv("SIMSUITE_DEPS_DIR", raising=False)
        monkeypatch.setattr(deps.sys, "platform", "darwin")
        monkeypatch.setattr(deps.Path, "home", classmethod(
            lambda cls: tmp_path))
        assert deps.deps_dir() == (
            tmp_path / "Library" / "Application Support"
            / "kicad" / "simsuite" / "_deps"
        )


# ---------------------------------------------------------------------------
# sys.path handling
# ---------------------------------------------------------------------------

class TestAddDepsDirToPath:
    def test_appended_when_dir_exists(self, tmp_path, monkeypatch):
        monkeypatch.setenv("SIMSUITE_DEPS_DIR", str(tmp_path))
        target = str(tmp_path)
        monkeypatch.setattr(sys, "path",
                            [p for p in sys.path if p != target])
        deps._add_deps_dir_to_path()
        assert target in sys.path
        # idempotent — never duplicated
        deps._add_deps_dir_to_path()
        assert sys.path.count(target) == 1

    def test_not_appended_when_dir_missing(self, tmp_path, monkeypatch):
        missing = tmp_path / "does-not-exist"
        monkeypatch.setenv("SIMSUITE_DEPS_DIR", str(missing))
        target = str(missing)
        monkeypatch.setattr(sys, "path",
                            [p for p in sys.path if p != target])
        deps._add_deps_dir_to_path()
        assert target not in sys.path


# ---------------------------------------------------------------------------
# check_deps
# ---------------------------------------------------------------------------

class TestCheckDeps:
    def test_all_available(self, monkeypatch):
        monkeypatch.setattr(deps, "_module_available", lambda m: True)
        missing_required, missing_optional = deps.check_deps()
        assert missing_required == []
        assert missing_optional == []

    def test_reports_missing_required_and_optional(self, monkeypatch):
        # Only numpy is importable.
        monkeypatch.setattr(deps, "_module_available",
                            lambda m: m == "numpy")
        missing_required, missing_optional = deps.check_deps()
        assert "numpy" not in missing_required
        assert set(missing_required) == set(deps.REQUIRED_DEPS) - {"numpy"}
        # Optional deps are reported but never auto-installed.
        assert "scikit-rf" in missing_optional
        assert "h5py" in missing_optional

    def test_broken_parent_package_counts_as_missing(self, monkeypatch):
        # Dotted names are filesystem-probed without importing: a package
        # tree absent from every sys.path entry counts as missing.
        saved_path = list(sys.path)
        try:
            sys.path[:] = []
            assert deps._module_available("google.protobuf") is False
            assert deps._module_available("matplotlib.backends.backend_wxagg") is False
        finally:
            sys.path[:] = saved_path

        # Top-level names still go through find_spec; a find_spec that raises
        # (broken environment) must be swallowed, not crash the probe.
        def fake(mod_name):
            raise ValueError("missing parent package")

        monkeypatch.setattr(deps.importlib.util, "find_spec", fake)
        assert deps._module_available("kipy") is False


# ---------------------------------------------------------------------------
# install_missing — failure branches (no real pip)
# ---------------------------------------------------------------------------

class _FakeProc:
    """Stand-in for subprocess.Popen with canned output and exit code."""

    def __init__(self, lines=(), rc=0):
        self.stdout = iter(lines)
        self._rc = rc

    def wait(self, timeout=None):
        return self._rc


class TestInstallMissing:
    def test_empty_list_is_noop(self):
        ok, msg = deps.install_missing([])
        assert ok
        assert "Nothing to install" in msg

    def test_no_pip_found_gives_manual_hint(self, tmp_path, monkeypatch):
        monkeypatch.setenv("SIMSUITE_DEPS_DIR", str(tmp_path / "d"))
        monkeypatch.setattr(deps, "_pip_command", lambda: None)
        ok, msg = deps.install_missing(["numpy"])
        assert not ok
        assert "python3 -m pip install --target" in msg

    def test_unwritable_target_dir(self, tmp_path, monkeypatch):
        # A regular file where the deps dir should be -> mkdir fails.
        blocker = tmp_path / "blocker"
        blocker.write_text("x")
        monkeypatch.setenv("SIMSUITE_DEPS_DIR", str(blocker))
        ok, msg = deps.install_missing(["numpy"])
        assert not ok
        assert "Cannot create dependency directory" in msg

    def test_popen_failure(self, tmp_path, monkeypatch):
        monkeypatch.setenv("SIMSUITE_DEPS_DIR", str(tmp_path / "d"))
        monkeypatch.setattr(deps, "_pip_command",
                            lambda: [sys.executable, "-m", "pip"])

        def boom(*a, **k):
            raise OSError("nope")
        monkeypatch.setattr(deps.subprocess, "Popen", boom)
        ok, msg = deps.install_missing(["numpy"])
        assert not ok
        assert "Failed to start pip" in msg

    def test_nonzero_exit_reports_tail(self, tmp_path, monkeypatch):
        target = tmp_path / "d"
        monkeypatch.setenv("SIMSUITE_DEPS_DIR", str(target))
        monkeypatch.setattr(deps, "_pip_command",
                            lambda: [sys.executable, "-m", "pip"])
        monkeypatch.setattr(
            deps.subprocess, "Popen",
            lambda *a, **k: _FakeProc(lines=["ERROR: could not find", "boom"],
                                      rc=1),
        )
        ok, msg = deps.install_missing(["numpy"])
        assert not ok
        assert "pip install failed" in msg
        assert "boom" in msg  # tail of output included

    def test_success_records_marker_and_path(self, tmp_path, monkeypatch):
        target = tmp_path / "site"
        monkeypatch.setenv("SIMSUITE_DEPS_DIR", str(target))
        monkeypatch.setattr(sys, "path", list(sys.path))
        monkeypatch.setattr(deps, "_pip_command",
                            lambda: [sys.executable, "-m", "pip"])
        monkeypatch.setattr(
            deps.subprocess, "Popen",
            lambda *a, **k: _FakeProc(lines=["Successfully installed"], rc=0),
        )
        monkeypatch.setattr(deps, "_module_available", lambda m: True)

        progress_lines: list[str] = []
        ok, msg = deps.install_missing(
            ["numpy"], progress=progress_lines.append)
        assert ok
        assert "Successfully installed: numpy" in msg
        # Marker file written for diagnostics.
        marker = json.loads((target / deps._MARKER_NAME).read_text())
        assert marker["installed"] == ["numpy"]
        assert "python" in marker and "timestamp" in marker
        # Deps dir appended to sys.path so packages import in-process.
        assert str(target) in sys.path
        # Progress callback streamed pip output.
        assert "Successfully installed" in progress_lines

    def test_post_install_verify_failure(self, tmp_path, monkeypatch):
        target = tmp_path / "d"
        monkeypatch.setenv("SIMSUITE_DEPS_DIR", str(target))
        monkeypatch.setattr(sys, "path", list(sys.path))
        monkeypatch.setattr(deps, "_pip_command",
                            lambda: [sys.executable, "-m", "pip"])
        monkeypatch.setattr(
            deps.subprocess, "Popen", lambda *a, **k: _FakeProc(rc=0))
        # pip "succeeded" but nothing is importable afterwards.
        monkeypatch.setattr(deps, "_module_available", lambda m: False)
        ok, msg = deps.install_missing(["numpy"])
        assert not ok
        assert "still cannot be imported" in msg
        assert "numpy" in msg


# ---------------------------------------------------------------------------
# marker writing
# ---------------------------------------------------------------------------

class TestWriteMarker:
    def test_marker_content(self, tmp_path, monkeypatch):
        monkeypatch.setenv("SIMSUITE_DEPS_DIR", str(tmp_path))
        deps._write_marker(["scipy", "numpy"])
        marker = json.loads((tmp_path / deps._MARKER_NAME).read_text())
        assert marker["installed"] == ["numpy", "scipy"]  # sorted

    def test_marker_failure_never_raises(self, tmp_path, monkeypatch):
        # deps_dir points at a regular file -> write fails -> swallowed.
        blocker = tmp_path / "blocker"
        blocker.write_text("x")
        monkeypatch.setenv("SIMSUITE_DEPS_DIR", str(blocker))
        deps._write_marker(["numpy"])  # must not raise


# ---------------------------------------------------------------------------
# interpreter / pip probes
# ---------------------------------------------------------------------------

class TestProbes:
    def test_probe_real_interpreter(self):
        assert deps._probe_interpreter(sys.executable) == sys.version_info[:2]

    def test_probe_missing_exe(self):
        assert deps._probe_interpreter("/nonexistent/python") is None

    def test_probe_garbage_output(self):
        # /bin/echo prints the -c code instead of a version -> ValueError
        # path must be caught, returning None.
        assert deps._probe_interpreter("/bin/echo") is None

    def test_probe_pip_missing_exe(self):
        assert deps._probe_pip(["/nonexistent/exe"]) is False


# ---------------------------------------------------------------------------
# ensure_deps / bootstrap_dependencies wiring
# ---------------------------------------------------------------------------

class TestEnsureDeps:
    def test_fast_path_when_complete(self, monkeypatch):
        monkeypatch.setattr(deps, "check_deps", lambda: ([], []))
        ok, msg = deps.ensure_deps()
        assert ok
        assert "available" in msg

    def test_delegates_missing_to_install(self, monkeypatch):
        monkeypatch.setattr(deps, "check_deps", lambda: (["numpy"], []))
        seen: dict = {}

        def fake_install(pkgs, progress=None):
            seen["pkgs"] = pkgs
            return True, "installed"
        monkeypatch.setattr(deps, "install_missing", fake_install)
        ok, _msg = deps.ensure_deps()
        assert ok
        assert seen["pkgs"] == ["numpy"]

    def test_bootstrap_dependencies_wraps_ensure(self, monkeypatch):
        seen: dict = {}

        def fake_ensure(progress=None):
            seen["progress"] = progress
            return True, "ok"
        monkeypatch.setattr(deps, "ensure_deps", fake_ensure)
        ok, msg = deps.bootstrap_dependencies()
        assert (ok, msg) == (True, "ok")
        assert "progress" in seen  # keyword was forwarded

    def test_real_ensure_deps_fast_path_in_venv(self):
        # Integration smoke: in the dev venv all REQUIRED deps are present,
        # so ensure_deps must take the no-subprocess fast path.
        missing, _ = deps.check_deps()
        pytest.skip("required deps missing in this environment") if missing else None
        ok, msg = deps.ensure_deps()
        assert ok, msg
