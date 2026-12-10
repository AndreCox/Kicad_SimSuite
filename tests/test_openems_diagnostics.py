"""Regression tests for the openEMS-unavailability reason + diagnostics.

Bug #2 hardening: the EM panel must never crash when the bindings' .so
load raises OSError (missing shared library) instead of ImportError,
and must keep the exact exception text for the panel-log diagnostics
block — the difference between "works in my harness" and "fails inside
KiCad" is almost always one of those lines.
"""
import sys
import types

import pytest

from simsuite.app.config import SimSuiteConfig


class _RaiseFinder:
    """meta_path hook raising *exc* when 'openEMS' is imported."""

    def __init__(self, exc):
        self._exc = exc

    def find_spec(self, name, path=None, target=None):
        if name == "openEMS":
            raise self._exc
        return None


@pytest.fixture
def bare_config():
    cfg = SimSuiteConfig.__new__(SimSuiteConfig)
    cfg.openems_prefix = "/fake/prefix"
    cfg.openems_python = None
    cfg.openems_is_vendor = True
    cfg._openems_import_error = None
    return cfg


@pytest.fixture
def raising_openems(monkeypatch):
    def _install(exc):
        # Drop any cached module so the meta_path finder is consulted.
        monkeypatch.delitem(sys.modules, "openEMS", raising=False)
        monkeypatch.setattr(
            sys, "meta_path", [_RaiseFinder(exc), *sys.meta_path])
    return _install


def test_h5py_reason_unchanged(bare_config, raising_openems):
    raising_openems(ModuleNotFoundError("No module named 'h5py'"))
    assert bare_config.openems_unavailable_reason() == "h5py missing"


def test_generic_import_error_captured(bare_config, raising_openems):
    raising_openems(ModuleNotFoundError("No module named 'openEMS'"))
    assert bare_config.openems_unavailable_reason() == "openEMS import error"
    assert "ModuleNotFoundError" in bare_config._openems_import_error


def test_oserror_is_load_error_not_crash(bare_config, raising_openems):
    # A bindings .so whose libopenEMS.so.0 cannot be found raises OSError
    # from the dynamic loader — previously uncaught (would crash the panel).
    raising_openems(OSError(
        "libopenEMS.so.0: cannot open shared object file"))
    assert bare_config.openems_unavailable_reason() == "openEMS load error"
    diag = bare_config.openems_diagnostics()
    assert "OSError" in diag and "libopenEMS.so.0" in diag


def test_unexpected_exception_captured(bare_config, raising_openems):
    raising_openems(RuntimeError("boom"))
    reason = bare_config.openems_unavailable_reason()
    assert reason == "openEMS load error"
    assert "RuntimeError" in bare_config._openems_import_error


def test_diagnostics_lines(bare_config, raising_openems):
    raising_openems(OSError("disk on fire"))
    bare_config.openems_unavailable_reason()
    diag = bare_config.openems_diagnostics()
    for key in ("prefix:", "python:", "vendor bundle:", "import error:",
                "h5py:"):
        assert key in diag, f"missing {key!r} in diagnostics"
    assert "/fake/prefix" in diag
    assert "disk on fire" in diag


def test_healthy_import_gives_analytical_only(bare_config, monkeypatch):
    # A cached module makes `import openEMS` succeed regardless of env.
    monkeypatch.setitem(sys.modules, "openEMS", types.ModuleType("openEMS"))
    assert bare_config.openems_unavailable_reason() == "analytical only"
    assert bare_config._openems_import_error is None
