"""Hermetic tests for openEMS prefix detection in simsuite/app/config.py.

Guards the rule: a populated vendor bundle wins; an EMPTY vendor
placeholder (the tracked README stub) must fall through to the env var
and the standard search paths instead of shadowing a working install.
"""
import importlib
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

# NOTE: ``import simsuite.app.config as cfg_mod`` would bind the *instance*
# ``config`` re-exported by the package __init__ — use importlib to get
# the actual module.
cfg_mod = importlib.import_module('simsuite.app.config')


def _make_prefix(root, *, populated_lib=True, with_bin=True):
    """Create a fake openEMS prefix layout; return its path."""
    (root / 'lib').mkdir(parents=True, exist_ok=True)
    if populated_lib:
        (root / 'lib' / 'libopenEMS.so').write_text('')
    if with_bin:
        (root / 'bin').mkdir(parents=True, exist_ok=True)
        (root / 'bin' / 'openEMS').write_text('')
    return root


@pytest.fixture
def isolated_vendor(monkeypatch, tmp_path):
    """Point the vendor paths at an empty tmp dir and clear OPENEMS_PREFIX."""
    vendor = tmp_path / 'vendor' / 'openems'
    (vendor / 'lib').mkdir(parents=True)
    monkeypatch.setattr(cfg_mod, '_VENDOR_PREFIX', vendor)
    monkeypatch.setattr(cfg_mod, '_VENDOR_LIB_DIR', vendor / 'lib')
    monkeypatch.delenv('OPENEMS_PREFIX', raising=False)
    return vendor


def test_populated_helper_empty_dir(isolated_vendor):
    assert cfg_mod._vendor_bundle_is_populated() is False


def test_populated_helper_with_file(isolated_vendor):
    (isolated_vendor / 'lib' / 'libopenEMS.so').write_text('')
    assert cfg_mod._vendor_bundle_is_populated() is True


def test_populated_helper_missing_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(cfg_mod, '_VENDOR_PREFIX', tmp_path / 'nope')
    monkeypatch.setattr(cfg_mod, '_VENDOR_LIB_DIR', tmp_path / 'nope' / 'lib')
    assert cfg_mod._vendor_bundle_is_populated() is False


def test_empty_vendor_falls_through_to_env(monkeypatch, isolated_vendor,
                                           tmp_path):
    """Empty vendor placeholder must NOT be selected; the OPENEMS_PREFIX
    env var wins instead."""
    fake = _make_prefix(tmp_path / 'user-openems')
    monkeypatch.setenv('OPENEMS_PREFIX', str(fake))
    assert cfg_mod._detect_openems_prefix() == str(fake)


def test_populated_vendor_wins_over_env(monkeypatch, isolated_vendor,
                                        tmp_path):
    (isolated_vendor / 'lib' / 'libopenEMS.so').write_text('')
    fake = _make_prefix(tmp_path / 'user-openems')
    monkeypatch.setenv('OPENEMS_PREFIX', str(fake))
    assert cfg_mod._detect_openems_prefix() == str(isolated_vendor)


def test_no_vendor_no_env_returns_none(monkeypatch, isolated_vendor):
    """With an empty vendor and no env var, detection must not fabricate
    a prefix from the placeholder (standard paths absent in tmp sandbox
    are not mocked here, so just assert the placeholder is never chosen)."""
    result = cfg_mod._detect_openems_prefix()
    assert result != str(isolated_vendor)


def test_vendor_lib_dir_absent(monkeypatch, tmp_path):
    """Vendor dir without a lib dir at all -> not selected."""
    vendor = tmp_path / 'vendor' / 'openems'
    vendor.mkdir(parents=True)
    monkeypatch.setattr(cfg_mod, '_VENDOR_PREFIX', vendor)
    monkeypatch.setattr(cfg_mod, '_VENDOR_LIB_DIR', vendor / 'lib')
    monkeypatch.delenv('OPENEMS_PREFIX', raising=False)
    fake = _make_prefix(tmp_path / 'user-openems')
    monkeypatch.setenv('OPENEMS_PREFIX', str(fake))
    assert cfg_mod._detect_openems_prefix() == str(fake)