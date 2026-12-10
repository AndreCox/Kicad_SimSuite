"""Hermetic tests for openEMS prefix detection in simsuite/app/config.py.

Guards the rule: a populated vendor bundle wins ONLY when its Python
bindings match the running interpreter's ABI; an EMPTY placeholder (the
tracked README stub) or an ABI-mismatched bundle (e.g. python3.11
bindings while running 3.12) must fall through to the env var and the
standard search paths instead of shadowing a working install.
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
    """Vendor wins when populated AND its bindings match the current ABI."""
    (isolated_vendor / 'lib' / 'libopenEMS.so').write_text('')
    tag = f"python{sys.version_info.major}.{sys.version_info.minor}"
    (isolated_vendor / 'lib' / tag / 'site-packages').mkdir(parents=True)
    fake = _make_prefix(tmp_path / 'user-openems')
    monkeypatch.setenv('OPENEMS_PREFIX', str(fake))
    assert cfg_mod._detect_openems_prefix() == str(isolated_vendor)


def test_abi_mismatched_vendor_does_not_shadow(monkeypatch, isolated_vendor,
                                               tmp_path):
    """REGRESSION (2026-12-09): a vendor bundle whose bindings are tagged
    for a DIFFERENT python must not win — the child interpreter could
    never import cpython-3XX .so files from it, and selecting its prefix
    shadowed the working user install (FDTD runs died with
    'No module named CSXCAD.CSXCAD')."""
    (isolated_vendor / 'lib' / 'libopenEMS.so').write_text('')
    other = f"python{sys.version_info.major}.{sys.version_info.minor + 1}"
    (isolated_vendor / 'lib' / other / 'site-packages').mkdir(parents=True)
    fake = _make_prefix(tmp_path / 'user-openems')
    monkeypatch.setenv('OPENEMS_PREFIX', str(fake))
    assert cfg_mod._detect_openems_prefix() == str(fake)


def test_vendor_bindings_only_no_lib_still_wins_if_matching(monkeypatch,
                                                            isolated_vendor,
                                                            tmp_path):
    """Bindings matching the current ABI are sufficient even if the vendor
    lib dir holds no extra .so files (bindings-only bundle)."""
    tag = f"python{sys.version_info.major}.{sys.version_info.minor}"
    (isolated_vendor / 'lib' / tag / 'site-packages').mkdir(parents=True)
    fake = _make_prefix(tmp_path / 'user-openems')
    monkeypatch.setenv('OPENEMS_PREFIX', str(fake))
    assert cfg_mod._detect_openems_prefix() == str(isolated_vendor)


def test_resolve_vendor_python_requires_exact_abi(monkeypatch, isolated_vendor):
    """_resolve_vendor_python returns None (not 'any python* dir') when
    the vendor bundle has no bindings for the running interpreter."""
    monkeypatch.setattr(cfg_mod, '_VENDOR_PYTHON', None)
    other = f"python{sys.version_info.major}.{sys.version_info.minor + 1}"
    (isolated_vendor / 'lib' / other / 'site-packages').mkdir(parents=True)
    assert cfg_mod._resolve_vendor_python() is None


def test_build_env_mismatched_bindings_not_on_pythonpath(monkeypatch,
                                                         tmp_path):
    """REGRESSION: _build_env_for_subprocess must NOT put an ABI-mismatched
    site-packages dir on the child's PYTHONPATH (old code fell back to
    candidates[0], loading unloadable cpython-3XX .so files)."""
    monkeypatch.delenv('PYTHONPATH', raising=False)
    prefix = tmp_path / 'openems'
    other = f"python{sys.version_info.major}.{sys.version_info.minor + 1}"
    sp_bad = prefix / 'lib' / other / 'site-packages'
    sp_bad.mkdir(parents=True)
    env = cfg_mod._build_env_for_subprocess(prefix,
                                            py_version=(sys.version_info.major,
                                                         sys.version_info.minor))
    entries = env.get('PYTHONPATH', '').split(os.pathsep)
    assert str(sp_bad) not in entries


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


def test_build_env_uses_child_py_version(monkeypatch, tmp_path):
    """py_version must select the site-packages dir on PYTHONPATH —
    Cython bindings are ABI-tagged, so a 3.10 child cannot load
    cpython-312 .so files and vice versa."""
    monkeypatch.delenv('PYTHONPATH', raising=False)
    prefix = tmp_path / 'openems'
    for tag in ('python3.10', 'python3.12'):
        sp = prefix / 'lib' / tag / 'site-packages'
        sp.mkdir(parents=True)
        (sp / 'openEMS').mkdir()
    env = cfg_mod._build_env_for_subprocess(prefix, py_version=(3, 10))
    entries = env['PYTHONPATH'].split(os.pathsep)
    assert str(prefix / 'lib' / 'python3.10' / 'site-packages') in entries
    env12 = cfg_mod._build_env_for_subprocess(prefix, py_version=(3, 12))
    entries12 = env12['PYTHONPATH'].split(os.pathsep)
    assert str(prefix / 'lib' / 'python3.12' / 'site-packages') in entries12


def test_build_env_default_uses_parent_version(monkeypatch, tmp_path):
    """Omitting py_version defaults to the parent interpreter's tag."""
    monkeypatch.delenv('PYTHONPATH', raising=False)
    prefix = tmp_path / 'openems'
    tag = f"python{sys.version_info.major}.{sys.version_info.minor}"
    sp = prefix / 'lib' / tag / 'site-packages'
    sp.mkdir(parents=True)
    env = cfg_mod._build_env_for_subprocess(prefix)
    assert str(sp) in env['PYTHONPATH'].split(os.pathsep)


def test_subprocess_env_py_version_forwarding(monkeypatch, tmp_path):
    """SimSuiteConfig.subprocess_env(py_version=...) forwards the CHILD
    version; py_version=None returns the cached parent-tagged env;
    no prefix -> None."""
    monkeypatch.delenv('PYTHONPATH', raising=False)
    prefix = tmp_path / 'openems'
    sp = prefix / 'lib' / 'python3.11' / 'site-packages'
    sp.mkdir(parents=True)
    cfg = cfg_mod.SimSuiteConfig.__new__(cfg_mod.SimSuiteConfig)
    cfg.openems_prefix = str(prefix)
    cfg._subprocess_env = {'PYTHONPATH': 'cached'}
    env = cfg.subprocess_env(py_version=(3, 11))
    assert str(sp) in env['PYTHONPATH'].split(os.pathsep)
    assert cfg.subprocess_env() == {'PYTHONPATH': 'cached'}
    cfg_nopfx = cfg_mod.SimSuiteConfig.__new__(cfg_mod.SimSuiteConfig)
    cfg_nopfx.openems_prefix = None
    assert cfg_nopfx.subprocess_env(py_version=(3, 11)) is None
