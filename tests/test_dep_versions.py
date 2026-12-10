"""Version-aware dependency checks — stale system copies must not pass.

Regression: Fedora ships ``python3-protobuf`` 3.19.6 in system
site-packages.  A presence-only ``find_spec()`` probe counted it as
"protobuf installed", so the bootstrap never installed a working version
and kipy's generated protobuf code died at import with
``cannot import name 'runtime_version' from 'google.protobuf'``.
"""
from __future__ import annotations

import sys

from simsuite.app import deps


def test_parse_version_handles_suffixes():
    assert deps._parse_version("5.29.6") == (5, 29, 6)
    assert deps._parse_version("3.19.6") == (3, 19, 6)
    assert deps._parse_version("6.33.6rc1") == (6, 33, 6)
    assert deps._parse_version("0.10.0") == (0, 10, 0)
    assert deps._parse_version("garbage") == (0,)


def test_spec_range():
    floor, ceiling = deps._spec_range(">=5.29,<6")
    assert floor == (5, 29)
    assert ceiling == (6,)
    floor, ceiling = deps._spec_range(">=0.9,<0.10.0")
    assert floor == (0, 9)
    assert ceiling == (0, 10, 0)


def test_dep_available_version_bounds(monkeypatch):
    monkeypatch.setattr(deps, "_module_available", lambda m: True)
    monkeypatch.setattr(deps, "_pkg_version", lambda name: "3.19.6")
    assert deps._dep_available("protobuf") is False  # stale system copy
    monkeypatch.setattr(deps, "_pkg_version", lambda name: "5.29.6")
    assert deps._dep_available("protobuf") is True
    monkeypatch.setattr(deps, "_pkg_version", lambda name: "6.33.6")
    assert deps._dep_available("protobuf") is False  # above kipy's <6 ceiling


def test_dep_available_absent_module(monkeypatch):
    monkeypatch.setattr(deps, "_module_available", lambda m: False)
    monkeypatch.setattr(deps, "_pkg_version", lambda name: "5.29.6")
    assert deps._dep_available("protobuf") is False


def test_dep_available_no_spec_is_presence_only(monkeypatch):
    monkeypatch.setattr(deps, "_module_available", lambda m: True)
    monkeypatch.setattr(deps, "_pkg_version", lambda name: "0.0.1")
    assert deps._dep_available("numpy") is True
    assert deps._dep_available("matplotlib") is True


def test_check_deps_flags_only_stale(monkeypatch, tmp_path):
    # Simulate: everything present; only protobuf is a stale system copy.
    versions = {"protobuf": "3.19.6", "pynng": "0.9.0", "jsonschema": "4.26.0"}
    monkeypatch.setattr(deps, "_module_available", lambda m: True)
    monkeypatch.setattr(
        deps, "_pkg_version", lambda name: versions.get(name, "9.9.9")
    )
    monkeypatch.setattr(deps, "deps_dir", lambda: tmp_path / "absent")
    missing, _optional = deps.check_deps()
    assert missing == ["protobuf"]


def test_add_deps_dir_precedes_system_site(monkeypatch, tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    user_site = tmp_path / "user-site"
    user_site.mkdir()
    system = tmp_path / "system-site"
    system.mkdir()
    monkeypatch.setattr(deps, "deps_dir", lambda: cache)

    import site as site_mod

    monkeypatch.setattr(site_mod, "getusersitepackages", lambda: str(user_site))
    monkeypatch.setattr(site_mod, "getsitepackages", lambda: [str(system)])

    saved = list(sys.path)
    try:
        # Interpreter where system site-packages is already on sys.path.
        sys.path[:] = [p for p in sys.path if p] + [str(system)]
        deps._add_deps_dir_to_path()
        assert str(cache) in sys.path
        assert str(user_site) in sys.path
        # Both must precede the (possibly stale) system site-packages.
        assert sys.path.index(str(cache)) < sys.path.index(str(system))
        assert sys.path.index(str(user_site)) < sys.path.index(str(system))
        # Cache first: SimSuite-managed installs are the freshest.
        assert sys.path.index(str(cache)) < sys.path.index(str(user_site))
    finally:
        sys.path[:] = saved


def test_pip_spec_pins_version_sensitive():
    assert deps._pip_spec("protobuf") == "protobuf>=5.29,<6"
    assert deps._pip_spec("pynng") == "pynng>=0.9,<0.10.0"
    assert deps._pip_spec("jsonschema") == "jsonschema>=4.23,<5"
    assert deps._pip_spec("numpy") == "numpy"


def test_matplotlib_probe_requires_wx_backend(monkeypatch, tmp_path):
    """Regression: Fedora's matplotlib rpm lacks backend_wxagg files.

    The probe must check the WXAgg submodule (not the top-level package)
    and must NOT import matplotlib: find_spec() on a dotted name imports
    the parent and pins whichever copy sys.path resolves first, so a
    feature-less system copy would survive the deps-cache install.
    """
    rpm_like = tmp_path / "rpm-site"
    (rpm_like / "matplotlib" / "backends").mkdir(parents=True)
    (rpm_like / "matplotlib" / "__init__.py").write_text("")
    (rpm_like / "matplotlib" / "backends" / "backend_agg.py").write_text("")
    # No backend_wxagg.py — exactly the Fedora rpm layout.

    pip_like = tmp_path / "pip-site"
    (pip_like / "matplotlib" / "backends").mkdir(parents=True)
    (pip_like / "matplotlib" / "__init__.py").write_text("")
    (pip_like / "matplotlib" / "backends" / "backend_wxagg.py").write_text("")

    saved_path = list(sys.path)
    mpl_before = sys.modules.get("matplotlib")  # other tests may have it loaded
    try:
        sys.path[:] = [str(rpm_like)]
        assert deps._module_available("matplotlib.backends.backend_wxagg") is False
        # The probe must never import/rebind matplotlib.
        assert sys.modules.get("matplotlib") is mpl_before

        sys.path[:] = [str(pip_like), str(rpm_like)]
        assert deps._module_available("matplotlib.backends.backend_wxagg") is True
        assert sys.modules.get("matplotlib") is mpl_before
    finally:
        sys.path[:] = saved_path
