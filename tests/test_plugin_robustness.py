"""Regression tests for the in-KiCad first-run flows.

WorkerDialog used to call ``GetAffirmativeButton()`` — an API that does not
exist in wxPython — which crashed the dependency-install dialog inside KiCad
(`AttributeError: 'WorkerDialog' object has no attribute 'GetAffirmativeButton'`)
the first time a user clicked "Install now".  The dialog test below exercises
the exact construction + completion path headlessly.

The deps test pins the user-site sys.path addition: dependency detection must
see ``pip install --user`` packages even when KiCad's embedded interpreter
does not run the normal user-site startup.
"""
from __future__ import annotations

import os
import sys

import pytest

from simsuite.app import deps


def _display_available() -> bool:
    if os.name == "nt" or sys.platform == "darwin":
        return True
    return bool(os.environ.get("DISPLAY"))


def test_add_deps_dir_includes_user_site(monkeypatch, tmp_path):
    """_add_deps_dir_to_path must append the user site-packages dir.

    KiCad's embedded interpreter may not add it at startup, which made
    check_deps() report pip --user installs as missing inside KiCad only.
    """
    import site

    user_site = tmp_path / "user-site"
    user_site.mkdir()
    monkeypatch.setattr(site, "getusersitepackages", lambda: str(user_site))
    monkeypatch.setattr(deps, "deps_dir", lambda: tmp_path / "cache")  # absent
    saved = list(sys.path)
    try:
        deps._add_deps_dir_to_path()
        assert str(user_site) in sys.path
        # A non-existent deps dir must NOT be added.
        assert str(tmp_path / "cache") not in sys.path
        # Appended, never prepended — must not shadow KiCad's modules.
        assert sys.path.index(str(user_site)) > sys.path.index(saved[0])
    finally:
        sys.path[:] = saved


@pytest.mark.skipif(not _display_available(), reason="no DISPLAY for wx dialogs")
def test_worker_dialog_construction_and_completion():
    """Construct + complete a WorkerDialog without the event loop.

    Regression: construction used to raise AttributeError on the
    nonexistent GetAffirmativeButton(); the completion handler used to
    assume the button was always found.
    """
    wx = pytest.importorskip("wx", reason="wxPython not installed for this interpreter")
    from simsuite.ui.worker_dialog import WorkerDialog

    app = wx.GetApp() or wx.App()
    assert app is not None

    def task(progress):
        progress("line one")
        progress("line two")
        return True, "finished ok"

    dlg = WorkerDialog(None, "regression test", task)
    try:
        # Construction: affirmative button found by id, disabled, relabeled.
        assert dlg._ok_btn is not None, "affirmative button must be found by id"
        assert dlg._ok_btn.GetLabel() == "Close"
        assert not dlg._ok_btn.IsEnabled()

        # Let the background task finish, then pump the completion handler
        # the same way the wx timer would.
        import time

        deadline = time.time() + 10
        while time.time() < deadline and not dlg._done:
            time.sleep(0.02)
        assert dlg._done, "task thread did not finish in time"
        dlg._on_timer(None)

        assert dlg._ok_btn.IsEnabled(), "Close button must enable after completion"
        value = dlg._log.GetValue()
        assert "line one" in value and "finished ok" in value
    finally:
        dlg._timer.Stop()
        dlg.Destroy()
