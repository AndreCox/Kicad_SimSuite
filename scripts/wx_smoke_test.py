#!/usr/bin/env python3
"""Headless wx smoke test for the SimSuite panels — no KiCad required.

Constructs every wx panel the plugin ships against a mock plugin object and
asserts the widget APIs they depend on still behave (this is what caught the
``SIM_MODES`` list→tuple ``wx.Choice`` change being unverifiable by pytest).

Requirements:
  - ``wx`` importable (system RPM, venv, or extra sys.path entries)
  - a ``DISPLAY`` (wx.App needs one) — run under the headless-gui-screenshots
    vdisplay helper::

      python3 vdisplay.py exec --delay 2 -- python3 scripts/wx_smoke_test.py --hold 0

Exit codes: 0 = PASS (or SKIP when wx is absent), 1 = FAIL.
"""
from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Headless wx smoke test for the SimSuite panels")
    ap.add_argument("--simsuite-root", type=Path, default=REPO_ROOT,
                    help="directory containing the simsuite package "
                         "(default: repo root next to this script)")
    ap.add_argument("--hold", type=float, default=0.0,
                    help="seconds to keep the frame visible for an external "
                         "screenshot (0 = build, assert, destroy, exit)")
    args = ap.parse_args()

    sys.path.insert(0, str(args.simsuite_root))

    try:
        import wx
    except ImportError:
        print("SKIP: wx not importable in this interpreter "
              f"({sys.executable}) — install wxPython or point sys.path at it")
        return 0

    print(f"wx: {wx.version()}")
    import simsuite
    print(f"simsuite: {simsuite.__version__} from {args.simsuite_root}")

    import matplotlib
    matplotlib.use("WXAgg")

    from simsuite.ui.em_sim_panel import EMSimulationPanel
    from simsuite.ui.pi_panel import PIPanel
    from simsuite.ui.si_panel import SIPanel

    failures: list[str] = []

    # The panel class attribute feeds wx.Choice — a list there is fine, a
    # tuple must also work; assert the type the UI actually ships.
    modes = EMSimulationPanel.SIM_MODES
    print(f"SIM_MODES ({type(modes).__name__}): {modes}")

    app = wx.App(False)
    frame = wx.Frame(None, title="SimSuite wx smoke", size=(1000, 760))
    notebook = wx.Notebook(frame)
    plugin_mock = SimpleNamespace(board=None)

    panels = {}
    for name, cls in (("EMSimulationPanel", EMSimulationPanel),
                      ("PIPanel", PIPanel),
                      ("SIPanel", SIPanel)):
        try:
            panels[name] = cls(notebook, plugin_mock)
            notebook.AddPage(panels[name], name)
            print(f"{name}: constructed OK")
        except Exception:
            failures.append(name)
            print(f"{name}: FAIL")
            traceback.print_exc()

    try:
        choice = panels["EMSimulationPanel"]._mode_choice
        assert choice.GetCount() == len(modes), \
            f"Choice has {choice.GetCount()} items, expected {len(modes)}"
        assert choice.GetStringSelection() == modes[0], \
            f"initial selection {choice.GetStringSelection()!r} != {modes[0]!r}"
        print(f"wx.Choice populated: {choice.GetCount()} items, "
              f"selection={choice.GetStringSelection()!r}")
    except Exception:
        failures.append("wx.Choice-population")
        print("wx.Choice-population: FAIL")
        traceback.print_exc()

    if args.hold > 0:
        notebook.SetSelection(0)
        frame.Show()
        import wx as _wx
        _wx.CallLater(int(args.hold * 1000), app.ExitMainLoop)
        app.MainLoop()
    else:
        frame.Destroy()
        app.Destroy()

    if failures:
        print("SMOKE FAIL: " + ", ".join(failures))
        return 1
    print("SMOKE PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
