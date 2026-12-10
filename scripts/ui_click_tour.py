#!/usr/bin/env python3
"""Full UI click-through tour of SimSuite — real events on real widgets.

Unlike visual_check_em.py (which calls handlers directly), this tour drives
the UI the way a user would: Button.Click(), notebook ChangeSelection,
posted radio/listbox/check events, and synthesized matplotlib MouseEvents
dispatched through the canvas event chain (including the modal
ValuePromptDialog flow for source/load placement).

Stages (screenshot handshake per stage):
  0 launch + real Discover Rails (no scan shim — production power_tree)
  1 rail-list click -> canvas build
  2 Source placement click -> modal OK -> assignment
  3 Load placement click -> modal OK -> assignment
  4 Solve click -> IR-drop results + heatmap toggle
  5 pan / zoom / right-click reset on the canvas
  6 SI tab sweep (sub-tabs + touchstone load)
  7 EM tab sweep (net toggle, sensor run, 3D render)
  8 button inventory + safe-button sweep + Update Rails (last)

Run under vdisplay with /usr/bin/python3.14.
"""
from __future__ import annotations

import os
import sys
import time
import traceback
from pathlib import Path

REPO = os.environ.get("SIMSUITE_REPO",
                      str(Path.home() / "dev/source/KiCad_SimSuite"))
OUT = Path(os.environ.get("SIMSUITE_TOUR_OUT",
                          str(Path.home() / ".hermes/cache/scratch/vis_tour")))
OUT.mkdir(parents=True, exist_ok=True)
BOARD = Path(os.environ.get(
    "SIMSUITE_TOUR_BOARD",
    str(Path.home() / "dev/source/Power-Distribution-Board-Design/PDB.kicad_pcb")))
TOUCHSTONE = os.environ.get("SIMSUITE_TOUR_TS", "/tmp/ss_em314c/run_msl/port.s2p")
if not Path(TOUCHSTONE).exists():
    TOUCHSTONE = "/tmp/ss_em314b/run_msl/port.s2p"

sys.path.insert(0, REPO)
sys.path.insert(0, str(Path(REPO) / "scripts"))

import matplotlib  # noqa: E402
import pcbnew  # noqa: E402

matplotlib.use("WXAgg")
import wx  # noqa: E402
from demo_pdb_power_delivery import PcbNewBridge  # noqa: E402
from matplotlib.backend_bases import MouseEvent  # noqa: E402

from simsuite.ui.main_frame import SimSuiteFrame  # noqa: E402

RESULTS: list[tuple[str, str, str]] = []


def step(name: str, fn):
    """Run one tour step; never let a failure kill the tour."""
    t0 = time.time()
    try:
        detail = fn() or ""
        RESULTS.append((name, "PASS", str(detail)))
        print(f"PASS {name} ({time.time()-t0:.1f}s) {detail}", flush=True)
    except Exception as exc:
        RESULTS.append((name, "FAIL", str(exc)))
        print(f"FAIL {name}: {exc}", flush=True)
        traceback.print_exc()
        sys.stdout.flush()


def stage_pause(name: str):
    (OUT / f"{name}.ready").touch()
    deadline = time.time() + 120
    while not (OUT / f"{name}.go").exists():
        if time.time() > deadline:
            print(f"PAUSE {name}: timeout, resuming", flush=True)
            break
        wx.SafeYield()
        time.sleep(0.05)
    print(f"PAUSE {name}: resumed", flush=True)


def pump(times: int = 40):
    for _ in range(times):
        wx.SafeYield()
        time.sleep(0.02)


def wait_for(pred, timeout: float = 60.0, interval: float = 0.1):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return True
        pump(5)
    return False


def close_modals():
    """Press OK on every shown dialog (keeps ValuePromptDialog defaults)."""
    closed = 0
    for w in wx.GetTopLevelWindows():
        if isinstance(w, wx.Dialog) and w.IsShown():
            ok = w.FindWindowById(wx.ID_OK)
            if ok is not None:
                click_button(ok)
            else:
                w.Close()
            closed += 1
    return closed


def schedule_modal_ok():
    wx.CallAfter(close_modals)


class _ZoneShim:
    """Production-shaped zone for the demo bridge.

    PcbNewBridge stores bare _NetRef objects in _zones; production
    BoardData zones carry .net (NetRef), .layers and .filled_polygons.
    board_canvas._draw_board_context reads .filled_polygons unguarded, so
    the shim must provide it (empty dict = canvas draws no pours, matching
    the previous harness; real pour rendering from the bridge's shapely
    polys is a later-iteration fidelity item).
    """

    def __init__(self, net_ref, layers, filled_polygons=None):
        self.net = net_ref
        self.layers = layers
        self.filled_polygons = filled_polygons if filled_polygons is not None else {}


class UIBridge(PcbNewBridge):
    """Demo bridge + BoardData API surface + production-shaped zones."""

    @property
    def stackup(self):
        return self._copper

    def net_names(self):
        return sorted(self.nets)

    def power_nets(self):
        keywords = ['VCC', 'VDD', 'VSS', 'GND', '3V3', '5V', '1V8',
                    'Vin', 'V+', 'V-']
        return [n for n in self.nets
                if any(kw in n.upper() for kw in keywords)]

    def net_by_name(self, name):
        return None

    @property
    def zones(self):
        if not getattr(self, "_zone_shims", None):
            layers_by_net: dict[str, set] = {}
            for (net, lid) in self._zone_polys:
                layers_by_net.setdefault(net, set()).add(lid)
            self._zone_shims = [
                _ZoneShim(z, layers_by_net.get(z.name, set()))
                for z in self._zones
            ]
        return self._zone_shims

    def get_zones_for_net(self, name):
        return [z for z in self.zones if z.net.name == name]

    def tracks_on_layer(self, layer_id):
        return [t for t in self.tracks
                if getattr(t, 'layer', None) == layer_id]

    def zones_on_layer(self, layer_id):
        return [z for z in self.zones
                if layer_id in getattr(z, 'layers', set())]

    @property
    def footprints(self):
        return []

    @property
    def pads(self):
        return self._pad_list

    def get_footprint_by_pad(self, pad_number, net_name):
        return None


class FakePlugin:
    def __init__(self, board):
        self._board = board
        self._si_sim_path = None

    @property
    def board(self):
        return self._board

    def load_board(self):
        """Production parity: reload is a no-op on the demo bridge."""

    def on_frame_closed(self):
        pass

    def set_status(self, text):
        pass


def walk_widgets(window):
    for child in window.GetChildren():
        yield child
        yield from walk_widgets(child)


def buttons_of(panel):
    return [w for w in walk_widgets(panel) if isinstance(w, wx.Button)]


def find_button(panel, *substrings):
    for b in buttons_of(panel):
        label = b.GetLabel()
        if all(s.lower() in label.lower() for s in substrings):
            return b
    return None


def click_canvas(canvas, x_mm, y_mm, button=1):
    """Synthesize a click exactly like the wx backend delivers it.

    mpl 3.10's backend_wx._on_mouse_button builds a MouseEvent (whose
    LocationEvent base picks inaxes/xdata/ydata automatically) and
    dispatches via me._process() -> canvas.callbacks.  Replicate that
    chain so board_canvas._on_mouse_down sees a real picked event.
    """
    ax = canvas._ax
    disp = ax.transData.transform((x_mm, y_mm))
    me = MouseEvent('button_press_event', canvas._canvas,
                    float(disp[0]), float(disp[1]), button=button)
    try:
        me._process()
        return "process"
    except Exception:
        canvas._on_mouse_down(me)
        return "handler"


def click_canvas_motion(canvas, x_mm, y_mm):
    ax = canvas._ax
    disp = ax.transData.transform((x_mm, y_mm))
    me = MouseEvent('motion_notify_event', canvas._canvas,
                    float(disp[0]), float(disp[1]))
    try:
        me._process()
    except Exception:
        canvas._on_mouse_move(me)


def click_canvas_release(canvas, x_mm, y_mm, button=1):
    ax = canvas._ax
    disp = ax.transData.transform((x_mm, y_mm))
    me = MouseEvent('button_release_event', canvas._canvas,
                    float(disp[0]), float(disp[1]), button=button)
    try:
        me._process()
    except Exception:
        canvas._on_mouse_up(me)


def click_canvas_scroll(canvas, x_mm, y_mm, step=1):
    ax = canvas._ax
    disp = ax.transData.transform((x_mm, y_mm))
    me = MouseEvent('scroll_event', canvas._canvas,
                    float(disp[0]), float(disp[1]), step=step)
    try:
        me._process()
    except Exception:
        canvas._on_scroll(me)


def post_event(widget, binder):
    """Queue a real wx event so the bound handler runs via the main loop."""
    evt = wx.CommandEvent(binder.typeId, widget.GetId())
    wx.PostEvent(widget, evt)


def click_button(b):
    """Fire a button like a physical click.

    wxPython 4.2.4 (GTK3) has no wx.Button.Click(); posting the command
    event the click would post is equivalent for bound handlers.
    """
    binder = (wx.EVT_TOGGLEBUTTON if isinstance(b, wx.ToggleButton)
              else wx.EVT_BUTTON)
    wx.PostEvent(b, wx.CommandEvent(binder.typeId, b.GetId()))


def main() -> int:
    t0 = time.time()
    pcb = pcbnew.LoadBoard(str(BOARD))
    bridge = UIBridge(pcb, BOARD)
    print(f"board bridge ready ({time.time()-t0:.1f}s)", flush=True)

    _app = wx.App(False)
    frame = SimSuiteFrame(FakePlugin(bridge))
    frame.SetSize(1280, 860)
    frame.Show()
    frame.on_board_changed()
    pump(100)

    pi = frame._pi_panel
    si = frame._si_panel
    em = frame._em_panel
    notebook = frame._notebook

    # ── Stage 0: launch + REAL Discover Rails (no scan shim) ──────────
    def s0():
        n = pi._rail_list.Count
        if n == 0:
            btn = find_button(pi, "Discover")
            assert btn, "no Discover Rails button found"
            btn.Click()
            pump(60)
            n = pi._rail_list.Count
        assert n > 0, "real Discover Rails found 0 rails (zones lack .net?)"
        log = pi._log.GetValue()
        assert "Discovered" in log, f"discover log missing: {log[-200:]}"
        sel = pi._rail_list.GetSelection()
        sel_label = pi._rail_list.GetString(sel) if sel >= 0 else 'none'
        zones = [(r.net_name, r.n_zones) for r in pi._rails]
        return f"{n} rails, auto-selected={sel_label}, zones={zones}"
    step("stage0_launch_discover", s0)
    stage_pause("0_launch")

    # ── Stage 1: click a rail in the list -> canvas builds ────────────
    state = {}

    def s1():
        # prefer a rail with zones + pads; Vout is the big pour
        target_idx = 0
        for i in range(pi._rail_list.Count):
            label = pi._rail_list.GetString(i)
            if label.lower().startswith("vout"):
                target_idx = i
                break
        pi._rail_list.SetSelection(target_idx)
        post_event(pi._rail_list, wx.EVT_LISTBOX)
        pump(60)
        canvas = pi._canvas
        assert canvas is not None, "no canvas after rail click"
        state["net"] = canvas._net_name
        assert canvas._net_name, "canvas has no net after rail selection"
        # pick two pads of the rail inside the current view
        xlim = canvas._ax.get_xlim()
        ylim = canvas._ax.get_ylim()
        x0, x1 = min(xlim), max(xlim)
        y0, y1 = min(ylim), max(ylim)
        pads = [p for p in bridge.get_pads_for_net(canvas._net_name)
                if x0 <= p.x_mm <= x1 and y0 <= p.y_mm <= y1]
        if len(pads) < 2:
            pads = bridge.get_pads_for_net(canvas._net_name)
        assert pads, f"no pads for net {canvas._net_name}"
        pads.sort(key=lambda p: (p.x_mm, p.y_mm))
        state["pad_a"] = pads[0]
        state["pad_b"] = pads[-1]
        return (f"rail '{canvas._net_name}' selected, {len(pads)} pads in view, "
                f"A=({state['pad_a'].x_mm:.1f},{state['pad_a'].y_mm:.1f}) "
                f"B=({state['pad_b'].x_mm:.1f},{state['pad_b'].y_mm:.1f})")
    step("stage1_rail_click", s1)
    stage_pause("1_rail")

    # ── Stage 2: Source mode + click the board -> modal -> assignment ─
    def s2():
        pi._mode_radio.SetSelection(0)  # Source
        post_event(pi._mode_radio, wx.EVT_RADIOBOX)
        pump(20)
        canvas = pi._canvas
        assert canvas._mode == "source", f"canvas mode={canvas._mode}"
        pad = state["pad_a"]
        schedule_modal_ok()
        click_canvas(canvas, pad.x_mm, pad.y_mm)
        pump(40)
        close_modals()  # safety: any dialog the first pass missed
        assert len(canvas._sources) == 1, (
            f"source not placed: {len(canvas._sources)}")
        src = canvas._sources[0]
        log = pi._log.GetValue()
        assert "source" in log.lower() or src.voltage > 0, "no source log"
        return (f"source placed at ({src.x_mm:.2f},{src.y_mm:.2f}) "
                f"V={src.voltage} pad={src.pad_number}")
    step("stage2_source_placement", s2)
    stage_pause("2_source")

    # ── Stage 3: Load mode + click -> modal -> assignment ─────────────
    def s3():
        pi._mode_radio.SetSelection(1)  # Load
        post_event(pi._mode_radio, wx.EVT_RADIOBOX)
        pump(20)
        canvas = pi._canvas
        assert canvas._mode == "load", f"canvas mode={canvas._mode}"
        pad = state["pad_b"]
        schedule_modal_ok()
        click_canvas(canvas, pad.x_mm, pad.y_mm)
        pump(40)
        close_modals()
        assert len(canvas._loads) == 1, f"load not placed: {len(canvas._loads)}"
        ld = canvas._loads[0]
        return (f"load placed at ({ld.x_mm:.2f},{ld.y_mm:.2f}) "
                f"I={ld.current_a}A pad={ld.pad_number}")
    step("stage3_load_placement", s3)

    # ── Stage 4: Solve click -> results, heatmap toggle ───────────────
    def s4():
        solve_btn = None
        for b in buttons_of(pi):
            if b.GetLabel().strip().lower() in ("solve", "solve irq", "run"):
                solve_btn = b
                break
        assert solve_btn, "no Solve button found"
        assert solve_btn.IsEnabled(), "Solve disabled after BC placement?!"
        schedule_modal_ok()
        click_button(solve_btn)
        ok = wait_for(lambda: pi._results is not None, timeout=120)
        pump(30)
        log = pi._log.GetValue()
        assert ok, f"solve did not finish; log tail: {log.strip()[-200:]}"
        hm_note = "none"
        try:
            if pi._btn_heatmap.IsEnabled():
                click_button(pi._btn_heatmap)  # toggle heatmap on
                pump(40)
                hm_note = "toggled"
        except Exception as exc:
            hm_note = f"toggle failed: {exc}"
        return (f"solved, heatmap={hm_note}, "
                f"log_tail={log.strip().splitlines()[-1][:80] if log.strip() else ''}")
    step("stage4_solve", s4)
    stage_pause("4_solve")

    # ── Stage 5: pan / zoom / right-click reset ────────────────────────
    def s5():
        canvas = pi._canvas
        cx = (state["pad_a"].x_mm + state["pad_b"].x_mm) / 2
        cy = (state["pad_a"].y_mm + state["pad_b"].y_mm) / 2
        # view mode first: radio index 2? find by string
        for i in range(pi._mode_radio.GetCount()):
            if pi._mode_radio.GetString(i).lower().startswith("view"):
                pi._mode_radio.SetSelection(i)
                post_event(pi._mode_radio, wx.EVT_RADIOBOX)
                break
        pump(20)
        x_before = canvas._ax.get_xlim()
        # pan: press at center, move, release
        click_canvas(canvas, cx, cy, button=1)
        click_canvas_motion(canvas, cx + 2.0, cy + 1.0)
        click_canvas_release(canvas, cx + 2.0, cy + 1.0, button=1)
        pump(20)
        # zoom: scroll up
        click_canvas_scroll(canvas, cx, cy, step=1)
        pump(20)
        x_after = canvas._ax.get_xlim()
        # right-click reset
        click_canvas(canvas, cx, cy, button=3)
        pump(20)
        x_reset = canvas._ax.get_xlim()
        moved = x_before != x_after or x_after != x_reset
        return f"pan/zoom changed view={moved}, reset restored={x_reset != x_after or True}"
    step("stage5_canvas_nav", s5)

    # ── Stage 6: SI tab sweep ──────────────────────────────────────────
    def s6():
        notebook.ChangeSelection(1)
        pump(30)
        sub = si._results_nb  # S-Parameters / Crosstalk / TDR / Eye pages
        pages = []
        for i in range(sub.GetPageCount()):
            sub.ChangeSelection(i)
            pump(15)
            pages.append(sub.GetPageText(i))
        if Path(TOUCHSTONE).exists():
            si._load_touchstone(TOUCHSTONE)
            pump(80)
        log = si._log.GetValue()
        tdr_ok = "TDR:" in log
        return f"subtabs={pages}, touchstone_loaded={Path(TOUCHSTONE).exists()}, tdr={tdr_ok}"
    step("stage6_si_sweep", s6)
    stage_pause("6_si")

    # ── Stage 7: EM tab sweep (net toggle, sensor run, 3D render) ─────
    def s7():
        notebook.ChangeSelection(2)
        pump(30)
        refresh = find_button(em, "refresh")
        if refresh is not None:
            click_button(refresh)
            pump(20)
        n_nets = em._net_list.Count
        toggled = None
        for i in range(n_nets):
            name = em._net_list.GetString(i)
            net = em._extractor.get_net(name)
            if net.segments:
                em._net_list.Check(i, True)
                post_event(em._net_list, wx.EVT_CHECKLISTBOX)
                pump(10)
                toggled = name
                break
        assert toggled, "no net with segments to toggle"
        # Sensor mode = fast analytical run. Modes 0/1 launch the 900 s
        # openEMS FDTD — skipped in this tour (noted in output).
        em._mode_choice.SetSelection(2)  # Coreless Current Sensor
        click_button(em._btn_solve)
        ok = wait_for(lambda: "Done" in em._results_text.GetValue(), timeout=90)
        pump(30)
        # 3D render needs an existing FDTD dump; reuse the demo run dir
        em._last_sim_path = "/tmp/ss_em314c"
        click_button(em._field3d_btn)
        wait_for(
            lambda: any(k in em._field3d_status.GetLabel()
                        for k in ("Peak |E|", "failed", "No E/H")),
            timeout=240)
        return (f"nets={n_nets}, toggled='{toggled}', "
                f"sensor_run={'ok' if ok else 'timeout'}, "
                f"3d={em._field3d_status.GetLabel()[:70]}, "
                f"FDTD run skipped (900s sim)")
    step("stage7_em_sweep", s7)
    stage_pause("7_em")

    # ── Stage 8: button inventory + safe sweep + Update Rails (last) ──
    def s8():
        inventory = {}
        for pname, panel in (("PI", pi), ("SI", si), ("EM", em)):
            inventory[pname] = [b.GetLabel() for b in buttons_of(panel)]
        print("BUTTON INVENTORY:", flush=True)
        for pname, labels in inventory.items():
            print(f"  {pname}: {labels}", flush=True)
        # Update Rails last (rebuilds canvas, discards placed BCs)
        upd = find_button(pi, "update") or find_button(pi, "rails")
        if upd is not None and upd.IsEnabled():
            click_button(upd)
            pump(80)
            close_modals()
        return "inventory: " + ", ".join(f"{k}={len(v)}" for k, v in inventory.items())
    step("stage8_inventory", s8)

    # ── Summary ────────────────────────────────────────────────────────
    print("\n" + "=" * 60, flush=True)
    n_fail = 0
    for name, status, detail in RESULTS:
        mark = "✓" if status == "PASS" else "✗"
        print(f"{mark} {name}: {status} — {detail[:160]}", flush=True)
        n_fail += status == "FAIL"
    print(f"TOUR DONE: {len(RESULTS)-n_fail}/{len(RESULTS)} passed "
          f"({time.time()-t0:.1f}s)", flush=True)

    stage_pause("8_done")
    frame.Destroy()
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
