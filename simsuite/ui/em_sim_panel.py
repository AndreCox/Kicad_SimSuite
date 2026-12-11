"""Unified electromagnetic simulation panel.

Provides a streamlined workflow for:
  1. Selecting traces / nets on the current board
  2. Choosing simulation type (S-parameters, 3D fields, current sensor)
  3. Running the solver (openEMS FDTD or analytical fallback)
  4. Visualising results (field slices, S-parameters, sensor outputs)
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path

import numpy as np
import wx

from simsuite.app.config import config as app_config
from simsuite.app.field_calculator import (
    HALL_CARRIER_DENSITY_M3,
    HALL_PLATE_BIAS_A,
    HALL_PLATE_THICKNESS_M,
    SensorRegion,
    b_field_grid_mt,
    compute_b_field_from_current,
    hall_output_v,
)
from simsuite.core.board import BoardData
from simsuite.em.field_visualizer_3d import find_field_dump
from simsuite.si.openems_bridge import OpenEMSConfig, OpenEMSProject, build_layer_z_map
from simsuite.si.stackup import build_stackup
from simsuite.si.touchstone import parse_touchstone
from simsuite.si.trace_extractor import TraceExtractor

logger = logging.getLogger(__name__)


def _seg_bbox_center(segments: list) -> tuple[float, float]:
    """Centre of a segment list's XY bounding box (absolute board mm).

    Trace coordinates are ABSOLUTE board coordinates, so any sensor or
    mesh pinned to the board origin measures empty space for nets that do
    not cross (0, 0).  Centre evaluation geometry on the copper instead.
    """
    xs = [c for s in segments for c in (s[0][0], s[1][0])]
    ys = [c for s in segments for c in (s[0][1], s[1][1])]
    return (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2


class EMSimulationPanel(wx.Panel):
    """Unified EM simulation setup + results panel."""

    SIM_MODES = (
        "Trace Impedance / S-Parameters",
        "3D Field Solver (FDTD)",
        "Coreless Current Sensor",
    )

    def __init__(self, parent, plugin):
        super().__init__(parent)
        self._plugin = plugin
        self._board: BoardData | None = None
        self._extractor: TraceExtractor | None = None
        self._selected_nets: list[str] = []

        vbox = wx.BoxSizer(wx.VERTICAL)

        # ── Toolbar ──
        tb = wx.BoxSizer(wx.HORIZONTAL)

        tb.Add(wx.StaticText(self, label="Simulation:"), 0,
               wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 4)
        self._mode_choice = wx.Choice(self, choices=self.SIM_MODES)
        self._mode_choice.SetSelection(0)
        tb.Add(self._mode_choice, 0, wx.RIGHT, 12)

        btn_refresh = wx.Button(self, label="Refresh Nets")
        btn_refresh.Bind(wx.EVT_BUTTON, self._on_refresh_nets)
        tb.Add(btn_refresh, 0, wx.RIGHT, 4)

        self._btn_solve = wx.Button(self, label="Run Simulation")
        self._btn_solve.Bind(wx.EVT_BUTTON, self._on_run)
        self._btn_solve.Disable()
        tb.Add(self._btn_solve, 0, wx.RIGHT, 4)

        self._openems_indicator = wx.StaticText(self, label="")
        self._update_openems_indicator()
        tb.Add(self._openems_indicator, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 8)

        vbox.Add(tb, 0, wx.ALL | wx.EXPAND, 6)

        # ── Splitter: left = setup, right = results ──
        splitter = wx.SplitterWindow(self, style=wx.SP_LIVE_UPDATE)
        splitter.SetMinimumPaneSize(250)

        # Left side: net selection + parameters
        left = wx.Panel(splitter)
        left_sizer = wx.BoxSizer(wx.VERTICAL)

        left_sizer.Add(wx.StaticText(left, label="Traces / Nets"), 0, wx.ALL, 4)
        self._net_list = wx.CheckListBox(left)
        self._net_list.Bind(wx.EVT_CHECKLISTBOX, self._on_net_toggled)
        left_sizer.Add(self._net_list, 1, wx.ALL | wx.EXPAND, 4)

        # Simulation parameters
        params_box = wx.StaticBox(left, label="Parameters")
        params_sizer = wx.StaticBoxSizer(params_box, wx.VERTICAL)

        ps = wx.FlexGridSizer(3, 2, 4, 8)
        ps.Add(wx.StaticText(left, label="Max Freq (GHz):"))
        self._freq_ctrl = wx.SpinCtrlDouble(left, min=0.1, max=100, initial=10, inc=0.5)
        ps.Add(self._freq_ctrl)
        ps.Add(wx.StaticText(left, label="Resolution (mm):"))
        self._res_ctrl = wx.SpinCtrlDouble(left, min=0.1, max=5, initial=0.5, inc=0.1)
        ps.Add(self._res_ctrl)

        # Current sensor specific
        ps.Add(wx.StaticText(left, label="Sensor Offset (mm):"))
        self._sensor_offset_ctrl = wx.SpinCtrlDouble(left, min=0.1, max=50, initial=2.0, inc=0.5)
        ps.Add(self._sensor_offset_ctrl)

        params_sizer.Add(ps, 0, wx.ALL | wx.EXPAND, 4)
        left_sizer.Add(params_sizer, 0, wx.ALL | wx.EXPAND, 4)

        # Info
        self._info_text = wx.TextCtrl(
            left, style=wx.TE_MULTILINE | wx.TE_READONLY, size=(-1, 100),
        )
        left_sizer.Add(wx.StaticText(left, label="Status"), 0, wx.LEFT | wx.TOP, 4)
        left_sizer.Add(self._info_text, 0, wx.ALL | wx.EXPAND, 4)

        left.SetSizer(left_sizer)

        # Right side: results notebook
        right = wx.Panel(splitter)
        right_sizer = wx.BoxSizer(wx.VERTICAL)

        self._results_nb = wx.Notebook(right)

        # Results text panel
        self._results_text = wx.TextCtrl(
            self._results_nb,
            style=wx.TE_MULTILINE | wx.TE_READONLY | wx.TE_BESTWRAP,
        )
        self._results_nb.AddPage(self._results_text, "Results")

        # Sensor results panel
        self._sensor_text = wx.TextCtrl(
            self._results_nb,
            style=wx.TE_MULTILINE | wx.TE_READONLY | wx.TE_BESTWRAP,
        )
        self._results_nb.AddPage(self._sensor_text, "Sensor Data")

        # Viewer pages — lazy: MplCanvas pulls the wx matplotlib backend,
        # which board_canvas guards against; degrade to text-only if the
        # backend is unavailable instead of failing the whole panel.
        self._sparam_canvas = None
        self._field_canvas = None
        self._field_cbar = None
        self._sparam_page_idx = -1
        self._field_page_idx = -1
        try:
            from simsuite.ui.widgets.plot_canvas import MplCanvas
            self._sparam_canvas = MplCanvas(self._results_nb, figsize=(6, 4))
            self._sparam_page_idx = self._results_nb.GetPageCount()
            self._results_nb.AddPage(self._sparam_canvas, "S-Parameters")
            self._field_canvas = MplCanvas(self._results_nb, figsize=(6, 4))
            self._field_page_idx = self._results_nb.GetPageCount()
            self._results_nb.AddPage(self._field_canvas, "Field Map")
        except ImportError:
            logger.warning(
                "plot canvas unavailable — S-Parameter/Field viewers disabled")

        # 3D Fields page — VTK isosurfaces + cut-plane heatmaps rendered
        # offscreen from the FDTD E/H dumps (Efield.h5 / Hfield.h5).
        self._last_sim_path: str | None = None
        self._field3d_page_idx = self._results_nb.GetPageCount()
        p3d = wx.Panel(self._results_nb)
        self._field3d_page = p3d
        self._field3d_iso_path: str | None = None
        self._field3d_cut_path: str | None = None
        s3 = wx.BoxSizer(wx.VERTICAL)
        row = wx.BoxSizer(wx.HORIZONTAL)
        self._field3d_btn = wx.Button(p3d, label="Render 3D Fields")
        row.Add(self._field3d_btn, 0, wx.ALL, 4)
        self._field3d_status = wx.StaticText(
            p3d, label="Run an FDTD simulation first (needs Efield.h5)")
        row.Add(self._field3d_status, 0, wx.ALIGN_CENTER_VERTICAL | wx.LEFT, 8)
        s3.Add(row, 0, wx.EXPAND)
        self._field3d_iso = wx.StaticBitmap(p3d)
        self._field3d_cut = wx.StaticBitmap(p3d)
        s3.Add(self._field3d_iso, 1, wx.ALL | wx.EXPAND, 4)
        s3.Add(self._field3d_cut, 1, wx.ALL | wx.EXPAND, 4)
        p3d.SetSizer(s3)
        self._results_nb.AddPage(p3d, "3D Fields")
        self._field3d_btn.Bind(wx.EVT_BUTTON, self._on_render_3d_fields)
        p3d.Bind(wx.EVT_SIZE, self._on_field3d_resize)

        right_sizer.Add(self._results_nb, 1, wx.ALL | wx.EXPAND, 4)
        right.SetSizer(right_sizer)

        splitter.SplitVertically(left, right, 300)
        vbox.Add(splitter, 1, wx.ALL | wx.EXPAND, 4)

        self.SetSizer(vbox)
        self._log("EM Simulation Panel — ready.\n")
        self._h5py_auto_tried = False
        if not app_config.openems_available:
            self._log("openEMS not detected. Analytical models available.\n")
            reason = app_config.openems_unavailable_reason() or ""
            if "h5py" in reason:
                # The bundled openEMS ships without h5py (bindings import
                # it at module init).  Install it automatically instead of
                # waiting for a Run click — the user asked for self-install.
                self._auto_install_h5py()
            else:
                self._log("  Diagnostics:\n"
                          + app_config.openems_diagnostics() + "\n")
                self._log("  Plugins load at KiCad startup — if this "
                          "panel was opened before a SimSuite update,\n"
                          "  restart KiCad and reopen the panel.\n")

    def _update_openems_indicator(self):
        if app_config.openems_available:
            if app_config.openems_is_vendor:
                self._openems_indicator.SetLabel("openEMS ✓ (bundled)")
            else:
                self._openems_indicator.SetLabel("openEMS ✓")
            self._openems_indicator.SetForegroundColour(wx.Colour(0, 128, 0))
        else:
            self._openems_indicator.SetLabel(
                f"openEMS ✗ ({app_config.openems_unavailable_reason()})")
            self._openems_indicator.SetForegroundColour(wx.Colour(200, 0, 0))

    def _log(self, msg: str):
        self._results_text.AppendText(msg)
        self._results_text.ShowPosition(self._results_text.GetLastPosition())

    def on_board_changed(self):
        self._board = self._plugin.board if self._plugin else None
        self._extractor = None
        self._selected_nets = []
        self._net_list.Clear()
        if self._board:
            self._on_refresh_nets(None)

    def _on_refresh_nets(self, event):
        if not self._board:
            return
        self._extractor = TraceExtractor(self._board)
        # The EM panel simulates any trace — field maps, the coreless current
        # sensor and S-parameters are all valid on power rails such as +12V —
        # so list every net that has copper, not just signal nets.
        sim_nets = self._extractor.nets_with_copper()
        self._net_list.Clear()
        for net in sim_nets:
            self._net_list.Append(net)
        self._log(f"Found {len(sim_nets)} nets with copper traces.\n")

    def _on_net_toggled(self, event):
        self._selected_nets = [
            self._net_list.GetString(i)
            for i in range(self._net_list.Count)
            if self._net_list.IsChecked(i)
        ]
        self._btn_solve.Enable(len(self._selected_nets) > 0)

    def _on_run(self, event):
        if not self._selected_nets:
            return

        mode_idx = self._mode_choice.GetSelection()
        # h5py is imported by the openEMS bindings at module init — a hard
        # prerequisite for the FDTD modes (S-Params, Current Sensor).  Offer
        # a point-of-use install instead of failing mid-solve.  Mode 1 (3D
        # fields) has an analytical fallback and is not gated.
        reason = app_config.openems_unavailable_reason() or ""
        if mode_idx != 1 and "h5py" in reason:
            self._offer_h5py_install()
            return
        self._btn_solve.Disable()
        self._btn_solve.SetLabel("Running...")

        def _worker():
            try:
                if mode_idx == 0:
                    self._run_s_params()
                elif mode_idx == 1:
                    self._run_3d_field()
                elif mode_idx == 2:
                    self._run_current_sensor()
            except Exception as e:
                logger.exception("Simulation failed")
                wx.CallAfter(self._log, f"ERROR: {e}\n")
            finally:
                wx.CallAfter(self._btn_solve.Enable)
                wx.CallAfter(self._btn_solve.SetLabel, "Run Simulation")

        t = threading.Thread(target=_worker, daemon=True)
        t.start()

    def _offer_h5py_install(self) -> None:
        """Point-of-use install of the FDTD hard dependency (h5py).

        h5py stays out of OPTIONAL_DEPS auto-install (the package header
        says 'never auto-installed'), so instead of a silent mid-solve
        failure the EM panel offers it here — one pip call on a worker
        thread, mirroring the first-run install pattern in plugin.py.
        """
        ans = wx.MessageBox(
            "openEMS FDTD needs the h5py package (HDF5 reader used by the\n"
            "bindings at import time). Install it now into the user\n"
            "dependency cache?\n\n"
            "Takes ~30 s; KiCad stays responsive.",
            "KiCad SimSuite — h5py required",
            wx.YES_NO | wx.ICON_QUESTION,
        )
        if ans != wx.YES:
            self._log("h5py not installed — FDTD modes unavailable.\n")
            return

        self._btn_solve.Disable()
        self._btn_solve.SetLabel("Installing h5py...")

        def _worker():
            try:
                from simsuite.app import deps
                ok, msg = deps.install_missing(["h5py"])
            except Exception as e:  # surface any pip failure to the user
                ok, msg = False, str(e)

            def _after():
                self._btn_solve.Enable()
                self._btn_solve.SetLabel("Run Simulation")
                if ok:
                    app_config.refresh_openems()  # flip availability, no restart
                    self._update_openems_indicator()
                    self._log("h5py installed — press Run again.\n")
                else:
                    self._log(f"h5py install failed: {msg}\n")
            wx.CallAfter(_after)

        threading.Thread(target=_worker, daemon=True).start()

    def _auto_install_h5py(self) -> None:
        """Install h5py into the deps cache without waiting for a Run click.

        The vendor bundle ships openEMS but not h5py (~17 MB extracted —
        too heavy to bundle); the bindings import it at module init, so
        the FDTD modes stay dark until it exists.  Kick the install off
        here, once per panel, with progress in the status log.
        """
        if self._h5py_auto_tried:
            return
        self._h5py_auto_tried = True
        self._openems_indicator.SetLabel("openEMS … installing h5py (auto)…")
        self._openems_indicator.SetForegroundColour(wx.Colour(160, 100, 0))
        self._log(
            "Bundled openEMS needs h5py — installing it into the user "
            "dependency cache automatically (~30 s, once).\n")

        def _worker():
            try:
                from simsuite.app import deps
                ok, msg = deps.install_missing(["h5py"])
            except Exception as e:  # pip itself failed — surface it
                ok, msg = False, str(e)

            def _after():
                if ok:
                    app_config.refresh_openems()  # flip availability, no restart
                self._update_openems_indicator()
                if ok:
                    self._log("h5py installed — bundled openEMS FDTD is "
                              "now available.\n")
                else:
                    self._log(f"h5py auto-install failed: {msg}\n"
                              "  Run an FDTD mode to retry with a prompt.\n")
            wx.CallAfter(_after)

        threading.Thread(target=_worker, daemon=True).start()

    # ── Result viewers ──

    def _plot_sparams(self, path: str) -> None:
        """Plot |S_ij| (dB) from a Touchstone file onto the S-Parameters page."""
        if self._sparam_canvas is None:
            self._log("  (viewer unavailable — text results only)\n")
            return
        try:
            ts = parse_touchstone(path)
        except (OSError, ValueError) as e:
            self._log(f"  Touchstone plot failed: {e}\n")
            return
        ax = self._sparam_canvas._axes
        ax.clear()
        ghz = ts.freq_hz / 1e9
        for i, j in ts.pair_labels():
            ax.plot(ghz, ts.db(i, j), label=f"S{i + 1}{j + 1}")
        ax.set_xlabel("Frequency (GHz)")
        ax.set_ylabel("|S| (dB)")
        ax.set_title(f"S-parameters — {Path(path).name}")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8)
        self._sparam_canvas.draw()
        self._results_nb.SetSelection(self._sparam_page_idx)
        self._log(
            f"  Plotted {len(ts.pair_labels())} S-params "
            f"({ts.n_ports}-port, {len(ts.freq_hz)} points).\n")

    def _plot_field_map(
        self, net_name: str, trace_segments: list, current_a: float,
        z_eval_mm: float,
    ) -> None:
        """Heatmap of |B| (mT) on the XY plane at the sensor height.

        ``trace_segments`` is the net's copper geometry as a list of
        ``((x1,y1),(x2,y2))`` segments.  The overlay draws every real segment
        on its own (a ``LineCollection``) — never a single polyline through the
        segment *start*-points, which for a branched or multi-layer net
        stitches unrelated tracks together with artificial straight jumps (the
        "red scribbles" bug) and hands the field solver a fictitious current
        path instead of the real copper.
        """
        if self._field_canvas is None or not trace_segments:
            return
        # Grid extent from every segment endpoint (all real copper coords).
        xs = [c for seg in trace_segments for c in (seg[0][0], seg[1][0])]
        ys = [c for seg in trace_segments for c in (seg[0][1], seg[1][1])]
        margin = 8.0
        xg = np.linspace(min(xs) - margin, max(xs) + margin, 160)
        yg = np.linspace(min(ys) - margin, max(ys) + margin, 160)
        B = b_field_grid_mt(trace_segments, 0.0, current_a, xg, yg, z_eval_mm)

        ax = self._field_canvas._axes
        ax.clear()

        from matplotlib.colors import LogNorm
        vmax = float(np.percentile(B, 99.5))
        if not np.isfinite(vmax) or vmax <= 0:
            vmax = 1.0
        im = ax.imshow(
            B, origin="lower", aspect="equal",
            extent=[xg[0], xg[-1], yg[0], yg[-1]],
            norm=LogNorm(vmin=vmax * 1e-4, vmax=vmax), cmap="viridis",
        )
        # Real-copper overlay: one line per segment, no connecting jumps.
        from matplotlib.collections import LineCollection
        ax.add_collection(LineCollection(
            [[p1, p2] for p1, p2 in trace_segments],
            colors="red", linewidths=1.2,
            label=f"{net_name} ({current_a:.2f} A)"))
        # Create the colorbar ONCE and re-bind the mappable afterwards:
        # fig.colorbar(im, ax=ax) steals space from ax (make_axes) and
        # cbar.remove() never restores it, so recreating per run shrank
        # the plot on every click.  Orientation is HORIZONTAL (strip below
        # the map): a vertical colour bar glued to the right biases the
        # aspect='equal' axes right (tight_layout leaves a huge dead left
        # margin), while a horizontal bar lets tight_layout centre the map
        # with balanced margins — and it never distorts the field shape.
        fig = self._field_canvas._fig
        if self._field_cbar is None or self._field_cbar.ax not in fig.axes:
            self._field_cbar = fig.colorbar(
                im, ax=ax, orientation="horizontal",
                fraction=0.046, pad=0.06, label="|B| (mT)")
        else:
            self._field_cbar.update_normal(im)
            self._field_cbar.set_label("|B| (mT)")
        ax.set_title(f"B-field @ z = {z_eval_mm:.1f} mm — {net_name}")
        ax.legend(loc="best", fontsize=8)
        self._field_canvas.draw()
        self._results_nb.SetSelection(self._field_page_idx)
        self._log(
            f"  Field map: |B| max ≈ {float(np.max(B)):.3f} mT "
            f"at z = {z_eval_mm:.1f} mm.\n")

    # ── S-Parameters (existing microstrip workflow, streamlined) ──

    def _run_s_params(self):
        wx.CallAfter(self._log, "\n=== S-Parameter Simulation ===\n")
        freq_ghz = self._freq_ctrl.GetValue()
        res = self._res_ctrl.GetValue()

        stackup = build_stackup(self._board)
        sub_h = stackup.layers[0].thickness_mm if stackup and stackup.layers else 0.8

        for net_name in self._selected_nets:
            net = self._extractor.get_net(net_name)
            if not net.segments:
                continue
            w = net.avg_width_mm or 0.3
            wx.CallAfter(self._log, f"  {net_name}: {net.total_length_mm:.1f}mm, w={w:.3f}mm\n")

        wx.CallAfter(self._log, f"  Substrate h={sub_h}mm, Freq={freq_ghz}GHz\n")

        if not app_config.openems_available:
            wx.CallAfter(self._log,
                "openEMS not available — showing analytical estimates.\n")
            # Use analytical crosstalk results
            from simsuite.si.crosstalk import CrosstalkAnalyzer
            xt = CrosstalkAnalyzer()
            nets = [self._extractor.get_net(n) for n in self._selected_nets]
            for i, net_a in enumerate(nets):
                for net_b in nets[i + 1:]:
                    common = net_a.layers & net_b.layers
                    if not common:
                        continue
                    pairs = self._extractor.find_coupled_pairs([net_a.net_name, net_b.net_name])
                    if pairs:
                        p = pairs[0]
                        spacing = p.spacing_mm or 0.3
                        w = net_a.avg_width_mm or 0.3
                        result = xt.analyze_coupled_microstrip(
                            width_mm=w, spacing_mm=spacing,
                            height_mm=sub_h, length_mm=p.coupling_length_mm,
                        )
                        wx.CallAfter(self._log,
                            f"  {net_a.net_name} ↔ {net_b.net_name}: "
                            f"Z0={result.z0_single_ohms:.1f}Ω, "
                            f"NEXT={result.next_db:.1f}dB\n")
            wx.CallAfter(self._log, "Done. Install openEMS for full FDTD S-parameters.\n")
            return

        # Full openEMS via subprocess script. boundary_style='msl' (audit
        # §26/§27): the panel ground sits at z=0, where ground-face PML
        # stagnates depth-independently; msl = PEC ground + MUR air
        # (openEMS tutorial convention).
        cfg = OpenEMSConfig(fdtd_resolution=res, max_freq_ghz=freq_ghz,
                            boundary_style='msl')
        project = OpenEMSProject(cfg)
        project.set_stackup(stackup)
        bounds = self._board.board_bounds_mm()
        project.set_board_bounds(*bounds)

        # Layer mapping (audit §23): z=0 at the BOTTOM copper plane,
        # increasing upward — traces at their own layer's depth, and the
        # reference ground on the bottom layer at z=0.  The old code
        # mapped every layer to the total stack height and took the TOP
        # layer as ground, putting traces and GND coplanar.
        layer_to_z = build_layer_z_map(self._board, stackup,
                                       trace_z_fallback=sub_h)

        # Add ground plane on the BOTTOM copper layer (z=0)
        if self._board.copper_layers:
            project.add_ground_plane(self._board.copper_layers[-1].id,
                                     layer_to_z)

        for net_name in self._selected_nets:
            net = self._extractor.get_net(net_name)
            if net.segments:
                project.add_microstrip_trace(net, layer_to_z)
                project.add_trace_ports(net)

        wx.CallAfter(self._log, f"  Running openEMS ({len(self._selected_nets)} nets)...\n")

        sim_path = '/tmp/simsuite_openems_em'
        result = project.run(sim_path=sim_path, timeout=900)
        self._plugin._si_sim_path = sim_path
        self._last_sim_path = sim_path

        if result.success:
            wx.CallAfter(self._log, "  Simulation completed.\n")
            if result.truncation_warning:
                wx.CallAfter(self._log,
                    f"  WARNING: {result.truncation_warning}\n")
            for wline in (result.warnings or []):
                wx.CallAfter(self._log, f"  NOTE (openEMS): {wline}\n")
            if result.touchstone_path:
                wx.CallAfter(self._log, f"  Touchstone: {result.touchstone_path}\n")
                wx.CallAfter(self._plot_sparams, result.touchstone_path)
            if find_field_dump([Path(sim_path)]):
                wx.CallAfter(self._log,
                    "  E/H field dumps written — '3D Fields' tab → Render.\n")
                wx.CallAfter(self._field3d_status.SetLabel,
                    "E/H dumps ready — click Render 3D Fields")
        else:
            wx.CallAfter(self._log, "  Simulation failed.\n")
            # Structured openEMS diagnostics (truncation, PEC demotion, ...)
            # are attached to failed results too — surface them before the
            # raw stderr dump instead of leaving them buried in it.
            if result.truncation_warning:
                wx.CallAfter(self._log,
                    f"  WARNING: {result.truncation_warning}\n")
            for wline in (result.warnings or []):
                wx.CallAfter(self._log, f"  NOTE (openEMS): {wline}\n")
            if result.stderr:
                wx.CallAfter(self._log, result.stderr[-1000:] + "\n")

    # ── 3D field viewer (VTK isosurfaces + cut planes from FDTD dumps) ──

    def _field3d_search_dirs(self) -> list[Path]:
        dirs: list[Path] = []
        for cand in (self._last_sim_path, "/tmp/simsuite_openems_em"):
            if cand:
                p = Path(cand)
                if p not in dirs:
                    dirs.append(p)
        return dirs

    def _on_render_3d_fields(self, event):
        h5 = find_field_dump(self._field3d_search_dirs())
        if h5 is None:
            self._field3d_status.SetLabel(
                "No E/H dump found — run an FDTD simulation first")
            self._log("  No E/H field dump found — run an FDTD "
                      "simulation first.\n")
            return
        self._field3d_btn.Disable()
        self._field3d_status.SetLabel(
            f"Rendering 3D fields from {Path(h5).name}…")
        out_dir = Path(
            self._last_sim_path or "/tmp/simsuite_openems_em") / "simsuite_3d"

        def work():
            try:
                from simsuite.em.field_visualizer_3d import (
                    load_peak_snapshot,
                    render_cut_plane,
                    render_isosurfaces,
                )
                out_dir.mkdir(parents=True, exist_ok=True)
                fd, peak = load_peak_snapshot(h5, stride=4)
                iso = render_isosurfaces(
                    fd, out_dir / "e_iso.png", size=(1200, 900),
                    title=f"|E| peak {peak:.3g}", unit="V/m")
                cut = render_cut_plane(fd, out_dir / "e_cut.png")
                wx.CallAfter(self._show_3d_renders, iso, cut, peak)
            except Exception as e:
                wx.CallAfter(self._field3d_render_failed, e)

        threading.Thread(target=work, daemon=True).start()

    def _on_field3d_resize(self, event):
        event.Skip()
        self._apply_3d_bitmaps()

    def _apply_3d_bitmaps(self):
        """Scale the rendered images to fit the page (they clip otherwise)."""
        if self._field3d_iso_path is None and self._field3d_cut_path is None:
            return
        w, h = self._field3d_page.GetClientSize()
        avail_w = max(50, w - 16)
        avail_h = max(50, (h - 56) // 2)
        for ctrl, path in ((self._field3d_iso, self._field3d_iso_path),
                           (self._field3d_cut, self._field3d_cut_path)):
            if ctrl is None or path is None or not Path(path).exists():
                continue
            # wx.Bitmap.Rescale is a broken legacy shim in wx 4.2.4 —
            # scale through wx.Image instead.
            img = wx.Image(str(path))
            if not img.IsOk():
                continue
            bw, bh = img.GetWidth(), img.GetHeight()
            if bw > avail_w or bh > avail_h:
                scale = min(avail_w / bw, avail_h / bh)
                img.Rescale(max(1, int(bw * scale)), max(1, int(bh * scale)))
            ctrl.SetBitmap(wx.Bitmap(img))

    def _show_3d_renders(self, iso, cut, peak: float):
        self._field3d_status.SetLabel(
            f"Peak |E| {peak:.3g} — isosurfaces (top) + cut plane (bottom)")
        self._field3d_btn.Enable()
        self._results_nb.SetSelection(self._field3d_page_idx)
        self._log(f"  3D fields rendered (peak |E| {peak:.3g}).\n")
        try:
            self._field3d_iso_path = str(iso) if Path(iso).exists() else None
            self._field3d_cut_path = str(cut) if Path(cut).exists() else None
            self._apply_3d_bitmaps()
        except Exception as e:
            logger.warning("3D bitmap display failed: %r", e)

    def _field3d_render_failed(self, exc):
        self._field3d_status.SetLabel(f"Render failed: {exc}")
        self._field3d_btn.Enable()
        self._log(f"  3D render failed: {exc!r}\n")

    # ── 3D Field Solver ──

    def _run_3d_field(self):
        wx.CallAfter(self._log, "\n=== 3D Field Solver ===\n")

        if not app_config.openems_available:
            wx.CallAfter(self._log,
                "openEMS not available — generating analytical field data.\n")
            self._run_analytical_fields()
            return

        # TODO: Full 3D FDTD mesh + solve via openEMS Python bindings
        # For now, use the script-based approach with field dumps
        wx.CallAfter(self._log, "Generating full 3D FDTD simulation...\n")
        self._run_s_params()  # Reuse existing microscript workflow for trace fields

    def _run_analytical_fields(self):
        """Compute analytical B-fields around selected traces."""
        first_field = None
        for net_name in self._selected_nets:
            net = self._extractor.get_net(net_name)
            if not net.segments:
                continue

            w = net.avg_width_mm or 0.3
            wx.CallAfter(self._log, f"\n--- {net_name} ---\n")
            wx.CallAfter(self._log, f"  Length: {net.total_length_mm:.1f}mm, Width: {w:.3f}mm\n")

            # Assume 1A for field shape analysis
            trace_z = 0.0  # top layer
            current_a = 1.0
            # Real copper geometry: each track segment as an independent
            # current-carrying wire (a net is a graph, not one path — see
            # field_calculator._coerce_segments).  The old start-point
            # polyline fed the solver fictitious straight jumps.
            segs = [(seg.start_mm, seg.end_mm) for seg in net.segments]

            # Sensor + mesh centred on the copper's bounding box (trace
            # coords are absolute board coords — an origin-pinned sensor
            # measured empty space for nets away from (0, 0)).
            cx, cy = _seg_bbox_center(segs)
            sensor = SensorRegion(
                name=f"{net_name}_sensor",
                x_min=cx - 5, x_max=cx + 5,
                y_min=cy - 5, y_max=cy + 5,
                z_min=0, z_max=1,
            )

            result = compute_b_field_from_current(
                mesh_x=np.linspace(cx - 10, cx + 10, 200),
                mesh_y=np.linspace(cy - 10, cy + 10, 200),
                mesh_z=np.linspace(0, 2, 50),
                current_a=current_a,
                trace_points=segs,
                trace_z_mm=trace_z,
                trace_width_mm=w,
                sensor_region=sensor,
            )
            result.trace_net_name = net_name
            wx.CallAfter(self._log,
                f"  B-field at sensor centre (z=0.5mm): "
                f"{result.b_center_mt:.3f} mT (at 1A)\n")
            wx.CallAfter(self._log,
                f"  Mutual inductance: {result.mutual_inductance_nh:.1f} nH\n")
            if first_field is None:
                first_field = (net_name, segs, current_a, 0.5)

        if first_field is not None:
            wx.CallAfter(self._plot_field_map, *first_field)

    # ── Coreless Current Sensor ──

    def _run_current_sensor(self):
        wx.CallAfter(self._log, "\n=== Coreless Current Sensor ===\n")
        wx.CallAfter(self._log,
            f"  Nets: {', '.join(self._selected_nets)}\n")
        wx.CallAfter(self._log,
            f"  Sensor offset: {self._sensor_offset_ctrl.GetValue()}mm\n")

        from simsuite.pi.power_tree import PowerTreeDetector
        detector = PowerTreeDetector(self._board)
        rails = detector.scan()

        first_field = None
        for net_name in self._selected_nets:
            rail = next((r for r in rails if r.net_name == net_name), None)
            net = self._extractor.get_net(net_name)
            if not net.segments:
                continue

            # Determine current from PI solver or default
            current_a = 1.0
            if rail and rail.sources:
                current_a = rail.sources[0].current_a if hasattr(rail.sources[0], 'current_a') else 1.0

            wx.CallAfter(self._log, f"\n--- Sensor for {net_name} ---\n")
            wx.CallAfter(self._log, f"  Current: {current_a:.3f}A\n")
            wx.CallAfter(self._log, f"  Trace length: {net.total_length_mm:.1f}mm\n")

            # Compute analytical B-field and sensor results
            offset = self._sensor_offset_ctrl.GetValue()
            trace_z = 0.0
            segs = [(seg.start_mm, seg.end_mm) for seg in net.segments]

            # Hall plate centred over the copper (absolute board coords —
            # see _seg_bbox_center for why origin-pinned sensors are
            # meaningless for nets away from (0, 0)).
            cx, cy = _seg_bbox_center(segs)
            sensor = SensorRegion(
                name=f"{net_name}_hall_sensor",
                x_min=cx - 2, x_max=cx + 2,
                y_min=cy - 2, y_max=cy + 2,
                z_min=offset - 0.5, z_max=offset + 0.5,
                axis="z",
            )

            result = compute_b_field_from_current(
                mesh_x=np.linspace(cx - 10, cx + 10, 200),
                mesh_y=np.linspace(cy - 10, cy + 10, 200),
                mesh_z=np.linspace(0, 10, 100),
                current_a=current_a,
                trace_points=segs,
                trace_z_mm=trace_z,
                trace_width_mm=net.avg_width_mm or 0.3,
                sensor_region=sensor,
            )
            result.trace_net_name = net_name
            if first_field is None:
                first_field = (net_name, segs, current_a, offset)

            wx.CallAfter(self._log,
                f"  B-field at sensor: {result.b_center_mt:.3f} mT\n")
            wx.CallAfter(self._log,
                f"  Flux density: avg={result.flux_density_avg_mt:.3f} mT, "
                f"max={result.flux_density_max_mt:.3f} mT\n")
            wx.CallAfter(self._log,
                f"  Mutual inductance: {result.mutual_inductance_nh:.2f} nH\n")
            wx.CallAfter(self._log,
                f"  Skin depth (@1MHz): {result.skin_depth_um:.1f} µm\n")

            # Hall-plate output — physical relation V_H = I_bias·B_axis/(n·e·t)
            # (field_calculator.hall_output_v, documented plate parameters).
            # The plate senses the component of B along its normal
            # (sensor.axis); the measured current only sets B — it never
            # multiplies the sensitivity directly (audit §7).
            b_comps = result.b_center_vector  # (Bx, By, Bz), Tesla
            comp = {'x': 0, 'y': 1, 'z': 2}[sensor.axis.lower()]
            v_hall = hall_output_v(b_comps, sensor.axis)
            dom = max(range(3), key=lambda i: abs(b_comps[i]))
            names = ('Bx', 'By', 'Bz')
            wx.CallAfter(self._log,
                f"  Hall output (est.): {v_hall*1e6:+.2f} µV — plate senses "
                f"{names[comp]} ({b_comps[comp]*1e3:+.4f} mT); dominant "
                f"{names[dom]} ({b_comps[dom]*1e3:+.4f} mT)\n")
            wx.CallAfter(self._log,
                f"  (V_H = I_bias·B/(n·e·t): I_bias={HALL_PLATE_BIAS_A*1e3:.0f} mA, "
                f"n={HALL_CARRIER_DENSITY_M3:.0e} m⁻³, "
                f"t={HALL_PLATE_THICKNESS_M*1e6:.0f} µm; DC/low-f. A straight "
                "trace directly below gives an IN-PLANE field — a z-normal "
                "plate reads ~0 there.)\n")

        if first_field is not None:
            wx.CallAfter(self._plot_field_map, *first_field)
        wx.CallAfter(self._log, "\nDone.\n")
