from __future__ import annotations

import threading

import numpy as np
import wx

from simsuite.core.board import BoardData
from simsuite.si.crosstalk import CrosstalkAnalyzer
from simsuite.si.openems_bridge import OpenEMSConfig, OpenEMSProject, SimulationResult, build_layer_z_map
from simsuite.si.s_param import SParamAnalyzer
from simsuite.si.stackup import build_stackup
from simsuite.si.trace_extractor import TraceExtractor
from simsuite.ui.widgets.plot_canvas import MplCanvas


class SIPanel(wx.Panel):
    def __init__(self, parent, plugin):
        super().__init__(parent)
        self._plugin = plugin
        self._board: BoardData | None = None
        self._extractor: TraceExtractor | None = None
        self._last_result: SimulationResult | None = None
        self._sparam: SParamAnalyzer | None = None
        self._xtalk: CrosstalkAnalyzer = CrosstalkAnalyzer()

        vbox = wx.BoxSizer(wx.VERTICAL)

        tb = wx.BoxSizer(wx.HORIZONTAL)
        self._btn_analyze = wx.Button(self, label='Analyze Selected')
        self._btn_analyze.Bind(wx.EVT_BUTTON, self._on_analyze)
        self._btn_pairs = wx.Button(self, label='Find Coupled Pairs')
        self._btn_pairs.Bind(wx.EVT_BUTTON, self._on_find_pairs)
        self._btn_run = wx.Button(self, label='Run openEMS')
        self._btn_run.Bind(wx.EVT_BUTTON, self._on_run_openems)
        self._btn_export = wx.Button(self, label='Export Script')
        self._btn_export.Bind(wx.EVT_BUTTON, self._on_export_script)
        tb.AddMany([
            (self._btn_analyze, 0, wx.RIGHT, 4),
            (self._btn_pairs, 0, wx.RIGHT, 4),
            (self._btn_run, 0, wx.RIGHT, 4),
            (self._btn_export, 0, wx.RIGHT, 4),
        ])
        vbox.Add(tb, 0, wx.ALL | wx.EXPAND, 4)

        splitter = wx.SplitterWindow(self, style=wx.SP_LIVE_UPDATE | wx.SP_3DSASH)
        splitter.SetMinimumPaneSize(200)

        left_panel = wx.Panel(splitter)
        left_sizer = wx.BoxSizer(wx.VERTICAL)

        lbl_nets = wx.StaticText(left_panel, label='Signal Nets')
        left_sizer.Add(lbl_nets, 0, wx.ALL, 4)
        self._net_list = wx.CheckListBox(left_panel)
        left_sizer.Add(self._net_list, 1, wx.ALL | wx.EXPAND, 4)

        cfg_box = wx.StaticBox(left_panel, label='Simulation Config')
        cfg_sizer = wx.StaticBoxSizer(cfg_box, wx.VERTICAL)
        fg = wx.FlexGridSizer(2, 2, 4, 8)
        fg.Add(wx.StaticText(left_panel, label='Max Freq (GHz):'))
        self._freq_ctrl = wx.SpinCtrlDouble(left_panel, min=0.1, max=100, initial=10, inc=0.5)
        fg.Add(self._freq_ctrl)
        fg.Add(wx.StaticText(left_panel, label='Resolution (mm):'))
        self._res_ctrl = wx.SpinCtrlDouble(left_panel, min=0.05, max=5, initial=0.5, inc=0.05)
        fg.Add(self._res_ctrl)
        cfg_sizer.Add(fg, 0, wx.ALL | wx.EXPAND, 4)
        left_sizer.Add(cfg_sizer, 0, wx.ALL | wx.EXPAND, 4)

        pairs_box = wx.StaticBox(left_panel, label='Coupled Pairs')
        pairs_sizer = wx.StaticBoxSizer(pairs_box, wx.VERTICAL)
        self._pairs_list = wx.ListCtrl(left_panel, style=wx.LC_REPORT | wx.LC_SINGLE_SEL)
        self._pairs_list.AppendColumn('Agressor', width=80)
        self._pairs_list.AppendColumn('Victim', width=80)
        self._pairs_list.AppendColumn('Spacing', width=60)
        self._pairs_list.AppendColumn('Length', width=60)
        pairs_sizer.Add(self._pairs_list, 1, wx.ALL | wx.EXPAND, 4)
        left_sizer.Add(pairs_sizer, 1, wx.ALL | wx.EXPAND, 4)

        left_panel.SetSizer(left_sizer)

        right_panel = wx.Panel(splitter)
        right_sizer = wx.BoxSizer(wx.VERTICAL)

        self._results_nb = wx.Notebook(right_panel)
        self._sparam_panel = _SParamPlotPanel(self._results_nb)
        self._results_nb.AddPage(self._sparam_panel, 'S-Parameters')
        self._xtalk_panel = _XtalkPanel(self._results_nb)
        self._results_nb.AddPage(self._xtalk_panel, 'Crosstalk')
        self._tdr_panel = _TDRPanel(self._results_nb)
        self._results_nb.AddPage(self._tdr_panel, 'TDR / Impedance')
        self._eye_panel = _EyePanel(self._results_nb)
        self._results_nb.AddPage(self._eye_panel, 'Eye Diagram')
        right_sizer.Add(self._results_nb, 1, wx.ALL | wx.EXPAND, 4)

        lbl_log = wx.StaticText(right_panel, label='Log')
        right_sizer.Add(lbl_log, 0, wx.LEFT | wx.TOP, 4)
        self._log = wx.TextCtrl(right_panel, style=wx.TE_MULTILINE | wx.TE_READONLY | wx.TE_BESTWRAP,
                                size=(-1, 120))
        right_sizer.Add(self._log, 1, wx.ALL | wx.EXPAND, 4)

        right_panel.SetSizer(right_sizer)

        splitter.SplitVertically(left_panel, right_panel, 280)
        vbox.Add(splitter, 1, wx.ALL | wx.EXPAND, 4)

        self.SetSizer(vbox)
        self._log.AppendText('KiCad SimSuite — Signal Integrity Module\n')
        self._log.AppendText('Select signal nets and click "Analyze Selected" for analytical crosstalk.\n')
        self._log.AppendText('Click "Run openEMS" to run FDTD simulation (requires openEMS installed).\n')

    def on_board_changed(self):
        self._board = self._plugin.board if self._plugin else None
        self._refresh_nets()

    def _refresh_nets(self):
        self._net_list.Clear()
        self._pairs_list.DeleteAllItems()
        if not self._board:
            self._log.AppendText('No board loaded.\n')
            return
        self._extractor = TraceExtractor(self._board)
        signal_nets = self._extractor.extract_signal_nets()
        self._net_list.AppendItems(signal_nets)
        for i in range(min(len(signal_nets), 3)):
            self._net_list.Check(i)
        self._log.AppendText(f'Found {len(signal_nets)} signal nets.\n')

    def _selected_nets(self) -> list[str]:
        return [self._net_list.GetString(i) for i in range(self._net_list.Count)
                if self._net_list.IsChecked(i)]

    def _on_find_pairs(self, event):
        if not self._extractor:
            self._log.AppendText('No board loaded.\n')
            return
        nets = self._selected_nets()
        if len(nets) < 2:
            self._log.AppendText('Select at least 2 nets to find coupled pairs.\n')
            return
        pairs = self._extractor.find_coupled_pairs(nets)
        self._pairs_list.DeleteAllItems()
        for p in pairs:
            self._pairs_list.Append([
                p.aggressor.net_name,
                p.victim.net_name,
                f'{p.spacing_mm:.2f}' if p.spacing_mm else '?',
                f'{p.coupling_length_mm:.1f}',
            ])
        self._log.AppendText(f'Found {len(pairs)} coupled pairs.\n')

    def _on_analyze(self, event):
        if not self._extractor:
            self._log.AppendText('No board loaded.\n')
            return
        nets = self._selected_nets()
        if not nets:
            self._log.AppendText('Select at least one net.\n')
            return
        self._log.AppendText('\n=== Analytical Crosstalk Analysis ===\n')
        self._log.AppendText(
            '(Hammerstad–Jensen coupled-line impedances + Simonovich '
            'NEXT/FEXT saturation — engineering estimate, not '
            'field-solver accuracy; see docs/accuracy-audit.md)\n'
        )
        stackup = build_stackup(self._board) if self._board else None
        sub_h = stackup.layers[0].thickness_mm if stackup and stackup.layers else 0.8
        for net_name in nets:
            net = self._extractor.get_net(net_name)
            if not net.segments:
                continue
            w = net.avg_width_mm or 0.3
            for other in nets:
                if other == net_name:
                    continue
                net_other = self._extractor.get_net(other)
                common = net.layers & net_other.layers
                if not common:
                    continue
                pairs = self._extractor.find_coupled_pairs([net_name, other])
                if not pairs:
                    continue
                p = pairs[0]
                spacing = p.spacing_mm or 0.3
                result = self._xtalk.analyze_coupled_microstrip(
                    width_mm=w, spacing_mm=spacing,
                    height_mm=sub_h, length_mm=p.coupling_length_mm,
                )
                self._log.AppendText(
                    f'{net_name} ↔ {other}: Z0={result.z0_single_ohms:.1f}Ω, '
                    f'NEXT={result.next_db:.1f}dB, FEXT={result.fext_db:.1f}dB\n'
                )
        self._log.AppendText('Done.\n')

    def _on_run_openems(self, event):
        if not self._extractor or not self._board:
            self._log.AppendText('No board loaded.\n')
            return
        nets = self._selected_nets()
        if not nets:
            self._log.AppendText('Select at least one net.\n')
            return

        # Ensure openEMS is available — offer an on-demand source build
        # (openems_setup.build_openems) when it is missing.
        from simsuite.app.config import config as app_config
        if not app_config.openems_available and not self._offer_openems_setup():
            return

        freq_ghz = self._freq_ctrl.GetValue()
        res = self._res_ctrl.GetValue()
        # msl (audit §26/§27): PEC ground face — panel ground is at z=0,
        # where ground-face PML stagnates depth-independently.
        config = OpenEMSConfig(fdtd_resolution=res, max_freq_ghz=freq_ghz,
                               boundary_style='msl')

        stackup = build_stackup(self._board)
        if not stackup.layers:
            self._log.AppendText('Warning: No dielectric stackup found. Using default FR-4 (0.8mm).\n')
        sub_h = stackup.layers[0].thickness_mm if stackup.layers else 0.8

        project = OpenEMSProject(config)
        project.set_stackup(stackup)
        bounds = self._board.board_bounds_mm()
        project.set_board_bounds(*bounds)

        # z convention (audit §23): z=0 at the BOTTOM copper plane,
        # increasing upward; reference ground = bottom copper layer at
        # z=0, traces at their own layer's depth.  The old code mapped
        # every layer to the total stack height and took the TOP layer
        # as ground — traces and GND ended up coplanar and the port
        # probes referenced empty space.
        layer_to_z = build_layer_z_map(self._board, stackup,
                                       trace_z_fallback=sub_h)
        ground_layer = self._board.copper_layers[-1]
        project.add_ground_plane(ground_layer.id, layer_to_z)

        for net_name in nets:
            net = self._extractor.get_net(net_name)
            if net.segments:
                project.add_microstrip_trace(net, layer_to_z)
                project.add_trace_ports(net)

        self._log.AppendText('\n=== Running openEMS ===\n')
        self._log.AppendText(f'  Nets: {", ".join(nets)}\n')
        self._log.AppendText(f'  Freq: {freq_ghz}GHz, Res: {res}mm\n')
        self._log.AppendText(f'  Ports: {len(project._ports)}\n')
        self._btn_run.Disable()
        self._btn_run.SetLabel('Running...')

        def _run_worker():
            try:
                sim_path = '/tmp/simsuite_openems'
                result = project.run(sim_path=sim_path, timeout=900)
                wx.CallAfter(self._on_sim_complete, result, sim_path)
            except Exception as e:
                wx.CallAfter(self._on_sim_error, str(e))

        t = threading.Thread(target=_run_worker, daemon=True)
        t.start()

    def _offer_openems_setup(self) -> bool:
        """Prompt to build openEMS on demand. True if available afterwards.

        openEMS is a compiled C++ FDTD solver — not available via pip.  When
        the binary is missing, offer to build it from source with the bundled
        ``scripts/build_openems.sh`` into ``~/.local/openems`` (which
        ``simsuite.app.config`` auto-detects).  The build runs in a worker
        thread inside :class:`WorkerDialog`; wx timers stay on the main
        thread.
        """
        from simsuite.app import openems_setup

        script = openems_setup.find_build_script()
        if script is None:
            self._log.AppendText('Build script not found. Install openEMS manually.\n')
            self._log.AppendText(openems_setup.manual_instructions() + '\n')
            return False

        missing = openems_setup.check_build_prereqs()
        if missing:
            self._log.AppendText(f'Missing build tools: {", ".join(missing)}.\n')
            self._log.AppendText(openems_setup.manual_instructions() + '\n')
            return False

        answer = wx.MessageBox(
            "openEMS is not installed on this system.\n\n"
            "SimSuite can build it from source into ~/.local/openems "
            "(requires git, cmake, python3, and a C++ toolchain; "
            "takes ~10-30 minutes).\n\n"
            "Build it now?",
            "openEMS not found",
            wx.YES_NO | wx.ICON_QUESTION | wx.NO_DEFAULT,
        )
        if answer != wx.YES:
            self._log.AppendText(openems_setup.manual_instructions() + '\n')
            return False

        def _task(progress):
            return openems_setup.build_openems(progress=progress)

        from simsuite.ui.worker_dialog import WorkerDialog
        dlg = WorkerDialog(self, "Building openEMS", _task, size=(700, 480))
        try:
            dlg.ShowModal()
        finally:
            dlg.Destroy()

        from simsuite.app.config import config as app_config
        if app_config.openems_available:
            self._log.AppendText("openEMS is now available. Click 'Run openEMS' again.\n")
            return True
        self._log.AppendText("openEMS build did not complete. See manual instructions below.\n")
        self._log.AppendText(openems_setup.manual_instructions() + '\n')
        return False

    def _on_sim_complete(self, result, sim_path):
        self._last_result = result
        self._plugin._si_sim_path = sim_path
        self._btn_run.Enable()
        self._btn_run.SetLabel('Run openEMS')
        if result.success:
            self._log.AppendText('Simulation completed.\n')
            # Structured diagnostics (timestep-cap truncation, PML-budget
            # clamps, openEMS warnings) — the EM panel has always shown
            # these; the SI panel used to swallow them on success.
            if result.truncation_warning:
                self._log.AppendText(
                    f'  WARNING: {result.truncation_warning}\n')
            for wline in (result.warnings or []):
                self._log.AppendText(f'  NOTE (openEMS): {wline}\n')
            if result.touchstone_path:
                self._log.AppendText(f'  Touchstone: {result.touchstone_path}\n')
                self._load_touchstone(result.touchstone_path)
        elif result.stderr and 'not found' in result.stderr:
            self._log.AppendText('openEMS binary not found. Install openEMS or use "Export Script".\n')
        else:
            self._log.AppendText('Simulation failed.\n')
            if result.truncation_warning:
                self._log.AppendText(
                    f'  WARNING: {result.truncation_warning}\n')
            for wline in (result.warnings or []):
                self._log.AppendText(f'  NOTE (openEMS): {wline}\n')
            if result.stdout:
                self._log.AppendText(result.stdout[-2000:] + '\n')
            if result.stderr:
                self._log.AppendText(result.stderr[-2000:] + '\n')

    def _on_sim_error(self, error_msg):
        self._btn_run.Enable()
        self._btn_run.SetLabel('Run openEMS')
        self._log.AppendText(f'Simulation error: {error_msg}\n')

    def _on_export_script(self, event):
        if not self._extractor or not self._board:
            self._log.AppendText('No board loaded.\n')
            return
        nets = self._selected_nets()
        if not nets:
            self._log.AppendText('Select at least one net.\n')
            return

        freq_ghz = self._freq_ctrl.GetValue()
        res = self._res_ctrl.GetValue()
        # msl (audit §26/§27): PEC ground face — panel ground is at z=0,
        # where ground-face PML stagnates depth-independently.
        config = OpenEMSConfig(fdtd_resolution=res, max_freq_ghz=freq_ghz,
                               boundary_style='msl')
        stackup = build_stackup(self._board)
        project = OpenEMSProject(config)
        project.set_stackup(stackup)
        bounds = self._board.board_bounds_mm()
        project.set_board_bounds(*bounds)

        # Same z convention as _on_run_openems (audit §23): per-layer
        # depths, bottom copper layer as the z=0 reference ground.
        layer_to_z = build_layer_z_map(self._board, stackup,
                                       trace_z_fallback=0.8)
        ground_layer = self._board.copper_layers[-1]
        project.add_ground_plane(ground_layer.id, layer_to_z)
        for net_name in nets:
            net = self._extractor.get_net(net_name)
            if net.segments:
                project.add_microstrip_trace(net, layer_to_z)
                project.add_trace_ports(net)

        script = project.generate_script()

        with wx.FileDialog(self, 'Save openEMS Script', wildcard='Python files (*.py)|*.py',
                           style=wx.FD_SAVE | wx.FD_OVERWRITE_PROMPT) as dlg:
            if dlg.ShowModal() == wx.ID_OK:
                with open(dlg.GetPath(), 'w') as f:
                    f.write(script)
                self._log.AppendText(f'Saved script to {dlg.GetPath()}\n')
                self._log.AppendText(f'Run: openEMS {dlg.GetPath()}\n')

    def _load_touchstone(self, path: str):
        try:
            self._sparam = SParamAnalyzer(path)
            if not self._sparam.is_loaded:
                self._log.AppendText('Failed to load Touchstone file.\n')
                return
            self._log.AppendText(f'Loaded {self._sparam.n_ports}-port Touchstone.\n')
            self._log.AppendText(f'  Freq range: {self._sparam.freqs_ghz[0]:.2f}–{self._sparam.freqs_ghz[-1]:.2f} GHz\n')

            n = self._sparam.n_ports
            for i in range(min(2, n)):
                for j in range(min(2, n)):
                    if i != j:
                        band = self._sparam.insertion_loss() if i == 0 and j == 1 else None
                        if band is not None:
                            self._sparam_panel.plot(band.freqs_hz, band.s_db, band.label)

            il = self._sparam.insertion_loss_max_db
            rl = self._sparam.return_loss_max_db
            if il is not None:
                self._log.AppendText(f'  Max insertion loss: {il:.1f} dB\n')
            if rl is not None:
                self._log.AppendText(f'  Max return loss: {rl:.1f} dB\n')

            xt = self._sparam.max_xtalk_db
            if xt is not None:
                self._log.AppendText(f'  Max crosstalk: {xt:.1f} dB\n')
                self._xtalk_panel.show(xt, xt, None, None)

            tdr = self._sparam.compute_tdr()
            if tdr is not None:
                self._tdr_panel.plot(tdr.time_ns, tdr.impedance_ohms)
                self._log.AppendText(f'  TDR: Z0={np.mean(tdr.impedance_ohms):.1f}Ω\n')

            eye = self._sparam.compute_eye()
            if eye is not None:
                self._eye_panel.plot(eye.time_ns, eye.voltage)
                fg = self._sparam.freqs_ghz
                band = f'{fg[-1]:.1f} GHz' if len(fg) else 'n/a'
                self._log.AppendText(
                    f'  Eye @10 Gbps (PRBS ⊛ S21, sweep ≤ {band}): '
                    f'H(P5–P95)={eye.eye_height_v:.3f} V, '
                    f'H(3σ)={eye.eye_height_3sigma_v:.3f} V, '
                    f'H@BER {eye.ber:.0e}={eye.eye_height_ber_v:.3f} V, '
                    f'W(50%)={eye.eye_width_ns:.3f} ns, '
                    f'crossing jitter RMS={eye.jitter_rms_ps:.1f} ps\n'
                )

        except Exception as e:
            self._log.AppendText(f'Error loading Touchstone: {e}\n')


class _SParamPlotPanel(wx.Panel):
    def __init__(self, parent):
        super().__init__(parent)
        vbox = wx.BoxSizer(wx.VERTICAL)
        self._canvas = MplCanvas(self, figsize=(6, 4))
        vbox.Add(self._canvas, 1, wx.ALL | wx.EXPAND, 4)
        self.SetSizer(vbox)

    def plot(self, freqs_hz, s_db, label=''):
        ax = self._canvas._axes
        ax.clear()
        ghz = freqs_hz * 1e-9
        ax.plot(ghz, s_db)
        ax.set_xlabel('Frequency (GHz)')
        ax.set_ylabel('Magnitude (dB)')
        ax.set_title(label)
        ax.grid(True)
        self._canvas.draw()


class _XtalkPanel(wx.Panel):
    def __init__(self, parent):
        super().__init__(parent)
        vbox = wx.BoxSizer(wx.VERTICAL)
        self._log = wx.TextCtrl(self, style=wx.TE_MULTILINE | wx.TE_READONLY)
        vbox.Add(self._log, 1, wx.ALL | wx.EXPAND, 4)
        self.SetSizer(vbox)
        self._log.AppendText('Crosstalk results will appear here.\n')

    def show(self, next_db, fext_db, z0_single, z0_diff):
        self._log.Clear()
        self._log.AppendText('Crosstalk Analysis Results\n')
        self._log.AppendText(f'  NEXT: {next_db:.1f} dB\n')
        self._log.AppendText(f'  FEXT: {fext_db:.1f} dB\n')
        if z0_single:
            self._log.AppendText(f'  Z0 (single): {z0_single:.1f} Ω\n')
        if z0_diff:
            self._log.AppendText(f'  Z0 (diff): {z0_diff:.1f} Ω\n')


class _TDRPanel(wx.Panel):
    def __init__(self, parent):
        super().__init__(parent)
        vbox = wx.BoxSizer(wx.VERTICAL)
        self._canvas = MplCanvas(self, figsize=(6, 3))
        vbox.Add(self._canvas, 1, wx.ALL | wx.EXPAND, 4)
        self.SetSizer(vbox)

    def plot(self, time_ns, imp_ohms):
        ax = self._canvas._axes
        ax.clear()
        ax.plot(time_ns, imp_ohms)
        ax.axhline(50, color='gray', linestyle='--', alpha=0.5)
        ax.set_xlabel('Time (ns)')
        ax.set_ylabel('Impedance (Ω)')
        ax.set_title('TDR Impedance Profile')
        ax.grid(True)
        self._canvas.draw()


class _EyePanel(wx.Panel):
    def __init__(self, parent):
        super().__init__(parent)
        vbox = wx.BoxSizer(wx.VERTICAL)
        self._canvas = MplCanvas(self, figsize=(6, 3))
        vbox.Add(self._canvas, 1, wx.ALL | wx.EXPAND, 4)
        self.SetSizer(vbox)

    def plot(self, time_ns, voltage):
        ax = self._canvas._axes
        ax.clear()
        # NaN-separated input: one trace per bit — the classic eye.
        ax.plot(time_ns, voltage, color='tab:blue', lw=0.5, alpha=0.25)
        ax.set_xlabel('Time within unit interval (ns)')
        ax.set_ylabel('Voltage (V)')
        ax.set_title('Eye Diagram — PRBS ⊛ S21')
        ax.grid(True)
        self._canvas.draw()
