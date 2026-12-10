from __future__ import annotations

import threading

import wx

from simsuite.core.board import BoardData
from simsuite.pi.net_extractor import NetExtractor
from simsuite.pi.power_tree import PowerRail, PowerTreeDetector
from simsuite.pi.solver import PISolver
from simsuite.pi.thermal import PIThermalSolver, ThermalResults
from simsuite.ui.board_canvas import BoardCanvas


def _format_voltage(rail) -> str:
    if rail.suggested_voltage is None and rail.voltage == 0.0:
        return "?V"
    return f"{rail.voltage:.3g}V"


def _safe_log(ctrl: wx.TextCtrl, msg: str) -> None:
    """Append text to a wx.TextCtrl and scroll to bottom. Thread-safe if called via CallAfter."""
    ctrl.AppendText(msg)
    # Scroll caret to the end so latest text is visible
    ctrl.ShowPosition(ctrl.GetLastPosition())


class PIPanel(wx.Panel):
    def __init__(self, parent, plugin):
        super().__init__(parent)
        self._plugin = plugin
        self._board: BoardData | None = None
        self._rails: list[PowerRail] = []
        self._current_rail: PowerRail | None = None
        self._solver: PISolver | None = None
        self._results = None
        self._thermal_results: ThermalResults | None = None

        vbox = wx.BoxSizer(wx.VERTICAL)

        # -- Toolbar (row 1: rail selection + BC placement) --
        toolbar = wx.BoxSizer(wx.HORIZONTAL)

        self._btn_discover = wx.Button(self, label="Discover Rails")
        self._btn_discover.Bind(wx.EVT_BUTTON, self._on_discover)
        toolbar.Add(self._btn_discover, 0, wx.RIGHT, 4)

        self._btn_update_rails = wx.Button(self, label="Update Rails")
        self._btn_update_rails.Bind(wx.EVT_BUTTON, self._on_update_rails)
        self._btn_update_rails.Disable()
        toolbar.Add(self._btn_update_rails, 0, wx.RIGHT, 6)

        toolbar.Add(wx.StaticText(self, label="  Mode:"), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 4)
        self._mode_radio = wx.RadioBox(
            self, choices=["Source", "Load", "View"],
            style=wx.RA_HORIZONTAL, majorDimension=3,
        )
        self._mode_radio.Bind(wx.EVT_RADIOBOX, self._on_mode_change)
        toolbar.Add(self._mode_radio, 0, wx.RIGHT, 12)

        toolbar.Add(wx.StaticText(self, label="Layer:"), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 4)
        self._layer_combo = wx.ComboBox(self, choices=[], style=wx.CB_READONLY, size=(160, -1))
        self._layer_combo.Bind(wx.EVT_COMBOBOX, self._on_layer_change)
        toolbar.Add(self._layer_combo, 0, wx.RIGHT, 12)

        toolbar.Add(wx.StaticText(self, label="Rail V:"), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 4)
        self._rail_voltage_ctrl = wx.TextCtrl(self, value="0.0", size=(70, -1))
        toolbar.Add(self._rail_voltage_ctrl, 0, wx.RIGHT, 4)
        self._btn_apply_v = wx.Button(self, label="Set V")
        self._btn_apply_v.Bind(wx.EVT_BUTTON, self._on_apply_voltage)
        toolbar.Add(self._btn_apply_v, 0, wx.RIGHT, 8)

        vbox.Add(toolbar, 0, wx.ALL | wx.EXPAND, 8)

        # -- Toolbar (row 2: mesh/solve + result display + thermal) --
        # Split from row 1 so both rows fit the default frame width —
        # a single row clipped the Grid button at 1000-1100 px windows.
        thermal_bar = wx.BoxSizer(wx.HORIZONTAL)

        thermal_bar.Add(wx.StaticText(self, label="Cell:"), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 2)
        self._cell_size_ctrl = wx.TextCtrl(self, value="1.0", size=(50, -1))
        thermal_bar.Add(self._cell_size_ctrl, 0, wx.RIGHT, 12)

        self._btn_solve = wx.Button(self, label="Solve")
        self._btn_solve.Bind(wx.EVT_BUTTON, self._on_solve)
        self._btn_solve.Disable()
        thermal_bar.Add(self._btn_solve, 0, wx.RIGHT, 6)

        self._btn_heatmap = wx.ToggleButton(self, label="Heatmap")
        self._btn_heatmap.Bind(wx.EVT_TOGGLEBUTTON, self._on_toggle_heatmap)
        self._btn_heatmap.Disable()
        thermal_bar.Add(self._btn_heatmap, 0, wx.RIGHT, 2)

        self._hm_mode = wx.Choice(self, choices=["Voltage", "IR Drop", "Temperature", "Power Density"])
        self._hm_mode.SetSelection(0)
        self._hm_mode.Bind(wx.EVT_CHOICE, self._on_heatmap_mode)
        self._hm_mode.Disable()
        thermal_bar.Add(self._hm_mode, 0, wx.RIGHT, 6)

        self._btn_grid = wx.ToggleButton(self, label="Grid")
        self._btn_grid.Bind(wx.EVT_TOGGLEBUTTON, self._on_toggle_grid)
        self._btn_grid.Disable()
        thermal_bar.Add(self._btn_grid, 0, wx.RIGHT, 10)

        self._chk_thermal = wx.CheckBox(self, label="Thermal Coupling")
        self._chk_thermal.SetValue(False)
        self._chk_thermal.Bind(wx.EVT_CHECKBOX, self._on_thermal_toggle)
        thermal_bar.Add(self._chk_thermal, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 8)

        thermal_bar.Add(wx.StaticText(self, label="T_amb (°C):"), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 4)
        self._ambient_ctrl = wx.TextCtrl(self, value="25.0", size=(50, -1))
        thermal_bar.Add(self._ambient_ctrl, 0, wx.RIGHT, 8)

        thermal_bar.Add(wx.StaticText(self, label="h (W/m²K):"), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 4)
        self._h_conv_ctrl = wx.TextCtrl(self, value="10.0", size=(50, -1))
        thermal_bar.Add(self._h_conv_ctrl, 0, wx.RIGHT, 8)

        thermal_bar.Add(wx.StaticText(self, label="Max iter:"), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 4)
        self._thermal_iter_ctrl = wx.TextCtrl(self, value="10", size=(40, -1))
        thermal_bar.Add(self._thermal_iter_ctrl, 0, wx.RIGHT, 8)

        vbox.Add(thermal_bar, 0, wx.LEFT | wx.RIGHT | wx.BOTTOM | wx.EXPAND, 8)

        # -- Main 3-pane area --
        main_hbox = wx.BoxSizer(wx.HORIZONTAL)

        # Left: rail list
        left_panel = wx.Panel(self)
        left_vbox = wx.BoxSizer(wx.VERTICAL)
        left_vbox.Add(wx.StaticText(left_panel, label="Rails"), 0, wx.ALL, 4)
        self._rail_list = wx.ListBox(left_panel, style=wx.LB_SINGLE)
        self._rail_list.Bind(wx.EVT_LISTBOX, self._on_select_rail)
        left_vbox.Add(self._rail_list, 1, wx.EXPAND | wx.ALL, 2)
        left_panel.SetSizer(left_vbox)
        main_hbox.Add(left_panel, 0, wx.EXPAND | wx.RIGHT, 4)

        # Center: board canvas
        self._canvas: BoardCanvas | None = None
        self._canvas_placeholder = wx.Panel(self)
        self._canvas_placeholder.SetMinSize((400, 300))
        self._canvas_sizer = wx.BoxSizer(wx.VERTICAL)
        self._canvas_placeholder.SetSizer(self._canvas_sizer)
        main_hbox.Add(self._canvas_placeholder, 1, wx.EXPAND)

        # Right: BC info panel
        right_panel = wx.Panel(self, size=(260, -1))
        right_vbox = wx.BoxSizer(wx.VERTICAL)

        right_vbox.Add(wx.StaticText(right_panel, label="Sources"), 0, wx.ALL, 4)
        self._src_list = wx.ListBox(right_panel, style=wx.LB_SINGLE)
        right_vbox.Add(self._src_list, 1, wx.EXPAND | wx.ALL, 2)
        btn_del_src = wx.Button(right_panel, label="Delete Source")
        btn_del_src.Bind(wx.EVT_BUTTON, self._on_delete_source)
        right_vbox.Add(btn_del_src, 0, wx.EXPAND | wx.ALL, 2)

        right_vbox.Add(wx.StaticText(right_panel, label="Loads"), 0, wx.ALL, 4)
        self._load_list = wx.ListBox(right_panel, style=wx.LB_SINGLE)
        right_vbox.Add(self._load_list, 1, wx.EXPAND | wx.ALL, 2)
        btn_del_load = wx.Button(right_panel, label="Delete Load")
        btn_del_load.Bind(wx.EVT_BUTTON, self._on_delete_load)
        right_vbox.Add(btn_del_load, 0, wx.EXPAND | wx.ALL, 2)

        right_vbox.Add(wx.StaticLine(right_panel), 0, wx.EXPAND | wx.ALL, 4)
        self._btn_reset = wx.Button(right_panel, label="Reset All BCs")
        self._btn_reset.Bind(wx.EVT_BUTTON, self._on_reset_bcs)
        right_vbox.Add(self._btn_reset, 0, wx.EXPAND | wx.ALL, 2)

        rail_info_vbox = wx.BoxSizer(wx.VERTICAL)
        self._rail_info = wx.StaticText(right_panel, label="")
        rail_info_vbox.Add(self._rail_info, 0, wx.ALL, 4)

        right_vbox.Add(rail_info_vbox, 0, wx.EXPAND)
        right_panel.SetSizer(right_vbox)
        main_hbox.Add(right_panel, 0, wx.EXPAND | wx.LEFT, 4)

        vbox.Add(main_hbox, 1, wx.EXPAND | wx.LEFT | wx.RIGHT, 4)

        # -- Log --
        self._log = wx.TextCtrl(
            self, style=wx.TE_MULTILINE | wx.TE_READONLY | wx.TE_BESTWRAP,
            size=(-1, 100),
        )
        vbox.Add(self._log, 0, wx.ALL | wx.EXPAND, 8)

        self.SetSizer(vbox)
        self._log.AppendText("KiCad SimSuite — Power Integrity Module\n")
        self._log.AppendText("Auto-detecting power nets...\n")
        wx.CallAfter(self._auto_init)

    # -- Auto init --

    def _auto_init(self):
        board_data = getattr(self._plugin, 'board', None)
        if not board_data:
            self._log.AppendText("No board available. Click 'Discover Rails' when ready.\n")
            return
        self._do_discover(board_data)
        self._auto_select_rail()

    def _auto_select_rail(self):
        candidates = [
            r for r in self._rails
            if r.n_zones > 0 and r.net_name.upper() not in ('GND', 'VSS')
        ]
        if not candidates:
            candidates = [r for r in self._rails if r.n_zones > 0]
        if not candidates:
            return
        target = candidates[0]
        for i, r in enumerate(self._rails):
            if r is target:
                self._rail_list.Select(i)
                self._select_rail(target)
                break

    # -- Event handlers --

    def _on_discover(self, event):
        board_data = getattr(self._plugin, 'board', None)
        if not board_data:
            wx.MessageBox(
                "No board loaded. Open a PCB in KiCad first.",
                "Error", wx.OK | wx.ICON_ERROR,
            )
            return
        self._do_discover(board_data)

    def _do_discover(self, board_data: BoardData):
        self._board = board_data
        self._current_rail = None
        self._solver = None
        self._results = None
        self._canvas = None
        self._canvas_sizer.Clear(delete_windows=True)

        detector = PowerTreeDetector(self._board)
        self._rails = detector.scan()

        self._rail_list.Clear()
        for rail in self._rails:
            v_str = _format_voltage(rail)
            label = f"{rail.net_name}  ({v_str}, {rail.n_zones}z/{rail.n_pads}p)"
            self._rail_list.Append(label)

        self._log.AppendText(f"\nDiscovered {len(self._rails)} rail(s):\n")
        for rail in self._rails:
            v_str = _format_voltage(rail)
            hint = ""
            if rail.suggested_voltage is not None:
                hint = f"  (hint: {rail.suggested_voltage}V)"
            self._log.AppendText(
                f"  {rail.net_name}: {v_str}, {rail.n_zones}z, {rail.n_pads}p{hint}\n"
            )

        # Populate layer combo (F_Cu first, B_Cu last — matches KiCad layer manager order)
        if self._board:
            self._layer_combo.Clear()
            for layer in self._board.copper_layers:
                self._layer_combo.Append(f"{layer.name} (id={layer.id})", layer.id)
            if self._board.copper_layers:
                self._layer_combo.SetSelection(0)

        self._btn_update_rails.Enable()

    def _on_update_rails(self, event):
        # Always reload from KiCad to pick up board changes (zone rebuilds, etc.)
        # rather than using the cached BoardData.
        if not self._plugin:
            return
        self._log.AppendText("\nReloading board from KiCad...\n")
        self._btn_update_rails.Disable()

        # The IPC server lives in the same process as this UI thread; a
        # synchronous get_board() here would starve its dispatch loop.
        # Reload on a worker thread and marshal the result back.
        def _worker():
            self._plugin.load_board()
            board_data = getattr(self._plugin, "board", None)

            def _done():
                self._btn_update_rails.Enable()
                if not board_data:
                    wx.MessageBox(
                        "No board loaded. Open a PCB in KiCad first.",
                        "Error", wx.OK | wx.ICON_ERROR,
                    )
                    return
                self._do_update_rails(board_data)

            wx.CallAfter(_done)

        threading.Thread(target=_worker, daemon=True, name="simsuite-reload").start()

    def _do_update_rails(self, board_data: BoardData):
        """Re-scan rails, preserve BCs, auto-rerun if results existed."""
        had_results = self._results is not None
        old_rail_name = self._current_rail.net_name if self._current_rail else None

        # Snapshot existing BCs keyed by net name
        old_bcs: dict[str, dict] = {}
        for rail in self._rails:
            old_bcs[rail.net_name] = {
                'sources': list(rail.sources),
                'loads': list(rail.loads),
                'voltage': rail.voltage,
            }

        # Re-scan rails
        self._board = board_data
        detector = PowerTreeDetector(self._board)
        new_rails = detector.scan()

        # Report changes
        old_names = {r.net_name for r in self._rails}
        new_names = {r.net_name for r in new_rails}
        added = new_names - old_names
        removed = old_names - new_names

        # Transfer BCs to new rails that match by name
        bcs_transferred = 0
        for new_rail in new_rails:
            if new_rail.net_name in old_bcs:
                bcs = old_bcs[new_rail.net_name]
                new_rail.sources = bcs['sources']
                new_rail.loads = bcs['loads']
                new_rail.voltage = bcs['voltage']
                bcs_transferred += 1

        self._rails = new_rails

        # Rebuild rail list UI
        self._rail_list.Clear()
        for rail in self._rails:
            v_str = _format_voltage(rail)
            label = f"{rail.net_name}  ({v_str}, {rail.n_zones}z/{rail.n_pads}p)"
            self._rail_list.Append(label)

        # Re-populate layer combo
        if self._board:
            self._layer_combo.Clear()
            for layer in self._board.copper_layers:
                self._layer_combo.Append(f"{layer.name} (id={layer.id})", layer.id)
            if self._board.copper_layers:
                self._layer_combo.SetSelection(0)

        # Log the changes
        self._log.AppendText("\n--- Update Rails ---\n")
        self._log.AppendText(f"Found {len(self._rails)} rail(s)\n")
        if added:
            self._log.AppendText(f"  Added: {', '.join(sorted(added))}\n")
        if removed:
            self._log.AppendText(f"  Removed: {', '.join(sorted(removed))}\n")
        if bcs_transferred:
            self._log.AppendText(f"  BCs preserved on {bcs_transferred} rail(s)\n")
        if not added and not removed:
            self._log.AppendText("  No changes detected\n")
        self._log.AppendText("\n")

        # Try to re-select the same rail if it still exists
        reselected = False
        if old_rail_name:
            for i, rail in enumerate(self._rails):
                if rail.net_name == old_rail_name:
                    self._rail_list.Select(i)
                    self._select_rail(rail)
                    reselected = True
                    break

        if not reselected:
            self._current_rail = None
            self._solver = None
            self._results = None
            self._thermal_results = None

        self._btn_update_rails.Enable()

        # Auto-rerun simulation if we had results and the rail still exists
        if (had_results and reselected and self._current_rail
                and (self._current_rail.sources or self._current_rail.loads)):
            self._log.AppendText("  Auto-rerunning simulation with updated board...\n")
            wx.CallAfter(self._trigger_rerun)

    def _trigger_rerun(self):
        """Trigger a solve with the current settings."""
        if self._current_rail and (self._current_rail.sources or self._current_rail.loads):
            class _FakeEvent:
                pass
            self._on_solve(_FakeEvent())

    def _on_select_rail(self, event):
        idx = self._rail_list.GetSelection()
        if idx < 0 or idx >= len(self._rails):
            return
        self._select_rail(self._rails[idx])

    def _select_rail(self, rail: PowerRail):
        self._current_rail = rail
        self._solver = None
        self._results = None
        self._btn_heatmap.Disable()
        self._btn_heatmap.SetValue(False)
        self._hm_mode.Disable()
        self._btn_grid.Disable()
        self._btn_grid.SetValue(False)
        self._btn_solve.Enable(len(rail.sources) > 0 or len(rail.loads) > 0)

        # Update rail voltage field
        self._rail_voltage_ctrl.SetValue(f"{rail.voltage:.4g}")

        # Pick first copper layer or existing
        layers = self._board.copper_layers if self._board else []
        if not layers:
            self._log.AppendText("No copper layers found.\n")
            return

        picked_layer = layers[0].id
        # Try to match the combo selection
        sel = self._layer_combo.GetCurrentSelection()
        if sel >= 0:
            picked_layer = self._layer_combo.GetClientData(sel)

        # Build canvas
        self._canvas_sizer.Clear(delete_windows=True)
        self._canvas = BoardCanvas(self._canvas_placeholder, self._board, on_bc_added=self._on_bc_added)
        self._canvas_sizer.Add(self._canvas, 1, wx.EXPAND)
        self._canvas_placeholder.Layout()

        self._canvas.load_rail(rail.net_name, picked_layer, rail.sources, rail.loads)
        self._canvas.set_mode(self._mode_radio.GetStringSelection().lower())

        self._refresh_bc_lists()

        info = (
            f"Zones: {rail.n_zones}\n"
            f"Tracks: {rail.n_tracks}\n"
            f"Pads: {rail.n_pads}\n"
        )
        self._rail_info.SetLabel(info)
        self._log.AppendText(f"\nSelected: {rail.net_name}\n")

    def _on_layer_change(self, event):
        sel = self._layer_combo.GetCurrentSelection()
        if sel < 0 or not self._canvas or not self._current_rail:
            return
        layer_id = self._layer_combo.GetClientData(sel)
        self._canvas.set_layer(layer_id)
        self._canvas.set_sources(self._current_rail.sources)
        self._canvas.set_loads(self._current_rail.loads)
        if self._btn_heatmap.GetValue() and self._results:
            self._show_heatmap_for_layer(layer_id)

    def _on_mode_change(self, event):
        mode = self._mode_radio.GetStringSelection().lower()
        if self._canvas:
            self._canvas.set_mode(mode)
        elif mode in ("source", "load"):
            # No canvas yet = no rail loaded; placement clicks would be
            # dead.  Tell the user the prerequisite instead.
            self._log.AppendText(
                "To place sources/loads: click 'Discover Rails', select a "
                "rail, then click the board.\n")

    def _on_thermal_toggle(self, event):
        """Update heatmap mode options when thermal coupling is toggled."""
        use_thermal = self._chk_thermal.GetValue()
        current_mode = self._current_heatmap_mode()

        # Rebuild the dropdown choices
        if use_thermal:
            choices = ["Voltage", "IR Drop", "Temperature", "Power Density"]
        else:
            choices = ["Voltage", "IR Drop", "Power Density"]

        self._hm_mode.Clear()
        for c in choices:
            self._hm_mode.Append(c)

        # If the current mode is no longer available, reset to Voltage
        if current_mode == 'temperature' and not use_thermal:
            self._hm_mode.SetSelection(0)
            # Hide heatmap if it was showing temperature data
            if self._btn_heatmap.GetValue():
                self._canvas.hide_heatmap()
                self._btn_heatmap.SetValue(False)
        else:
            # Try to re-select the same mode by label
            mode_label_map = {
                'absolute': 'Voltage',
                'drop': 'IR Drop',
                'temperature': 'Temperature',
                'power': 'Power Density',
            }
            label = mode_label_map.get(current_mode, 'Voltage')
            idx = self._hm_mode.FindString(label)
            if idx >= 0:
                self._hm_mode.SetSelection(idx)
            else:
                self._hm_mode.SetSelection(0)

        # Invalidate previous solve since thermal config changed
        had_results = self._results is not None
        self._results = None
        self._solver = None
        self._thermal_results = None
        self._btn_heatmap.Disable()
        self._btn_heatmap.SetValue(False)
        self._hm_mode.Disable()
        self._btn_grid.Disable()
        self._btn_grid.SetValue(False)

        # If we had results before, auto-rerun with the new thermal setting
        if had_results and self._current_rail and (self._current_rail.sources or self._current_rail.loads):
            self._log.AppendText("  Re-running simulation with updated thermal setting...\n")
            wx.CallAfter(self._trigger_rerun)

    def _on_apply_voltage(self, event):
        if not self._current_rail:
            return
        try:
            v = float(self._rail_voltage_ctrl.GetValue())
        except ValueError:
            wx.MessageBox("Enter a valid voltage", "Error", wx.OK | wx.ICON_ERROR)
            return
        self._current_rail.voltage = v
        self._log.AppendText(f"  Rail voltage set to {v}V\n")
        # Refresh rail list labels
        self._refresh_rail_list()

    def _on_bc_added(self, bc, is_source: bool):
        if not self._current_rail:
            return
        if is_source:
            self._current_rail.sources.append(bc)
            self._log.AppendText(f"  +Source: pad {bc.pad_number} @ {bc.voltage}V\n")
        else:
            self._current_rail.loads.append(bc)
            self._log.AppendText(f"  +Load: pad {bc.pad_number} @ {bc.current_a}A\n")
        self._refresh_bc_lists()
        self._btn_solve.Enable(len(self._current_rail.sources) > 0 or
                                len(self._current_rail.loads) > 0)
        self._solver = None
        self._results = None
        self._btn_heatmap.Disable()
        self._btn_heatmap.SetValue(False)
        self._hm_mode.Disable()
        self._btn_grid.Disable()
        self._btn_grid.SetValue(False)

    def _on_delete_source(self, event):
        if not self._current_rail:
            return
        idx = self._src_list.GetSelection()
        if idx < 0 or idx >= len(self._current_rail.sources):
            return
        removed = self._current_rail.sources.pop(idx)
        self._canvas.set_sources(self._current_rail.sources)
        self._refresh_bc_lists()
        self._log.AppendText(f"  Removed source: pad {removed.pad_number}\n")
        self._solver = None
        self._results = None
        self._btn_heatmap.Disable()
        self._btn_heatmap.SetValue(False)
        self._hm_mode.Disable()
        self._btn_grid.Disable()
        self._btn_grid.SetValue(False)
        self._btn_solve.Enable(len(self._current_rail.sources) > 0 or
                                len(self._current_rail.loads) > 0)

    def _on_delete_load(self, event):
        if not self._current_rail:
            return
        idx = self._load_list.GetSelection()
        if idx < 0 or idx >= len(self._current_rail.loads):
            return
        removed = self._current_rail.loads.pop(idx)
        self._canvas.set_loads(self._current_rail.loads)
        self._refresh_bc_lists()
        self._log.AppendText(f"  Removed load: pad {removed.pad_number}\n")
        self._solver = None
        self._results = None
        self._btn_heatmap.Disable()
        self._btn_heatmap.SetValue(False)
        self._hm_mode.Disable()
        self._btn_grid.Disable()
        self._btn_grid.SetValue(False)
        self._btn_solve.Enable(len(self._current_rail.sources) > 0 or
                                len(self._current_rail.loads) > 0)

    def _on_reset_bcs(self, event):
        if not self._current_rail:
            return
        self._current_rail.sources.clear()
        self._current_rail.loads.clear()
        self._canvas.set_sources([])
        self._canvas.set_loads([])
        self._refresh_bc_lists()
        self._solver = None
        self._results = None
        self._btn_heatmap.Disable()
        self._btn_heatmap.SetValue(False)
        self._hm_mode.Disable()
        self._btn_grid.Disable()
        self._btn_grid.SetValue(False)
        self._btn_solve.Disable()
        self._log.AppendText("  All BCs cleared.\n")

    def _on_solve(self, event):
        if not self._current_rail or not self._plugin:
            return
        # Reload the board from KiCad on a worker thread: synchronous IPC on
        # the UI thread would starve the in-process API server's dispatch loop.
        def _worker():
            self._plugin.load_board()

            def _done():
                self._board = self._plugin.board
                if not self._board:
                    return
                self._solve_with_board()

            wx.CallAfter(_done)

        threading.Thread(target=_worker, daemon=True, name="simsuite-solve-reload").start()

    def _solve_with_board(self):
        rail = self._current_rail
        board = self._board
        if rail is None or board is None:
            return
        if not rail.sources and not rail.loads:
            wx.MessageBox("Add at least one source or load.", "No BCs", wx.OK | wx.ICON_WARNING)
            return

        use_thermal = self._chk_thermal.GetValue()
        self._log.AppendText(
            f"\nSolving {rail.net_name}"
            f"{' (electro-thermal)' if use_thermal else ''}...\n"
        )

        try:
            raw_cell = self._cell_size_ctrl.GetValue()
            cell_size = float(raw_cell)
            if cell_size != cell_size or cell_size <= 0:  # NaN or non-positive
                raise ValueError
            cell_size = max(0.1, cell_size)
        except ValueError:
            self._log.AppendText(f"  Invalid cell size '{raw_cell}', using 1.0 mm\n")
            cell_size = 1.0
            self._cell_size_ctrl.SetValue("1.0")

        try:
            rail_v_str = self._rail_voltage_ctrl.GetValue()
            rail_v = float(rail_v_str)
            if rail_v != rail_v or abs(rail_v) > 1e6:  # NaN or absurd
                raise ValueError
        except ValueError:
            self._log.AppendText(f"  Invalid rail voltage '{rail_v_str}', using 3.3V\n")
            rail_v = 3.3
            self._rail_voltage_ctrl.SetValue("3.3")

        vs = [(s.x_mm, s.y_mm, s.voltage) for s in rail.sources] if rail.sources else None
        cl = [(l.x_mm, l.y_mm, l.current_a) for l in rail.loads] if rail.loads else None
        gn = None
        if rail_v == 0.0:
            rail_v = 3.3

        # Disable solve button while running
        self._btn_solve.Disable()
        self._btn_solve.SetLabel("Solving...")
        self._log.AppendText("  Starting solve...\n")

        net_extractor = NetExtractor(board)

        def _on_progress(msg):
            wx.CallAfter(_safe_log, self._log, f"  {msg}\n")

        def _on_complete(info):
            if info['success']:
                self._thermal_results = info.get('thermal_results')
                self._solver = info['solver']
                self._results = info['results']
                wx.CallAfter(self._finish_solve, rail)
            else:
                wx.CallAfter(_safe_log, self._log, f"  ERROR: {info['error']}\n")
                wx.CallAfter(self._btn_solve.Enable)
                wx.CallAfter(self._btn_solve.SetLabel, "Solve")

        if use_thermal:
            # Thermal solve is iterative (Picard). Run in background thread
            # to avoid freezing the UI, just like the non-thermal solve.
            try:
                ambient = float(self._ambient_ctrl.GetValue())
            except ValueError:
                ambient = 25.0
            try:
                h_conv = float(self._h_conv_ctrl.GetValue())
            except ValueError:
                h_conv = 10.0
            try:
                max_iter = max(1, int(self._thermal_iter_ctrl.GetValue()))
            except ValueError:
                max_iter = 10

            def _thermal_worker():
                try:
                    import traceback as _tb
                    result = self._solve_thermal(
                        net_extractor, rail, vs, cl, gn, rail_v, cell_size,
                        ambient, h_conv, max_iter,
                    )
                    _on_complete({
                        'success': True,
                        'thermal_results': result,
                        'solver': getattr(result, '_solver', None),
                        'results': result.pi_results,
                    })
                except Exception as e:
                    import traceback as _tb
                    _on_complete({'success': False, 'error': str(e) + '\n' + _tb.format_exc()})

            t = threading.Thread(target=_thermal_worker, daemon=True)
            t.start()

        else:
            # Standard (non-thermal) solve — run in background thread
            PISolver.solve_threaded(
                board=board,
                net_extractor=net_extractor,
                net_name=rail.net_name,
                voltage_sources=vs,
                current_loads=cl,
                ground_nodes=gn,
                voltage=rail_v,
                cell_size_mm=cell_size,
                on_progress=_on_progress,
                on_complete=_on_complete,
            )

    def _finish_solve(self, rail):
        """Called when a solve completes (sync or async) to update UI."""
        results = self._results
        _safe_log(self._log,
            f"  Nodes: {results.n_nodes}\n"
            f"  Vmin: {results.v_min*1e3:.1f} mV\n"
            f"  Vmax: {results.v_max*1e3:.1f} mV\n"
            f"  IR drop: {results.ir_drop_max*1e3:.1f} mV\n"
            f"  Total current: {results.i_total*1e3:.1f} mA\n"
            f"  KCL error: {results.kcl_error*1e3:.3f} mA\n"
            f"  Solver: {results.solver_method}\n"
            f"  Converged: {results.converged}\n"
        )

        # Update dropdown choices based on available data
        if self._thermal_results is not None and self._thermal_results.temperature_grid:
            hm_choices = ["Voltage", "IR Drop", "Temperature", "Power Density"]
        else:
            hm_choices = ["Voltage", "IR Drop", "Power Density"]
        self._hm_mode.Clear()
        for c in hm_choices:
            self._hm_mode.Append(c)
        # Always select "Voltage" (first item) as the default after a solve
        self._hm_mode.SetSelection(0)

        if self._thermal_results is not None:
            tr = self._thermal_results
            _safe_log(self._log,
                f"  --- Thermal ---\n"
                f"  T_max: {tr.t_max:.1f} °C\n"
                f"  T_min: {tr.t_min:.1f} °C\n"
                f"  ΔT_max: {tr.delta_t_max:.1f} °C\n"
                f"  Iterations: {tr.n_iterations}\n"
                f"  Converged: {tr.converged}\n"
            )
            # Auto-switch heatmap to temperature mode for thermal solves
            self._hm_mode.SetSelection(2)  # "Temperature"

        self._btn_heatmap.Enable()
        self._hm_mode.Enable()
        self._btn_grid.Enable()
        self._btn_grid.SetValue(False)
        self._btn_solve.Enable()
        self._btn_solve.SetLabel("Solve")

        # Auto-show heatmap if we have results
        if results:
            mode = self._current_heatmap_mode()
            layer_id = None
            if mode == 'temperature' and self._thermal_results and self._thermal_results.temperature_grid:
                layer_id = next(iter(self._thermal_results.temperature_grid), None)
            if layer_id is None and results.voltage_grid:
                layer_id = next(iter(results.voltage_grid), None)
            if layer_id is not None:
                self._btn_heatmap.SetValue(True)
                self._show_heatmap_for_layer(layer_id)

    def _solve_thermal(
        self, net_extractor, rail, vs, cl, gn, rail_v, cell_size,
        ambient=25.0, h_conv=10.0, max_iter=10,
    ) -> ThermalResults:
        """Run coupled electro-thermal solve."""
        thermal_solver = PIThermalSolver(
            self._board, net_extractor,
            ambient_c=ambient, h_convection=h_conv,
        )
        return thermal_solver.solve_coupled(
            net_name=rail.net_name,
            voltage_sources=vs, current_loads=cl,
            ground_nodes=gn, voltage=rail_v,
            cell_size_mm=cell_size, max_iter=max_iter,
        )

    def _current_heatmap_mode(self) -> str:
        """Get the current heatmap mode from the dropdown selection."""
        idx = self._hm_mode.GetSelection()
        if idx < 0:
            return 'absolute'
        label = self._hm_mode.GetString(idx)
        # Map dropdown labels to internal mode strings
        label_map = {
            'Voltage': 'absolute',
            'IR Drop': 'drop',
            'Temperature': 'temperature',
            'Power Density': 'power',
        }
        return label_map.get(label, 'absolute')

    def _show_heatmap_for_layer(self, layer_id: int):
        if not self._results or not self._solver or not self._solver.mesh:
            return
        mode = self._current_heatmap_mode()
        mesh = self._solver.mesh

        if mode == 'temperature':
            tgrid = None
            if self._thermal_results and self._thermal_results.temperature_grid:
                tgrid = self._thermal_results.temperature_grid.get(layer_id)
            if tgrid is None:
                self._log.AppendText(f"  No thermal data for layer {layer_id}. Run with Thermal Coupling enabled.\n")
                return
            self._canvas.show_thermal_heatmap(tgrid, mesh)
            self._log.AppendText(f"  Temperature heatmap shown for layer {layer_id}.\n")
        elif mode == 'power':
            pgrid = self._results.power_dissipation.get(layer_id)
            if pgrid is None:
                self._log.AppendText(f"  No power data for layer {layer_id}.\n")
                return
            self._canvas.show_power_heatmap(pgrid, mesh)
            self._log.AppendText(f"  Power density heatmap shown for layer {layer_id}.\n")
        else:
            # Voltage or IR Drop mode
            vgrid = self._results.voltage_grid.get(layer_id)
            if vgrid is None:
                self._log.AppendText(f"  No voltage data for layer {layer_id}.\n")
                return
            self._canvas.show_heatmap(vgrid, mesh, mode=mode, v_max=self._results.v_max)
            self._log.AppendText(f"  Heatmap shown for layer {layer_id} ({mode} mode).\n")

    def _on_toggle_heatmap(self, event):
        if not self._results or not self._solver or not self._canvas:
            return
        if self._btn_heatmap.GetValue():
            # Determine which data to show based on current mode
            mode = self._current_heatmap_mode()
            sel = self._layer_combo.GetCurrentSelection()
            layer_id = (self._layer_combo.GetClientData(sel)
                        if sel >= 0 else None)
            if layer_id is None:
                # Pick first available layer from whatever data we have
                if mode == 'temperature' and self._thermal_results:
                    layer_id = next(iter(self._thermal_results.temperature_grid), None)
                if layer_id is None:
                    layer_id = next(iter(self._results.voltage_grid), None)
            if layer_id is None:
                self._log.AppendText("  No data to display.\n")
                self._btn_heatmap.SetValue(False)
                return
            self._show_heatmap_for_layer(layer_id)
        else:
            self._canvas.hide_heatmap()
            self._log.AppendText("  Heatmap hidden.\n")

    def _on_heatmap_mode(self, event):
        if self._btn_heatmap.GetValue() and self._results:
            mode = self._current_heatmap_mode()
            sel = self._layer_combo.GetCurrentSelection()
            layer_id = (self._layer_combo.GetClientData(sel)
                        if sel >= 0 else None)
            if layer_id is None:
                if mode == 'temperature' and self._thermal_results:
                    layer_id = next(iter(self._thermal_results.temperature_grid), None)
                if layer_id is None:
                    layer_id = next(iter(self._results.voltage_grid), None)
            if layer_id is not None:
                self._show_heatmap_for_layer(layer_id)

    def _on_toggle_grid(self, event):
        if not self._solver or not self._solver.mesh or not self._canvas:
            return
        if self._btn_grid.GetValue():
            self._canvas.show_grid(self._solver.mesh, every_n=5)
            self._log.AppendText("  Mesh grid overlay shown.\n")
        else:
            self._canvas.hide_grid()
            self._log.AppendText("  Mesh grid hidden.\n")

    # -- Helpers --

    def _refresh_bc_lists(self):
        self._src_list.Clear()
        for s in (self._current_rail.sources if self._current_rail else []):
            self._src_list.Append(f"Pad {s.pad_number}: {s.voltage:.4g}V")
        self._load_list.Clear()
        for l in (self._current_rail.loads if self._current_rail else []):
            self._load_list.Append(f"Pad {l.pad_number}: {l.current_a:.4g}A")
        # Force visual refresh on GTK
        self._src_list.Refresh()
        self._load_list.Refresh()

    def _refresh_rail_list(self):
        for i, rail in enumerate(self._rails):
            v_str = _format_voltage(rail)
            self._rail_list.SetString(i, f"{rail.net_name}  ({v_str}, {rail.n_zones}z/{rail.n_pads}p)")

    def on_board_changed(self):
        self._board = None
        self._rails = []
        self._current_rail = None
        self._solver = None
        self._results = None
        self._canvas = None
        self._canvas_sizer.Clear(delete_windows=True)
        self._rail_list.Clear()
        self._layer_combo.Clear()
        self._src_list.Clear()
        self._load_list.Clear()
        self._rail_info.SetLabel("")
        self._btn_solve.Disable()
        self._btn_heatmap.Disable()
        self._hm_mode.Disable()
        self._log.AppendText("\nBoard changed — re-scanning...\n")
        board_data = getattr(self._plugin, 'board', None)
        if board_data:
            # Re-run the FULL auto-init (discover + auto-select).  A bare
            # _do_discover here would clear the rail selection and destroy
            # the canvas that _auto_init had just built, leaving the panel
            # with rails listed but nothing selected after a board change.
            wx.CallAfter(self._auto_init)
