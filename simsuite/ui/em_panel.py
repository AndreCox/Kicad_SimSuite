import os
from pathlib import Path

import wx
import numpy as np

from simsuite.em import EMFieldVisualizer, HDF5FieldReader, plot_field_slice


HDF5_WILDCARD = "HDF5 Field Files (*.h5)|*.h5|VTK Field Files (*.vtr)|*.vtr|All Files (*.*)|*.*"


class FieldSliceCanvas(wx.Panel):
    def __init__(self, parent):
        super().__init__(parent)
        from matplotlib.backends.backend_wxagg import FigureCanvasWxAgg
        from matplotlib.figure import Figure
        self._fig = Figure(figsize=(7, 5), dpi=100)
        self._axes = self._fig.subplots()
        self._canvas = FigureCanvasWxAgg(self, -1, self._fig)
        sizer = wx.BoxSizer(wx.VERTICAL)
        sizer.Add(self._canvas, 1, wx.EXPAND)
        self.SetSizer(sizer)

    def clear(self):
        self._axes.clear()
        self._fig.tight_layout()
        self._canvas.draw_idle()

    def plot(self, field, axis='z', position=None, component='mag', cmap='viridis'):
        self._axes.clear()
        plot_field_slice(field, axis=axis, position=position,
                         component=component, ax=self._axes, cmap=cmap)
        self._fig.tight_layout()
        self._canvas.draw_idle()


class EMPanel(wx.Panel):
    def __init__(self, parent, plugin):
        super().__init__(parent)
        self._plugin = plugin
        self._visualizer = EMFieldVisualizer()
        self._si_sim_path: str | None = None

        vbox = wx.BoxSizer(wx.VERTICAL)

        toolbar = wx.BoxSizer(wx.HORIZONTAL)

        self._btn_open = wx.Button(self, label="Open Field Dump")
        self._btn_open.Bind(wx.EVT_BUTTON, self._on_open)
        toolbar.Add(self._btn_open, 0, wx.RIGHT, 5)

        self._btn_load_si = wx.Button(self, label="Load from SI Sim")
        self._btn_load_si.Bind(wx.EVT_BUTTON, self._on_load_si)
        toolbar.Add(self._btn_load_si, 0, wx.RIGHT, 5)

        self._st_field = wx.StaticText(self, label="No field loaded")
        toolbar.Add(self._st_field, 1, wx.ALIGN_CENTER_VERTICAL | wx.LEFT, 10)

        vbox.Add(toolbar, 0, wx.ALL | wx.EXPAND, 8)

        controls = wx.BoxSizer(wx.HORIZONTAL)

        controls.Add(wx.StaticText(self, label="Slice axis:"), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 4)
        self._choice_axis = wx.Choice(self, choices=['z', 'y', 'x'])
        self._choice_axis.SetSelection(0)
        self._choice_axis.Bind(wx.EVT_CHOICE, self._on_redraw)
        controls.Add(self._choice_axis, 0, wx.RIGHT, 12)

        controls.Add(wx.StaticText(self, label="Position:"), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 4)
        self._slider_pos = wx.Slider(self, value=50, minValue=0, maxValue=100,
                                     style=wx.SL_HORIZONTAL | wx.SL_LABELS)
        self._slider_pos.SetMinSize((200, -1))
        self._slider_pos.Bind(wx.EVT_SLIDER, self._on_redraw)
        controls.Add(self._slider_pos, 0, wx.RIGHT, 12)

        controls.Add(wx.StaticText(self, label="Component:"), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 4)
        self._choice_comp = wx.Choice(self, choices=['Magnitude', 'Ex', 'Ey', 'Ez'])
        self._choice_comp.SetSelection(0)
        self._choice_comp.Bind(wx.EVT_CHOICE, self._on_redraw)
        controls.Add(self._choice_comp, 0, wx.RIGHT, 12)

        self._st_pos_val = wx.StaticText(self, label="--")
        controls.Add(self._st_pos_val, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 12)

        self._cb_timestep = wx.Choice(self, choices=[])
        self._cb_timestep.Bind(wx.EVT_CHOICE, self._on_timestep_change)
        controls.Add(wx.StaticText(self, label="Timestep:"), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 4)
        controls.Add(self._cb_timestep, 0, wx.RIGHT, 5)

        vbox.Add(controls, 0, wx.ALL | wx.EXPAND, 4)

        self._canvas = FieldSliceCanvas(self)
        vbox.Add(self._canvas, 1, wx.ALL | wx.EXPAND, 8)

        self.SetSizer(vbox)

        self._cmap = 'viridis'
        self._enable_controls(False)

    def _enable_controls(self, enabled: bool):
        for c in [self._choice_axis, self._slider_pos, self._choice_comp,
                  self._cb_timestep, self._canvas]:
            c.Enable(enabled)

    def _update_slider_range(self):
        f = self._visualizer.field
        if f is None:
            return
        axis = self._choice_axis.GetStringSelection()
        coord = {'x': f.mesh_x, 'y': f.mesh_y, 'z': f.mesh_z}[axis]
        if len(coord) < 2:
            return
        lo, hi = float(coord[0]), float(coord[-1])
        self._slider_pos.SetRange(0, max(1, len(coord) - 1))
        self._slider_pos.SetValue(len(coord) // 2)

    def _update_timestep_choice(self):
        n = self._visualizer.timestep_count
        self._cb_timestep.Clear()
        if n <= 1:
            self._cb_timestep.Append("Single")
            self._cb_timestep.SetSelection(0)
            self._cb_timestep.Enable(False)
        else:
            for i in range(n):
                self._cb_timestep.Append(f"t={i}")
            self._cb_timestep.SetSelection(0)
            self._cb_timestep.Enable(True)

    def _component_key(self) -> str | int:
        sel = self._choice_comp.GetSelection()
        if sel == 0:
            return 'mag'
        return sel - 1

    def _on_redraw(self, event=None):
        f = self._visualizer.field
        if f is None:
            return
        axis = self._choice_axis.GetStringSelection()
        coord = {'x': f.mesh_x, 'y': f.mesh_y, 'z': f.mesh_z}[axis]
        idx = min(self._slider_pos.GetValue(), len(coord) - 1)
        position = float(coord[idx])
        self._st_pos_val.SetLabel(f"{position:.3f} mm")
        cmap = self._cmap
        self._canvas.plot(f, axis=axis, position=position,
                          component=self._component_key(), cmap=cmap)

    def _on_timestep_change(self, event):
        idx = self._cb_timestep.GetSelection()
        self._visualizer.select_timestep(idx)
        self._on_redraw()

    def _on_open(self, event):
        with wx.FileDialog(self, "Open EM Field Dump",
                           wildcard=HDF5_WILDCARD,
                           style=wx.FD_OPEN | wx.FD_FILE_MUST_EXIST) as dlg:
            if dlg.ShowModal() != wx.ID_OK:
                return
            path = dlg.GetPath()
        self._load_file(path)

    def _load_file(self, path: str):
        try:
            ext = Path(path).suffix.lower()
            if ext == '.h5':
                self._visualizer.load_hdf5(path)
            elif ext == '.vtr':
                self._visualizer.load_vtk(path)
            else:
                self._visualizer.load_hdf5(path)
            f = self._visualizer.field
            label = f"{f.dump_type_name}-field | {f.dims[0]}×{f.dims[1]}×{f.dims[2]} | {self._visualizer.timestep_count} timesteps"
            self._st_field.SetLabel(label)
            comp_choices = ['Magnitude'] + list(f.component_names)
            self._choice_comp.Set(comp_choices)
            self._choice_comp.SetSelection(0)
            self._enable_controls(True)
            self._update_slider_range()
            self._update_timestep_choice()
            self._on_redraw()
        except Exception as e:
            wx.MessageBox(f"Failed to load field file:\n{e}", "Error",
                          wx.OK | wx.ICON_ERROR)

    def _on_load_si(self, event):
        sim_path = getattr(self._plugin, '_si_sim_path', None)
        if sim_path and os.path.isdir(sim_path):
            candidates = list(Path(sim_path).glob('*.h5'))
            if candidates:
                self._load_file(str(candidates[0]))
                return
        wx.MessageBox(
            "No SI simulation results found.\n"
            "Run a Signal Integrity simulation first, then load its field dumps.\n"
            "Or use 'Open Field Dump' to open an existing file.",
            "No SI Data", wx.OK | wx.ICON_INFORMATION)

    def on_board_changed(self):
        pass
