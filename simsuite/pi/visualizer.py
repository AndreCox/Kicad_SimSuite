from __future__ import annotations

import matplotlib
matplotlib.use('WXAgg')

import matplotlib.pyplot as plt
from matplotlib.backends.backend_wxagg import FigureCanvasWxAgg
from matplotlib.figure import Figure
import wx
import numpy as np

from .solver import PISolver


class PIVisualizer:
    def __init__(self, solver: PISolver):
        self._solver = solver
        self._results = solver.results

    def show_heatmap(self):
        if not self._results or not self._results.voltage_grid:
            raise RuntimeError("No results to visualize")

        layer_id = next(iter(self._results.voltage_grid))
        vgrid = self._results.voltage_grid[layer_id]

        fig = Figure(figsize=(8, 6))
        ax = fig.add_subplot(111)

        mask = ~np.isnan(vgrid)
        if not mask.any():
            return

        vmin = np.nanmin(vgrid)
        vmax = np.nanmax(vgrid)
        if vmin == vmax:
            vmin -= 0.01

        nan_mask = np.isnan(vgrid)
        
        # Create output array pre-filled with white
        rgba = np.ones((*vgrid.shape, 4), dtype=np.float32)
        rgba[:, :] = [1.0, 1.0, 1.0, 1.0]  # White background
        
        # Apply colormap ONLY to valid cells
        if (~nan_mask).any():
            cmap_obj = plt.get_cmap('jet')
            norm = plt.Normalize(vmin=vmin, vmax=vmax)
            
            # Normalize and colormap only valid data
            valid_normalized = norm(vgrid[~nan_mask])
            valid_rgba = cmap_obj(valid_normalized)
            
            # Place colored cells into output array
            rgba[~nan_mask] = valid_rgba
        
        # Transpose spatial dimensions but keep RGBA channel at end: (ny, nx, 4)
        display_rgba = rgba.transpose(1, 0, 2)

        im = ax.imshow(
            display_rgba,
            origin='lower',
            aspect='equal',
            interpolation='nearest',
        )

        ax.set_title(f"DC Voltage Drop — Layer {layer_id}")
        ax.set_xlabel("X (cells)")
        ax.set_ylabel("Y (cells)")

        cbar = fig.colorbar(im, ax=ax, label="Voltage (V)")

        frame = wx.Frame(
            None,
            title=f"KiCad SimSuite — IR Drop Heatmap (Layer {layer_id})",
            size=(700, 550),
        )
        canvas = FigureCanvasWxAgg(frame, -1, fig)
        frame.Show()

    def show_current_density(self):
        if not self._results or self._results.current_density is None:
            return

        jgrid = self._results.current_density
        fig = Figure(figsize=(8, 6))
        ax = fig.add_subplot(111)

        mask = jgrid > 0
        if not mask.any():
            return

        jmax = jgrid.max()
        if jmax == 0:
            jmax = 1

        nan_mask = np.isnan(jgrid)
        
        # Create output array pre-filled with white
        rgba = np.ones((*jgrid.shape, 4), dtype=np.float32)
        rgba[:, :] = [1.0, 1.0, 1.0, 1.0]  # White background
        
        # Apply colormap ONLY to valid cells
        if (~nan_mask).any():
            cmap_obj = plt.get_cmap('hot')
            norm = plt.Normalize(vmin=0, vmax=jmax)
            
            # Normalize and colormap only valid data
            valid_normalized = norm(jgrid[~nan_mask])
            valid_rgba = cmap_obj(valid_normalized)
            
            # Place colored cells into output array
            rgba[~nan_mask] = valid_rgba
        
        # Transpose spatial dimensions but keep RGBA channel at end: (ny, nx, 4)
        display_rgba = rgba.transpose(1, 0, 2)

        im = ax.imshow(
            display_rgba,
            origin='lower',
            aspect='equal',
            interpolation='nearest',
        )

        ax.set_title("Current Density")
        ax.set_xlabel("X (cells)")
        ax.set_ylabel("Y (cells)")
        fig.colorbar(im, ax=ax, label="Current Density (A/m²)")

        frame = wx.Frame(
            None,
            title="KiCad SimSuite — Current Density",
            size=(700, 550),
        )
        canvas = FigureCanvasWxAgg(frame, -1, fig)
        frame.Show()
