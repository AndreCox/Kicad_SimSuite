from __future__ import annotations

import contextlib

import matplotlib

matplotlib.use('WXAgg')

import matplotlib.pyplot as plt
import numpy as np
import wx

try:
    from matplotlib.backends.backend_wxagg import FigureCanvasWxAgg
except ModuleNotFoundError as exc:
    raise ImportError(
        f"{exc} — the matplotlib this process resolved "
        f"({matplotlib.__file__}) lacks the wx backend.  Distro RPMs "
        "(e.g. Fedora's python3-matplotlib) ship without it; SimSuite's "
        "dependency check installs a complete matplotlib into its cache "
        "on first run.  If this persists, delete the SimSuite deps cache "
        "and restart KiCad."
    ) from exc
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.patches import Polygon as MplPolygon
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.ndimage import zoom as ndzoom

from simsuite.core.board import NM_TO_MM, BoardData
from simsuite.pi.mesher import PIMesher
from simsuite.pi.power_tree import LoadAssignment, SourceAssignment
from simsuite.ui.dialogs.value_prompt import ValuePromptDialog


class BoardCanvas(wx.Panel):
    def __init__(self, parent, board: BoardData, on_bc_added=None, snap_radius_mm: float = 5.0):
        super().__init__(parent)
        self._board = board
        self._mode = 'view'
        self._snap_radius_mm = snap_radius_mm
        self._net_name: str | None = None
        self._layer_id: int | None = None
        self._sources: list[SourceAssignment] = []
        self._loads: list[LoadAssignment] = []
        self._mesh: PIMesher | None = None
        self._on_bc_added = on_bc_added

        self._heatmap_artist = None
        self._colorbar = None
        self._bg_patches: list = []
        self._net_patches: list = []
        self._marker_artists: list = []
        self._track_patches: list = []
        self._hover_annotation = None
        self._hint_annotation = None
        self._grid_artists: list = []
        self._copper_hidden: bool = False

        # Pan state
        self._panning = False
        self._pan_start = None
        self._pan_xlim = None
        self._pan_ylim = None
        self._saved_xlim = None
        self._saved_ylim = None

        dpi = wx.ScreenDC().GetPPI().x if wx.ScreenDC().IsOk() else 120
        self._fig = Figure(figsize=(8, 6), dpi=dpi)
        self._ax = self._fig.add_subplot(111)
        self._canvas = FigureCanvasWxAgg(self, -1, self._fig)
        self.Bind(wx.EVT_SIZE, self._on_panel_resize)

        sizer = wx.BoxSizer(wx.VERTICAL)
        sizer.Add(self._canvas, 1, wx.EXPAND)
        self.SetSizer(sizer)

        self._canvas.mpl_connect('button_press_event', self._on_mouse_down)
        self._canvas.mpl_connect('button_release_event', self._on_mouse_up)
        self._canvas.mpl_connect('motion_notify_event', self._on_mouse_move)
        self._canvas.mpl_connect('scroll_event', self._on_scroll)

        self._ax.set_aspect('equal')
        self._ax.autoscale(enable=False)
        self._fig.subplots_adjust(left=0.05, right=0.95, bottom=0.05, top=0.95)

    def _set_inverted_ylim(self, min_y, max_y):
        """Set Y-axis limits with inverted display (max at top, min at bottom).
        This mimics KiCad's PCB editor where Y increases downward on screen."""
        # Use set_ylim with inverted order — this is idempotent (not a toggle)
        self._ax.set_ylim(max_y, min_y)

    # -- Public API --

    def set_mode(self, mode: str):
        self._mode = mode
        if self._net_name:
            self._redraw()

    def redraw(self):
        self._redraw()

    def _on_panel_resize(self, event):
        event.Skip()
        self._canvas.draw_idle()

    def load_rail(self, net_name: str, layer_id: int,
                  sources: list[SourceAssignment] | None = None,
                  loads: list[LoadAssignment] | None = None):
        self._net_name = net_name
        self._layer_id = layer_id
        self._sources = list(sources) if sources else []
        self._loads = list(loads) if loads else []
        self._mesh = None
        self._destroy_heatmap()
        self._redraw()

    def set_layer(self, layer_id: int):
        if layer_id != self._layer_id:
            self._layer_id = layer_id
            if self._net_name:
                self._destroy_heatmap()
                self._redraw()

    def set_sources(self, sources: list[SourceAssignment]):
        self._sources = list(sources)
        self._redraw_markers()

    def set_loads(self, loads: list[LoadAssignment]):
        self._loads = list(loads)
        self._redraw_markers()

    def get_sources(self) -> list[SourceAssignment]:
        return list(self._sources)

    def get_loads(self) -> list[LoadAssignment]:
        return list(self._loads)

    def _hide_copper_visuals(self):
        for p in self._net_patches + self._track_patches:
            p.set_visible(False)
        self._copper_hidden = True

    def _show_copper_visuals(self):
        for p in self._net_patches + self._track_patches:
            p.set_visible(True)
        self._copper_hidden = False

    def show_heatmap(self, voltage_grid: np.ndarray, mesh: PIMesher,
                     upsample_target: int = 800, mode: str = 'absolute',
                     cmap: str = 'turbo', cbar_label: str | None = None,
                     v_max: float | None = None):
        self._mesh = mesh

        raw = voltage_grid
        if np.isnan(raw).all():
            self.hide_heatmap()
            return

        vmax_raw = v_max if v_max is not None else float(np.nanmax(raw))
        if mode == 'drop':
            display = np.where(np.isnan(raw), np.nan, vmax_raw - raw)
            # Prevent tiny numerical overshoots from going negative
            display = np.where(np.isnan(display), np.nan, np.maximum(0.0, display))
            _cbar_label = cbar_label or 'Drop (V)'
            non_neg = True
        else:
            display = raw
            _cbar_label = cbar_label or 'Voltage (V)'
            non_neg = (mode in ('temperature', 'power'))

        vgrid, extent, vmin, vmax, alpha_mask = self._prepare_grid(display, mesh, upsample_target, non_negative=non_neg)
        if vmin is None:
            return

        # CRITICAL: The colormap converts NaN to black by default, so we must prevent
        # NaN from ever reaching the colormap. Instead, we:
        # 1. Create output RGBA array filled with white
        # 2. Apply colormap ONLY to valid (non-NaN) cells
        # 3. Use the alpha_mask if available to provide anti-aliased edges

        nan_mask = np.isnan(vgrid)

        # Create output array pre-filled with white
        rgba = np.ones((*vgrid.shape, 4), dtype=np.float32)
        rgba[:, :] = [1.0, 1.0, 1.0, 1.0]  # White background

        # Apply colormap ONLY to valid cells
        if (~nan_mask).any():
            cmap_obj = plt.get_cmap(cmap)
            norm = plt.Normalize(vmin=vmin, vmax=vmax)

            # Normalize and colormap all data (including masked ones to avoid gaps)
            # but we'll use the mask to blend them.
            v_filled = np.nan_to_num(vgrid, nan=vmin)
            normalized = norm(v_filled)
            all_rgba = cmap_obj(normalized)

            if alpha_mask is not None:
                # Blend the heatmap color with the white background using the alpha_mask
                # for smooth, anti-aliased "anti-jaggie" edges.
                # result = color * alpha + white * (1 - alpha)
                for c in range(3): # R, G, B
                    rgba[:, :, c] = all_rgba[:, :, c] * alpha_mask + 1.0 * (1.0 - alpha_mask)
            else:
                # Fallback to hard masking
                rgba[~nan_mask] = all_rgba[~nan_mask]

        # Transpose spatial dimensions but keep RGBA channel at end: (ny, nx, 4)
        display_rgba = rgba.transpose(1, 0, 2)

        if self._heatmap_artist is None or not self._heatmap_artist.axes:
            self._destroy_heatmap()
            self._heatmap_artist = self._ax.imshow(
                display_rgba, origin='lower', extent=extent,
                interpolation='bilinear', rasterized=True,
            )
        else:
            self._heatmap_artist.set_data(display_rgba)
            self._heatmap_artist.set_extent(extent)
            self._heatmap_artist.set_visible(True)

        # Create a ScalarMappable for the colorbar since imshow with RGBA data
        # doesn't provide the necessary normalization info to plt.colorbar
        from matplotlib.cm import ScalarMappable
        mappable = ScalarMappable(norm=norm, cmap=cmap_obj)
        mappable.set_array([]) # Required for colorbar

        # Use a dedicated colorbar axis so the main axes never shrinks
        if self._colorbar is not None:
            with contextlib.suppress(Exception):
                self._colorbar.ax.remove()
            self._colorbar = None
        divider = make_axes_locatable(self._ax)
        cax = divider.append_axes("right", size="5%", pad=0.05)
        self._colorbar = self._fig.colorbar(
            mappable, cax=cax, label=_cbar_label,
        )
        try:
            self._colorbar.formatter.set_useOffset(False)
            self._colorbar.formatter.set_scientific(False)
            self._colorbar.update_ticks()
        except Exception:
            pass

        self._hide_copper_visuals()
        self._canvas.draw_idle()

    def show_thermal_heatmap(self, temp_grid: np.ndarray, mesh: PIMesher,
                             upsample_target: int = 800):
        """Display a temperature distribution heatmap using a thermal colormap."""
        self.show_heatmap(
            temp_grid, mesh,
            upsample_target=upsample_target,
            mode='absolute',
            cmap='inferno',
            cbar_label='Temperature (°C)',
        )

    def show_power_heatmap(self, power_grid: np.ndarray, mesh: PIMesher,
                           upsample_target: int = 800):
        """Display a power dissipation density heatmap."""
        self.show_heatmap(
            power_grid, mesh,
            upsample_target=upsample_target,
            mode='absolute',
            cmap='hot',
            cbar_label='Power Density (W/m²)',
        )

    def hide_heatmap(self):
        if self._heatmap_artist is not None:
            self._heatmap_artist.set_visible(False)
        if self._colorbar is not None:
            self._colorbar.ax.set_visible(False)
        self._show_copper_visuals()
        self._canvas.draw_idle()

    def has_heatmap(self) -> bool:
        return self._heatmap_artist is not None and self._heatmap_artist.get_visible()

    def _prepare_grid(self, voltage_grid, mesh, upsample_target, non_negative: bool = False):
        nx, ny = voltage_grid.shape
        x0, y0 = mesh.x0, mesh.y0
        dx, dy = mesh.dx_mm, mesh.dy_mm
        # imshow extent: [x_min, x_max, y_min, y_max] for origin='lower'
        # With inverted Y-axis, y_max appears at top of screen, y_min at bottom
        # origin='lower' places grid row 0 (j=0, min Y) at y_min → bottom of screen ✓
        x_min = x0 - dx/2
        x_max = x0 + nx*dx - dx/2
        y_min = y0 - dy/2
        y_max = y0 + ny*dy - dy/2

        if np.isnan(voltage_grid).all():
            return None, None, None, None, None

        vmin = float(np.nanmin(voltage_grid))
        vmax = float(np.nanmax(voltage_grid))
        if np.isnan(vmin) or np.isnan(vmax):
            return None, None, None, None, None
        if abs(vmin - vmax) < 1e-12:
            vmin = max(0.0, vmin - 0.01) if non_negative else vmin - 0.01
            vmax += 0.01

        # Interpolate results to make them smoother if upsample_target > 0.
        # To completely remove "jaggies" on boundaries, we use bilinear interpolation
        # for the mask as well, allowing for anti-aliased edges.
        if upsample_target > 0 and max(nx, ny) < upsample_target:
            zoom_factor = upsample_target / max(nx, ny)

            # Create a mask for valid copper (1.0 = copper, 0.0 = empty)
            mask_float = np.where(np.isnan(voltage_grid), 0.0, 1.0)

            # Fill NaNs with a neutral value (vmin) to prevent NaN bleed during
            # high-order interpolation.
            data_filled = voltage_grid.copy()
            data_filled[np.isnan(voltage_grid)] = vmin

            # Zoom the data using cubic interpolation for maximum smoothness.
            v_zoomed = ndzoom(data_filled, zoom_factor, order=3)

            # Zoom the mask using bilinear interpolation (order 1) to create
            # anti-aliased (alpha-blended) edges.
            m_zoomed = ndzoom(mask_float, zoom_factor, order=1)

            # Clip mask to [0, 1] range
            m_zoomed = np.clip(m_zoomed, 0.0, 1.0)

            # Use the mask as an alpha channel or to blend with NaN.
            # We return the raw data and the alpha mask combined if possible,
            # but prepare_grid returns a single grid. We'll store the alpha mask
            # in the NaN values by using a threshold, but the real jaggie fix
            # happens in show_heatmap where we'll now use this float mask.
            v_zoomed[m_zoomed < 0.01] = np.nan

            # Attach the actual float mask as an attribute to the array
            # so show_heatmap can use it for sub-pixel transparency.
            # We use a dictionary to store this because ndarray doesn't allow random setattr.
            return v_zoomed, [x_min, x_max, y_min, y_max], vmin, vmax, m_zoomed

        return voltage_grid, [x_min, x_max, y_min, y_max], vmin, vmax, None

    def show_grid(self, mesh: PIMesher, every_n: int = 5):
        self.hide_grid()
        x0, y0 = mesh.x0, mesh.y0
        dx, dy = mesh.dx_mm, mesh.dy_mm
        nx, ny = mesh.nx, mesh.ny

        # Calculate full grid extent (matching imshow extent)
        x_left = x0 - dx/2
        x_right = x0 + nx*dx - dx/2
        y_top_edge = y0 - dy/2
        y_bot_edge = y0 + ny*dy - dy/2

        lines = []
        # Draw vertical lines at cell edges
        for i in range(0, nx + 1, every_n):
            x = x0 - dx/2 + i * dx
            lines.append([(x, y_top_edge), (x, y_bot_edge)])

        # Draw horizontal lines at cell edges
        for j in range(0, ny + 1, every_n):
            y = y0 - dy/2 + j * dy
            lines.append([(x_left, y), (x_right, y)])

        if lines:
            lc = LineCollection(lines, color='#555555', linewidths=0.3, alpha=0.35, zorder=5)
            self._ax.add_collection(lc)
            self._grid_artists.append(lc)
        self._canvas.draw_idle()

    def hide_grid(self):
        for a in self._grid_artists:
            with contextlib.suppress(Exception):
                a.remove()
        self._grid_artists.clear()
        self._canvas.draw_idle()

    def clear(self):
        self._net_name = None
        self._layer_id = None
        self._sources = []
        self._loads = []
        self._mesh = None
        self._destroy_heatmap()
        self._ax.clear()
        self._ax.set_aspect('equal')
        self._bg_patches.clear()
        self._net_patches.clear()
        self._track_patches.clear()
        self._marker_artists.clear()
        self._canvas.draw()

    # -- Internal drawing --

    def _destroy_heatmap(self):
        self._show_copper_visuals()
        self.hide_grid()
        if self._colorbar is not None:
            with contextlib.suppress(Exception):
                self._colorbar.ax.remove()
            self._colorbar = None
        if self._heatmap_artist is not None:
            with contextlib.suppress(Exception):
                self._heatmap_artist.remove()
            self._heatmap_artist = None
        self._mesh = None
        # Reset axes position to fill the figure (undo any divider append_axes)
        self._fig.subplots_adjust(left=0.05, right=0.95, bottom=0.05, top=0.95)

    def _redraw(self):
        # Save current axes limits before clearing — prevents
        # view from collapsing when the new layer has no visible content.
        old_xlim = self._ax.get_xlim()
        old_ylim = self._ax.get_ylim()

        self._destroy_heatmap()
        self._ax.clear()
        # ax.clear() resets axis orientation, so re-establish inverted Y
        self._ax.set_aspect('equal')
        self._bg_patches.clear()
        self._net_patches.clear()
        self._track_patches.clear()
        self._marker_artists.clear()
        self._ax.set_title('')

        if not self._net_name or self._layer_id is None:
            self._draw_board_outline()
            if self._layer_id is not None:
                self._draw_board_context()
            self._set_board_bounds(old_xlim, old_ylim)
            self._ax.set_title('Select a rail to begin')
            self._canvas.draw_idle()
            return

        self._draw_board_outline()
        self._draw_board_context()
        self._draw_net_copper()
        self._redraw_markers()

        self._set_board_bounds(old_xlim, old_ylim)
        self._ax.set_title(
            f'{self._net_name} — Layer {self._layer_id}  |  '
            f'Mode: {self._mode.upper()}'
        )
        self._canvas.draw_idle()

    def _set_board_bounds(self, fallback_xlim, fallback_ylim):
        """Set axes limits to board bounds, falling back to previous view
        if board bounds can't be determined."""
        bounds = self._board.board_bounds_mm()
        if bounds:
            min_x, min_y, max_x, max_y = bounds
            if min_x == max_x:
                min_x -= 5.0
                max_x += 5.0
            if min_y == max_y:
                min_y -= 5.0
                max_y += 5.0
            pad = 5.0
            self._ax.set_xlim(min_x - pad, max_x + pad)
            self._set_inverted_ylim(min_y - pad, max_y + pad)
        else:
            self._ax.set_xlim(*fallback_xlim)
            self._set_inverted_ylim(fallback_ylim[0], fallback_ylim[1])

    def _draw_board_outline(self):
        """Draw board outline / background zones for the selected layer only."""
        if self._layer_id is None:
            return
        all_x = []
        all_y = []
        # Only draw zones on the currently selected layer to avoid
        # visual clutter from overlapping zones on different layers
        for zone in self._board.zones:
            if not hasattr(zone, 'layers') or self._layer_id not in zone.layers:
                continue
            fp = zone.filled_polygons
            if not isinstance(fp, dict) or self._layer_id not in fp:
                continue
            for pwh in fp[self._layer_id]:
                for node in pwh.outline.nodes:
                    if hasattr(node, 'point'):
                        all_x.append(node.point.x * NM_TO_MM)
                        all_y.append(node.point.y * NM_TO_MM)
        if all_x:
            self._ax.plot(all_x, all_y, '.', color='#cccccc', markersize=0.5, alpha=0.3)

    def _draw_board_context(self):
        layer_zones = [z for z in self._board.zones
                       if hasattr(z, 'layers') and self._layer_id in z.layers]
        for zone in layer_zones:
            fp = zone.filled_polygons
            if not isinstance(fp, dict) or self._layer_id not in fp:
                continue
            for pwh in fp[self._layer_id]:
                pts = []
                for node in pwh.outline.nodes:
                    if hasattr(node, 'point'):
                        pts.append((node.point.x * NM_TO_MM, node.point.y * NM_TO_MM))
                if len(pts) >= 3:
                    patch = MplPolygon(
                        pts, fill=False, edgecolor='#bbbbbb',
                        linewidth=0.3, alpha=0.6,
                    )
                    self._ax.add_patch(patch)
                    self._bg_patches.append(patch)

    def _draw_net_copper(self):
        zone_polys = self._board.get_zone_polygons_for_net(self._net_name, self._layer_id)
        for poly in zone_polys:
            if poly.is_empty or poly.geom_type != 'Polygon':
                continue
            pts = list(poly.exterior.coords)
            patch = MplPolygon(
                pts, facecolor='#3366cc', edgecolor='#1a3399',
                alpha=0.5, linewidth=0.6,
            )
            self._ax.add_patch(patch)
            self._net_patches.append(patch)

        for track in self._board.get_tracks_for_net(self._net_name):
            if track.layer != self._layer_id:
                continue
            half_w = (track.width * NM_TO_MM) / 2.0
            sx, sy = track.start.x * NM_TO_MM, track.start.y * NM_TO_MM
            ex, ey = track.end.x * NM_TO_MM, track.end.y * NM_TO_MM
            dx, dy = ex - sx, ey - sy
            length = np.hypot(dx, dy)
            if length < 1e-12:
                continue
            ux, uy = dx / length, dy / length
            px, py = -uy * half_w, ux * half_w
            pts = [
                (sx + px, sy + py),
                (sx - px, sy - py),
                (ex - px, ey - py),
                (ex + px, ey + py),
            ]
            patch = MplPolygon(
                pts, facecolor='#3366cc', edgecolor='#1a3399',
                alpha=0.5, linewidth=0.6,
            )
            self._ax.add_patch(patch)
            self._track_patches.append(patch)

    def _redraw_markers(self):
        for a in self._marker_artists:
            try:
                a.remove()
            except (ValueError, AttributeError, NotImplementedError):
                with contextlib.suppress(Exception):
                    a.set_visible(False)
        self._marker_artists.clear()

        for src in self._sources:
            c = self._ax.plot(
                src.x_mm, src.y_mm, 'o',
                markersize=10, markerfacecolor='#22cc22',
                markeredgecolor='#117711', markeredgewidth=1.5,
                zorder=10,
            )
            self._marker_artists.extend(c)
            t = self._ax.annotate(
                f'{src.voltage:.3g}V', (src.x_mm, src.y_mm),
                xytext=(8, 8), textcoords='offset points',
                fontsize=7, color='#117711', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8),
                zorder=11,
            )
            self._marker_artists.append(t)

        for ld in self._loads:
            c = self._ax.plot(
                ld.x_mm, ld.y_mm, 'v',
                markersize=10, markerfacecolor='#cc2222',
                markeredgecolor='#771111', markeredgewidth=1.5,
                zorder=10,
            )
            self._marker_artists.extend(c)
            t = self._ax.annotate(
                f'{ld.current_a:.3g}A', (ld.x_mm, ld.y_mm),
                xytext=(8, 8), textcoords='offset points',
                fontsize=7, color='#771111', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8),
                zorder=11,
            )
            self._marker_artists.append(t)

        if self._hover_annotation:
            self._hover_annotation.set_visible(False)
            self._hover_annotation = None

        self._canvas.draw_idle()

    # -- Mouse interaction: pan, zoom, click-to-place-BC, reset --

    def _on_mouse_down(self, event):
        if event.inaxes != self._ax:
            return

        # Right-click → reset view
        if event.button == 3:
            self._reset_view()
            return

        # Middle-click or left-click in view mode → start pan
        if event.button == 2 or (event.button == 1 and self._mode == 'view'):
            self._panning = True
            self._pan_start = (event.x, event.y)
            self._pan_xlim = self._ax.get_xlim()
            self._pan_ylim = self._ax.get_ylim()
            self._canvas.SetCursor(wx.Cursor(wx.CURSOR_HAND))
            return

        # Left-click in source/load mode → place BC
        if event.button == 1 and self._mode in ('source', 'load'):
            self._place_bc(event)

    def _on_mouse_up(self, event):
        if self._panning:
            self._panning = False
            self._pan_start = None
            self._canvas.SetCursor(wx.NullCursor)
            self._canvas.draw_idle()

    def _show_hint(self, msg: str, timeout_ms: int = 3500):
        """Transient on-canvas hint (replaces the old silent no-ops)."""
        self._clear_hint()
        self._hint_annotation = self._ax.text(
            0.02, 0.97, msg, transform=self._ax.transAxes,
            va="top", ha="left", fontsize=9, color="#b03030",
            bbox=dict(boxstyle="round,pad=0.35", fc="white",
                      ec="#b03030", alpha=0.92),
        )
        self._canvas.draw_idle()
        wx.CallLater(timeout_ms, self._clear_hint)

    def _clear_hint(self):
        if self._hint_annotation is not None:
            with contextlib.suppress(Exception):
                self._hint_annotation.remove()
            self._hint_annotation = None
            self._canvas.draw_idle()

    def _place_bc(self, event):
        if not self._net_name or self._layer_id is None:
            # Placement without a loaded rail used to be a silent no-op —
            # surface what to do instead.
            self._show_hint(
                "Click 'Discover Rails', then select a rail in the list "
                "before placing sources/loads.")
            return
        x, y = event.xdata, event.ydata

        pads = self._board.get_pads_for_net(self._net_name)
        best_pad = None
        best_dist = float('inf')
        for p in pads:
            d = np.hypot(p.x_mm - x, p.y_mm - y)
            if d < best_dist:
                best_dist = d
                best_pad = p

        snap_radius = self._snap_radius_mm
        if best_pad is not None and best_dist <= snap_radius:
            px, py = best_pad.x_mm, best_pad.y_mm
            pad_info = f"pad {best_pad.number} ({px:.2f},{py:.2f})"
        else:
            px, py = x, y
            pad_info = f"({x:.2f}, {y:.2f})"

        if self._mode == 'source':
            dlg = ValuePromptDialog(
                self, f"Source — {pad_info}",
                f"Voltage at {pad_info}:",
                default_value=3.3, unit='V',
            )
            if dlg.ShowModal() == wx.ID_OK:
                sa = SourceAssignment(
                    pad_number=best_pad.number if best_pad else f"({x:.2f},{y:.2f})",
                    x_mm=px, y_mm=py, voltage=dlg.value,
                )
                self._sources.append(sa)
                if self._on_bc_added:
                    self._on_bc_added(sa, is_source=True)
                self._redraw_markers()
            dlg.Destroy()

        elif self._mode == 'load':
            dlg = ValuePromptDialog(
                self, f"Load — {pad_info}",
                f"Current at {pad_info}:",
                default_value=0.5, unit='A',
            )
            if dlg.ShowModal() == wx.ID_OK:
                la = LoadAssignment(
                    pad_number=best_pad.number if best_pad else f"({x:.2f},{y:.2f})",
                    x_mm=px, y_mm=py, current_a=dlg.value,
                )
                self._loads.append(la)
                if self._on_bc_added:
                    self._on_bc_added(la, is_source=False)
                self._redraw_markers()
            dlg.Destroy()

    def _on_mouse_move(self, event):
        if self._panning:
            if (
                self._pan_start is None
                or self._pan_xlim is None
                or self._pan_ylim is None
                or event.x is None
                or event.y is None
            ):
                return

            bbox = self._ax.get_window_extent()
            if bbox.width <= 0 or bbox.height <= 0:
                return

            dx_data = (event.x - self._pan_start[0]) * (self._pan_xlim[1] - self._pan_xlim[0]) / bbox.width
            dy_data = (event.y - self._pan_start[1]) * (self._pan_ylim[1] - self._pan_ylim[0]) / bbox.height
            self._ax.set_xlim(self._pan_xlim[0] - dx_data, self._pan_xlim[1] - dx_data)
            self._ax.set_ylim(self._pan_ylim[0] - dy_data, self._pan_ylim[1] - dy_data)
            self._canvas.draw_idle()
            return

        # Clear hover annotation when mouse leaves axes
        if event.inaxes != self._ax:
            if self._hover_annotation:
                self._hover_annotation.set_visible(False)
                self._hover_annotation = None
                self._canvas.draw_idle()
            return

        if not self._net_name:
            return

        x, y = event.xdata, event.ydata
        pads = self._board.get_pads_for_net(self._net_name)
        near = None
        for p in pads:
            if np.hypot(p.x_mm - x, p.y_mm - y) < 3.0:
                near = p
                break

        # Only redraw if hover state changed
        if near is None and self._hover_annotation is None:
            return

        if self._hover_annotation:
            self._hover_annotation.set_visible(False)
            self._hover_annotation = None
        if near:
            self._hover_annotation = self._ax.annotate(
                f'Pad {near.number}  ({near.x_mm:.2f}, {near.y_mm:.2f})',
                (near.x_mm, near.y_mm), xytext=(12, -12),
                textcoords='offset points', fontsize=7,
                bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.85),
                zorder=20,
            )
        self._canvas.draw_idle()

    def _on_scroll(self, event):
        if event.inaxes != self._ax or event.xdata is None or event.ydata is None:
            return

        zoom_in = getattr(event, 'step', 0) > 0
        if not zoom_in:
            zoom_in = event.button == 'up'
        scale = 1.3 if zoom_in else 1 / 1.3

        cx, cy = event.xdata, event.ydata
        xlim = self._ax.get_xlim()
        ylim = self._ax.get_ylim()
        x_span = xlim[1] - xlim[0]
        y_span = ylim[1] - ylim[0]
        if x_span == 0 or y_span == 0:
            return

        x_rel = (cx - xlim[0]) / x_span
        y_rel = (cy - ylim[0]) / y_span
        new_x_span = x_span / scale
        new_y_span = y_span / scale

        self._ax.set_xlim(
            cx - new_x_span * x_rel,
            cx + new_x_span * (1 - x_rel),
        )
        self._ax.set_ylim(
            cy - new_y_span * y_rel,
            cy + new_y_span * (1 - y_rel),
        )
        self._canvas.draw_idle()

    def _reset_view(self):
        """Restore to the default board-wide view."""
        bounds = self._board.board_bounds_mm()
        if bounds:
            pad = 5.0
            self._ax.set_xlim(bounds[0] - pad, bounds[2] + pad)
            self._set_inverted_ylim(bounds[1] - pad, bounds[3] + pad)
            self._canvas.draw_idle()
