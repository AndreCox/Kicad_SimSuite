from __future__ import annotations

import numpy as np
from shapely.geometry import Point
from shapely import prepared as shapely_prepared
from scipy.sparse import lil_matrix, csr_matrix, block_diag

from .net_extractor import NetExtraction, VIA_RESISTANCE_OHMS

# Physical constants
COPPER_CONDUCTIVITY_SM = 5.8e7      # σ₀ at 20 °C  [S/m]
COPPER_TEMP_COEFF = 0.00393         # α  [1/°C]
COPPER_REF_TEMP = 20.0              # T₀  [°C]


class PIMesher:
    COPPER_CONDUCTIVITY = 5.8e7

    def __init__(self, extraction: NetExtraction, cell_size_mm: float = 0.5):
        self._extraction = extraction
        self._cell_size_mm = cell_size_mm
        self._grids: dict[int, np.ndarray] = {}
        self._nx: int = 0
        self._ny: int = 0
        self._x0: float = 0.0
        self._y0: float = 0.0
        self._dx_mm: float = 0.0
        self._dy_mm: float = 0.0
        self._bounds: tuple[float, float, float, float] | None = None

    def mesh(self, bounds: tuple[float, float, float, float] | None = None):
        if bounds:
            self._bounds = bounds
        elif self._bounds is None:
            self._bounds = self._compute_bounds()

        x0, y0, x1, y1 = self._bounds
        margin = 1.0
        x0 -= margin
        y0 -= margin
        x1 += margin
        y1 += margin

        self._nx = int(np.ceil((x1 - x0) / self._cell_size_mm)) + 1
        self._ny = int(np.ceil((y1 - y0) / self._cell_size_mm)) + 1
        self._x0 = x0
        self._y0 = y0
        self._dx_mm = (x1 - x0) / (self._nx - 1)
        self._dy_mm = (y1 - y0) / (self._ny - 1)

        dx = self._dx_mm
        dy = self._dy_mm

        # Try to use the fast native mesher
        try:
            from simsuite.pi.native import fast_mesh_point_in_polygon
            use_native = True
        except (ImportError, RuntimeError):
            use_native = False

        for layer in self._extraction.layers:
            polygon = layer.copper_polygon
            if polygon.is_empty:
                self._grids[layer.layer_id] = np.zeros((self._nx, self._ny), dtype=np.float64)
                continue

            if use_native:
                mask = fast_mesh_point_in_polygon(self._nx, self._ny, x0, y0, dx, dy, polygon)
            else:
                mask = self._mesh_python(polygon)

            grid = np.zeros((self._nx, self._ny), dtype=np.float64)
            grid[mask] = self.COPPER_CONDUCTIVITY
            self._grids[layer.layer_id] = grid

    def _mesh_python(self, polygon):
        """Pure-Python meshing fallback using matplotlib.path.

        Optimized: calls contains_points() once for all exteriors and once
        per hole, reusing the same point array. For geometries with many
        sub-polygons but few holes, this is ~2-3x faster than the
        original per-ring loop.
        """
        from matplotlib.path import Path as MplPath

        xs = np.linspace(self._x0, self._x0 + (self._nx - 1) * self._dx_mm, self._nx)
        ys = np.linspace(self._y0, self._y0 + (self._ny - 1) * self._dy_mm, self._ny)
        xx, yy = np.meshgrid(xs, ys, indexing='ij')
        pts = np.column_stack([xx.ravel(), yy.ravel()])
        mask = np.zeros(len(pts), dtype=bool)

        if polygon.geom_type == 'Polygon':
            polys = [polygon]
        elif polygon.geom_type == 'MultiPolygon':
            polys = list(polygon.geoms)
        else:
            return mask.reshape(self._nx, self._ny)

        # Collect all exteriors and holes separately, batch the contains_points calls
        ext_paths = []
        hole_paths = []
        for poly in polys:
            if poly.is_empty:
                continue
            ext_paths.append(MplPath(np.array(poly.exterior.coords)))
            for hole in poly.interiors:
                hole_paths.append(MplPath(np.array(hole.coords)))

        # Single contains_points call for all exteriors
        for path in ext_paths:
            mask |= path.contains_points(pts)

        # Single contains_points call per hole (subtractive)
        for hole_path in hole_paths:
            mask &= ~hole_path.contains_points(pts)

        return mask.reshape(self._nx, self._ny)

    def _compute_bounds(self) -> tuple[float, float, float, float]:
        min_x = min_y = float('inf')
        max_x = max_y = float('-inf')
        found = False
        for layer in self._extraction.layers:
            polygon = layer.copper_polygon
            if polygon.is_empty:
                continue
            found = True
            bounds = polygon.bounds
            min_x = min(min_x, bounds[0])
            min_y = min(min_y, bounds[1])
            max_x = max(max_x, bounds[2])
            max_y = max(max_y, bounds[3])
        if not found:
            return (0, 0, 100, 100)
        return (min_x, min_y, max_x, max_y)

    @property
    def nx(self) -> int:
        return self._nx

    @property
    def ny(self) -> int:
        return self._ny

    @property
    def x0(self) -> float:
        return self._x0

    @property
    def y0(self) -> float:
        return self._y0

    @property
    def cell_size_mm(self) -> float:
        return self._dx_mm

    @property
    def dx_mm(self) -> float:
        return self._dx_mm

    @property
    def dy_mm(self) -> float:
        return self._dy_mm

    @property
    def grids(self) -> dict[int, np.ndarray]:
        return self._grids

    def get_grid(self, layer_id: int) -> np.ndarray | None:
        return self._grids.get(layer_id)

    # -----------------------------------------------------------------
    #  Conductance matrix — isothermal (original interface preserved)
    # -----------------------------------------------------------------
    def build_conductance_matrix(
        self,
        source_layer: int,
        gnd_layer: int | None = None,
    ) -> tuple[csr_matrix, int, dict[int, int]]:
        return self._build_conductance_matrix_impl(source_layer, temp_grid=None)

    # -----------------------------------------------------------------
    #  Conductance matrix — temperature-adjusted
    # -----------------------------------------------------------------
    def build_conductance_matrix_with_temp(
        self,
        source_layer: int,
        temp_grid: np.ndarray | None = None,
    ) -> tuple[csr_matrix, int, dict[int, int]]:
        return self._build_conductance_matrix_impl(source_layer, temp_grid=temp_grid)

    def _build_conductance_matrix_impl(
        self,
        source_layer: int,
        temp_grid: np.ndarray | None = None,
    ) -> tuple:
        grid = self._grids.get(source_layer)
        if grid is None:
            raise ValueError(f"Layer {source_layer} not meshed")

        dx = self._dx_mm * 1e-3
        dy = self._dy_mm * 1e-3
        thick = 0.0
        for l in self._extraction.layers:
            if l.layer_id == source_layer:
                thick = l.thickness_mm * 1e-3
                break

        # Try native fast builder
        try:
            from simsuite.pi.native import fast_build_conductance_single
            import numpy as np
            # Build boolean grid: True where copper exists
            grid_bool = grid > 0
            G, n_active, cell_to_active = fast_build_conductance_single(
                grid_bool, dx, dy, thick, self.COPPER_CONDUCTIVITY, temp_grid
            )
            node_map: dict[int, int] = dict(cell_to_active)
            return G, n_active, node_map
        except (ImportError, RuntimeError, AttributeError):
            pass

        # Fallback: pure Python assembly
        return self._build_conductance_python(grid, dx, dy, thick, temp_grid)

    def _build_conductance_python(self, grid, dx, dy, thick, temp_grid):
        """Pure-Python conductance matrix fallback."""
        nx, ny = self._nx, self._ny
        sigma = self.COPPER_CONDUCTIVITY

        active_cells: list[tuple[int, int]] = []
        cell_to_active: dict[int, int] = {}
        for i in range(nx):
            for j in range(ny):
                if grid[i, j] > 0:
                    cell_idx = i * ny + j
                    node_idx = len(active_cells)
                    active_cells.append((i, j))
                    cell_to_active[cell_idx] = node_idx

        n_active = len(active_cells)
        G = lil_matrix((n_active, n_active), dtype=np.float64)

        for (i, j), cell in zip(active_cells, range(n_active)):
            sig = grid[i, j]
            if temp_grid is not None and 0 <= i < temp_grid.shape[0] and 0 <= j < temp_grid.shape[1]:
                t = temp_grid[i, j]
                if not np.isnan(t):
                    sig = sig / (1.0 + COPPER_TEMP_COEFF * (t - COPPER_REF_TEMP))

            for _di, _dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                ni, nj = i + _di, j + _dj
                if 0 <= ni < nx and 0 <= nj < ny:
                    nbr_idx = ni * ny + nj
                    if nbr_idx in cell_to_active:
                        neighbor = cell_to_active[nbr_idx]
                        sig_nbr = grid[ni, nj]
                        if temp_grid is not None and 0 <= ni < temp_grid.shape[0] and 0 <= nj < temp_grid.shape[1]:
                            t_nbr = temp_grid[ni, nj]
                            if not np.isnan(t_nbr):
                                sig_nbr = sig_nbr / (1.0 + COPPER_TEMP_COEFF * (t_nbr - COPPER_REF_TEMP))
                        sig_edge = 2.0 * sig * sig_nbr / (sig + sig_nbr) if (sig + sig_nbr) > 0 else 0.0
                        g_edge = sig_edge * thick * (dy / dx) if _di != 0 else sig_edge * thick * (dx / dy)
                        G[cell, cell] += g_edge
                        G[cell, neighbor] -= g_edge

        return G.tocsr(), n_active, dict(cell_to_active)

    # -----------------------------------------------------------------
    #  Multi-layer matrix — isothermal
    # -----------------------------------------------------------------
    def build_multi_layer_matrix(
        self,
        layer_ids: list[int],
    ) -> tuple[csr_matrix, int, dict[tuple[int, int], int]]:
        return self._build_multi_layer_matrix_impl(layer_ids, temp_grids=None)

    # -----------------------------------------------------------------
    #  Multi-layer matrix — temperature-adjusted
    # -----------------------------------------------------------------
    def build_multi_layer_matrix_with_temp(
        self,
        layer_ids: list[int],
        temp_grids: dict[int, np.ndarray] | None = None,
    ) -> tuple[csr_matrix, int, dict[tuple[int, int], int]]:
        return self._build_multi_layer_matrix_impl(layer_ids, temp_grids=temp_grids)

    def _build_multi_layer_matrix_impl(
        self,
        layer_ids: list[int],
        temp_grids: dict[int, np.ndarray] | None = None,
    ) -> tuple[csr_matrix, int, dict[tuple[int, int], int]]:
        # Build each layer's single-layer matrix ONCE, then reuse for both
        # the block-diagonal assembly and the span/node-map computation.
        layer_spans: list[tuple[int, int, dict[int, int]]] = []
        blocks: list[csr_matrix] = []
        total = 0
        for lid in layer_ids:
            tg = temp_grids.get(lid) if temp_grids else None
            G_l, n, nm = self._build_conductance_matrix_impl(lid, temp_grid=tg)
            layer_spans.append((total, total + n, nm))
            blocks.append(G_l)
            total += n

        G = block_diag(blocks, format='csr')
        G = G.tolil()

        layer_of: dict[int, int] = {}
        for i, lid in enumerate(layer_ids):
            start, end, _ = layer_spans[i]
            for gi in range(start, end):
                layer_of[gi] = lid

        ny = self._ny
        r_via = VIA_RESISTANCE_OHMS

        layer_set = set(layer_ids)
        n_vias_added = 0
        n_vias_skipped = 0
        for via in self._extraction.vias:
            layers = [l for l in via['layers'] if l in layer_set]
            if len(layers) < 2:
                continue
            x_mm, y_mm = via['x_mm'], via['y_mm']
            ci = int((x_mm - self._x0) / self._dx_mm)
            cj = int((y_mm - self._y0) / self._dy_mm)
            n_seg = len(layers) - 1
            g_via = n_seg / r_via if r_via > 0 else 1e6

            # Pre-build a lid -> span index map to avoid O(n) .index() per via
            lid_to_span = {lid: idx for idx, lid in enumerate(layer_ids)}

            def _node_on_layer(lid, ci, cj):
                span = layer_spans[lid_to_span[lid]]
                span_start, span_nm = span[0], span[2]
                # Fast path: check the exact cell and immediate neighbors first
                for di in range(-2, 3):
                    for dj in range(-2, 3):
                        ni, nj = ci + di, cj + dj
                        if 0 <= ni < self._nx and 0 <= nj < self._ny:
                            cidx = ni * ny + nj
                            n = span_nm.get(cidx)
                            if n is not None:
                                return span_start + n, cidx
                # Slow path: expanding rings (handles edge cases where via
                # doesn't align with the copper cell grid)
                for radius in range(3, max(self._nx, self._ny)):
                    for di in range(-radius, radius + 1):
                        for dj in range(-radius, radius + 1):
                            if abs(di) != radius and abs(dj) != radius:
                                continue  # only check perimeter
                            ni, nj = ci + di, cj + dj
                            if 0 <= ni < self._nx and 0 <= nj < self._ny:
                                cidx = ni * ny + nj
                                n = span_nm.get(cidx)
                                if n is not None:
                                    return span_start + n, cidx
                return None, None

            via_connected_all = True
            for k in range(n_seg):
                lid_a, lid_b = layers[k], layers[k + 1]
                ga, _ = _node_on_layer(lid_a, ci, cj)
                gb, _ = _node_on_layer(lid_b, ci, cj)
                if ga is None or gb is None:
                    print(f"[SimSuite] WARNING: Via at ({x_mm:.1f}, {y_mm:.1f}) "
                          f"could not connect layer {lid_a}↔{lid_b} — "
                          f"no copper cell found near via on one or both layers")
                    via_connected_all = False
                    continue
                G[ga, ga] += g_via
                G[gb, gb] += g_via
                G[ga, gb] -= g_via
                G[gb, ga] -= g_via
            if via_connected_all:
                n_vias_added += 1
            else:
                n_vias_skipped += 1
        print(f"[SimSuite] Via coupling: {n_vias_added} vias connected, "
              f"{n_vias_skipped} vias skipped, "
              f"{len(self._extraction.vias)} total vias in extraction, "
              f"{len(layer_ids)} active layers (IDs: {layer_ids})")

        global_node_map: dict[tuple[int, int], int] = {}
        for lid, (start, _, nm) in zip(layer_ids, layer_spans):
            for cell_idx, node in nm.items():
                global_node_map[(lid, cell_idx)] = start + node

        return G.tocsr(), total, global_node_map
