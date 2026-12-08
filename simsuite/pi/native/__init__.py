"""
Fast solver backend — Python wrapper for the C++ native extension.

Falls back to pure Python if the native module is not available.
Import this module; it exposes the same interface as the original Python code.
"""

from __future__ import annotations

import sys
import warnings
import numpy as np

from scipy.sparse import csr_matrix, lil_matrix

# Try to import the native module
try:
    from simsuite.pi.native._fast_solver import (
        mesh_point_in_polygon as _native_mesh,
        build_conductance_matrix_single as _native_build_single,
        solve_dense as _native_solve_dense,
        MPData,
    )
    _HAS_NATIVE = True
    print(f"[SimSuite] C++ native extension loaded (Python {sys.version})", flush=True)
except ImportError as _e:
    _HAS_NATIVE = False
    print(f"[SimSuite] WARNING: C++ native extension NOT available (Python {sys.version}): {_e}", flush=True)
    print(f"[SimSuite] Falling back to pure-Python mesher. Rebuild with: cd simsuite/pi/native && cmake -B build && cmake --build build", flush=True)
    warnings.warn(
        "Native C++ solver extension not available. "
        "Building with: cd simsuite/pi/native && cmake -B build && cmake --build build",
        RuntimeWarning,
        stacklevel=2,
    )


def has_native() -> bool:
    """Return True if the C++ native extension is loaded."""
    return _HAS_NATIVE


# ---------------------------------------------------------------------------
#  Meshing helpers — convert Shapely polygons to MPData
# ---------------------------------------------------------------------------

def _shapely_to_mpdata(polygon) -> MPData:
    """Convert a Shapely Polygon/MultiPolygon to MPData for C++ consumption."""
    mp = MPData()

    if polygon.geom_type == 'Polygon':
        polys = [polygon]
    elif polygon.geom_type == 'MultiPolygon':
        polys = list(polygon.geoms)
    else:
        return mp

    # Build as Python lists first, then assign (pybind11 list wrappers
    # don't propagate .append() back to C++ vectors)
    exteriors = []
    all_holes = []
    for poly in polys:
        ext = [(c[0], c[1]) for c in poly.exterior.coords]
        exteriors.append(ext)
        holes = []
        for ring in poly.interiors:
            holes.append([(c[0], c[1]) for c in ring.coords])
        all_holes.append(holes)

    mp.exteriors = exteriors
    mp.all_holes = all_holes

    return mp


# ---------------------------------------------------------------------------
#  Fast meshing
# ---------------------------------------------------------------------------

def fast_mesh_point_in_polygon(nx, ny, x0, y0, dx, dy, polygon):
    """Return (nx, ny) boolean array: True where grid point is inside polygon.

    If the native extension is available this runs in C++ with OpenMP.
    Otherwise falls back to the Python/matplotlib implementation.
    """
    if _HAS_NATIVE:
        mp = _shapely_to_mpdata(polygon)
        if not mp.exteriors:
            return np.zeros((nx, ny), dtype=bool)
        return _native_mesh(nx, ny, x0, y0, dx, dy, mp)
    else:
        # Fallback: matplotlib path
        from matplotlib.path import Path as MplPath
        xs = np.linspace(x0, x0 + (nx - 1) * dx, nx)
        ys = np.linspace(y0, y0 + (ny - 1) * dy, ny)
        xx, yy = np.meshgrid(xs, ys, indexing='ij')
        pts = np.column_stack([xx.ravel(), yy.ravel()])
        mask = np.zeros(len(pts), dtype=bool)

        if polygon.geom_type == 'Polygon':
            polys = [polygon]
        elif polygon.geom_type == 'MultiPolygon':
            polys = list(polygon.geoms)
        else:
            return mask.reshape(nx, ny)

        # Collect all exteriors and holes separately, batch the contains_points calls.
        # A single compound Path does NOT correctly subtract holes (matplotlib fill rule
        # bug), so we use separate paths: OR all exteriors, then AND-NOT all holes.
        ext_paths = []
        hole_paths = []
        for poly in polys:
            if poly.is_empty:
                continue
            ext_paths.append(MplPath(np.array(poly.exterior.coords)))
            for ring in poly.interiors:
                hole_paths.append(MplPath(np.array(ring.coords)))

        for path in ext_paths:
            mask |= path.contains_points(pts)
        for hole_path in hole_paths:
            mask &= ~hole_path.contains_points(pts)

        return mask.reshape(nx, ny)


# ---------------------------------------------------------------------------
#  Fast conductance matrix assembly
# ---------------------------------------------------------------------------

def fast_build_conductance_single(
    grid: np.ndarray,
    dx_m: float,
    dy_m: float,
    thickness_m: float,
    sigma: float,
    temp_grid: np.ndarray | None = None,
):
    """Build single-layer conductance matrix.

    Returns (G_csr, n_active, cell_to_active_dict).
    """
    nx, ny = grid.shape

    if _HAS_NATIVE:
        grid_bool = grid.astype(bool) if grid.dtype != bool else grid
        tg = temp_grid if temp_grid is not None else None
        result = _native_build_single(grid_bool, dx_m, dy_m, thickness_m, sigma, tg)

        # Build scipy sparse from triplet arrays
        n = result.n_active
        if n == 0:
            return csr_matrix((0, 0)), 0, {}

        rows = np.array(result.row_indices, dtype=np.int32)
        cols = np.array(result.col_indices, dtype=np.int32)
        vals = np.array(result.values, dtype=np.float64)
        G = csr_matrix((vals, (rows, cols)), shape=(n, n))

        # Build cell_to_active dict
        cell_to_active = {}
        cta = result.cell_to_active
        for idx, node in enumerate(cta):
            if node >= 0:
                cell_to_active[idx] = node

        return G, n, cell_to_active
    else:
        # Fallback to Python implementation
        return _build_conductance_single_python(
            grid, dx_m, dy_m, thickness_m, sigma, temp_grid)


def _build_conductance_single_python(
    grid, dx_m, dy_m, thickness_m, sigma, temp_grid
):
    """Pure Python fallback for single-layer conductance matrix."""
    nx, ny = grid.shape
    active_cells = []
    cell_to_active = {}
    for i in range(nx):
        for j in range(ny):
            if grid[i, j]:
                idx = i * ny + j
                node_idx = len(active_cells)
                active_cells.append((i, j))
                cell_to_active[idx] = node_idx

    n_active = len(active_cells)
    G = lil_matrix((n_active, n_active), dtype=np.float64)

    for cell, (i, j) in enumerate(active_cells):
        sigma_eff = sigma
        if temp_grid is not None and 0 <= i < temp_grid.shape[0] and 0 <= j < temp_grid.shape[1]:
            t = temp_grid[i, j]
            if not np.isnan(t):
                sigma_eff = sigma_eff / (1.0 + 0.00393 * (t - 20.0))

        g_self = 0.0
        for di, dj, is_x in [(-1, 0, True), (1, 0, True), (0, -1, False), (0, 1, False)]:
            ni, nj = i + di, j + dj
            if 0 <= ni < nx and 0 <= nj < ny and grid[ni, nj]:
                nidx = ni * ny + nj
                if nidx in cell_to_active:
                    neighbor = cell_to_active[nidx]
                    sigma_nbr = sigma
                    if temp_grid is not None:
                        t = temp_grid[ni, nj]
                        if not np.isnan(t):
                            sigma_nbr = sigma_nbr / (1.0 + 0.00393 * (t - 20.0))
                    sigma_edge = 2.0 * sigma_eff * sigma_nbr / (sigma_eff + sigma_nbr)
                    g_edge = sigma_edge * thickness_m * (dy_m / dx_m) if is_x else sigma_edge * thickness_m * (dx_m / dy_m)
                    g_self += g_edge
                    G[cell, neighbor] -= g_edge
        G[cell, cell] = g_self

    return G.tocsr(), n_active, cell_to_active


def fast_solve_dense(rows, cols, vals, n, b):
    """Direct sparse solve using Eigen SparseLU (small systems only)."""
    if _HAS_NATIVE and n < 10000:
        return _native_solve_dense(rows, cols, vals, n, b)
    else:
        # Fallback to scipy
        from scipy.sparse.linalg import spsolve
        G = csr_matrix((vals, (rows, cols)), shape=(n, n))
        return spsolve(G, b)
