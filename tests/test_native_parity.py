"""Native/Python parity regression tests.

The C++ extension (simsuite/pi/native/fast_solver.cpp) and the pure-Python
fallback must produce IDENTICAL results — masking.py demands "the two code
paths cannot drift", and a rebuilt .so with drifted boundary semantics or
missing halving silently changes solver output (observed 2026-12-09: a
rebuilt extension with boundary-arbitrary ray-casting shifted a 10x2 mm
bar mesh from 369 to 320 copper nodes and the analytical-resistance test
with it).

These tests run ONLY when the native extension is importable (matching ABI);
otherwise they skip, keeping the suite green on machines without a build.

Covered invariants:
  1. Mesh parity: native rasterizer == masking.copper_mask on polygons with
     boundary-touching grid points (closed-exterior rule), incl. holes.
  2. Assembly parity: native conductance builder == Python fallback,
     including the truncated-CV Neumann halving and the NaN temperature
     sentinel (-ffast-math regression guard).
"""
import unittest

import numpy as np

try:
    from shapely.geometry import box
    from shapely.ops import unary_union
    _HAVE_SHAPELY = True
except ImportError:  # pragma: no cover
    _HAVE_SHAPELY = False

try:
    from simsuite.pi.native import has_native
    _HAVE_NATIVE_PKG = True
except ImportError:  # pragma: no cover
    _HAVE_NATIVE_PKG = False

_SKIP = unittest.skipUnless(
    _HAVE_SHAPELY and _HAVE_NATIVE_PKG and has_native(),
    "native extension or shapely unavailable")

DX = DY = 0.25e-3
SIGMA = 5.8e7
THICK = 35e-6


@_SKIP
class TestMeshParity(unittest.TestCase):
    """Native rasterizer must match masking.copper_mask node-for-node."""

    def _compare(self, polygon, nx, ny, x0=0.0, y0=0.0, dx_mm=0.25, dy_mm=0.25):
        from simsuite.pi.masking import copper_mask
        from simsuite.pi.native import _fast_solver as nf
        from simsuite.pi.native import _shapely_to_mpdata
        grid = nf.mesh_point_in_polygon(
            nx, ny, x0, y0, dx_mm, dy_mm, _shapely_to_mpdata(polygon))
        ref = copper_mask(nx, ny, x0, y0, dx_mm, dy_mm, polygon)
        self.assertEqual(grid.shape, ref.shape)
        diff = np.argwhere(grid != ref)
        self.assertEqual(
            len(diff), 0,
            f"{len(diff)} node(s) differ from copper_mask, e.g. {diff[:5].tolist()}")

    def test_rectangle_boundary_nodes(self):
        # Grid points land exactly on the rectangle edges — the exact case
        # where boundary semantics decide 369 vs 320 nodes.
        self._compare(box(0, 0, 10, 2), 41, 9)

    def test_rectangle_with_hole(self):
        poly = box(0, 0, 10, 6).difference(box(3, 2, 7, 4))
        self._compare(poly, 41, 25)

    def test_l_shape(self):
        poly = unary_union([box(0, 0, 6, 2), box(0, 0, 2, 8)])
        self._compare(poly, 25, 33)

    def test_offgrid_origin_and_odd_pitch(self):
        # Non-trivial origin + pitch that is not a power of two: boundary
        # points still land on rings up to fp rounding (< 1e-9 tol).
        self._compare(box(1.3, 0.7, 8.1, 4.9), 31, 19,
                      x0=1.3, y0=0.7, dx_mm=0.23, dy_mm=0.21)

    def test_small_box_edges_on_grid(self):
        # Small box whose edges/corners land exactly on grid nodes
        # (multiples of 0.25) — corner + edge membership in one case.
        self._compare(box(2.25, 3.25, 4.75, 5.5), 20, 23)


@_SKIP
class TestAssemblyParity(unittest.TestCase):
    """Native conductance builder must match the Python fallback exactly."""

    def _compare(self, grid, temp=None):
        from simsuite.pi.native import _build_conductance_single_python
        from simsuite.pi.native import _fast_solver as nf
        res = nf.build_conductance_matrix_single(
            grid.astype(bool), DX, DY, THICK, SIGMA, temp)
        G_cpp = np.zeros((res.n_active, res.n_active))
        for r, c, v in zip(res.row_indices, res.col_indices, res.values):
            G_cpp[r, c] += v
        G_py, n_py, _ = _build_conductance_single_python(
            grid, DX, DY, THICK, SIGMA, temp)
        self.assertEqual(res.n_active, n_py)
        np.testing.assert_allclose(G_cpp, G_py.toarray(), rtol=1e-12, atol=1e-14)

    def test_narrow_bar_halving(self):
        # Truncated-CV halving is active on every boundary-parallel link.
        grid = np.zeros((20, 15), dtype=bool)
        grid[9:11, :] = True  # 2-cell-wide bar
        self._compare(grid)

    def test_pour_with_hole(self):
        grid = np.ones((25, 25), dtype=bool)
        grid[10:15, 10:16] = False
        self._compare(grid)

    def test_temp_grid_nan_sentinel(self):
        # NaN means "no data" — with -ffast-math the C++ isnan checks can be
        # folded away, turning NaN temps into NaN conductances.
        grid = np.ones((15, 12), dtype=bool)
        temp = np.full((15, 12), 60.0)
        temp[3, 4] = np.nan
        temp[7:9, 2:5] = 25.0
        self._compare(grid, temp=temp)


if __name__ == "__main__":
    unittest.main()
