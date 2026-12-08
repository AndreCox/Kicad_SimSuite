"""Benchmark suite for KiCad SimSuite core computational paths.

Run with:
  pytest tests/benchmarks/ -v --benchmark-enable
  pytest tests/benchmarks/ -v --benchmark-only  # skip normal tests
"""

from __future__ import annotations

import numpy as np
import pytest
from shapely.geometry import Polygon, Point

# ---------------------------------------------------------------------------
#  Helper: generate synthetic board geometry
# ---------------------------------------------------------------------------

def _make_rect_poly(cx: float, cy: float, w: float, h: float) -> Polygon:
    """Axis-aligned rectangle as a Shapely Polygon."""
    return Polygon([
        (cx - w/2, cy - h/2),
        (cx + w/2, cy - h/2),
        (cx + w/2, cy + h/2),
        (cx - w/2, cy + h/2),
    ])


def _make_test_mesh(nx: int = 100, ny: int = 100) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Return (xx, yy, dx, dy) coordinate arrays for a test mesh."""
    dx = dy = 1.0  # mm
    xs = np.arange(0, nx) * dx
    ys = np.arange(0, ny) * dy
    xx, yy = np.meshgrid(xs, ys, indexing='ij')
    return xx, yy, dx, dy


# ---------------------------------------------------------------------------
#  Benchmarks: mesher
# ---------------------------------------------------------------------------

class TestMesherBenchmarks:
    """Benchmark the FDM mesh generation."""

    @pytest.mark.benchmark
    @pytest.mark.parametrize("cell_size", [0.5, 1.0, 2.0])
    def test_mesh_single_layer(self, benchmark, cell_size):
        """Time to generate a single-layer rectangular mesh."""
        from simsuite.pi.mesher import PIMesher
        from simsuite.pi import extractor as ext_mod

        # Build a fake NetExtraction with one rectangular layer (50×30 mm area)
        poly = _make_rect_poly(25, 15, 50, 30)
        layer = ext_mod.CopperLayerData(
            layer_id=0, name="F.Cu", thickness_mm=0.035, copper_polygon=poly,
        )
        extraction = ext_mod.NetExtraction(net_name="test")
        extraction.layers = [layer]

        mesher = PIMesher(extraction, cell_size_mm=cell_size)
        benchmark(mesher.mesh)

    @pytest.mark.benchmark
    @pytest.mark.parametrize("n_polys", [10, 50, 100])
    def test_mesh_complex_geometry(self, benchmark, n_polys):
        """Mesh generation with many disjoint polygons (simulating complex copper pour)."""
        from simsuite.pi.mesher import PIMesher
        from simsuite.pi import extractor as ext_mod

        layers_data = ext_mod.NetExtraction(net_name="test")
        np.random.seed(42)
        polys = []
        for i in range(n_polys):
            cx = np.random.uniform(0, 80)
            cy = np.random.uniform(0, 60)
            w = np.random.uniform(2, 10)
            h = np.random.uniform(2, 10)
            polys.append(_make_rect_poly(cx, cy, w, h))

        # Merge into one polygon for the layer
        from shapely.ops import unary_union
        merged = unary_union(polys)
        layer = ext_mod.CopperLayerData(
            layer_id=0, name="F.Cu", thickness_mm=0.035, copper_polygon=merged,
        )
        layers_data.layers = [layer]

        mesher = PIMesher(layers_data, cell_size_mm=1.0)
        benchmark(mesher.mesh)

    @pytest.mark.benchmark
    @pytest.mark.parametrize("grid_frac", [0.1, 0.3, 0.5])
    def test_conductance_matrix(self, benchmark, grid_frac):
        """Time to build the conductance matrix for various fill fractions."""
        from simsuite.pi.mesher import PIMesher
        from simsuite.pi import extractor as ext_mod

        nx, ny = 80, 60
        # Create a grid with a fraction of cells filled
        grid = np.zeros((nx, ny), dtype=np.float64)
        active_cells = int(nx * ny * grid_frac)
        indices = np.random.choice(nx * ny, active_cells, replace=False)
        grid.ravel()[indices] = 5.8e7  # copper conductivity

        # Minimal extraction stub
        poly = _make_rect_poly(40, 30, 80, 60)
        layer = ext_mod.CopperLayerData(
            layer_id=0, name="F.Cu", thickness_mm=0.035, copper_polygon=poly,
        )
        extraction = ext_mod.NetExtraction(net_name="test")
        extraction.layers = [layer]

        mesher = PIMesher(extraction, cell_size_mm=1.0)
        mesher._nx, mesher._ny = nx, ny
        mesher._x0, mesher._y0 = 0.0, 0.0
        mesher._dx_mm = mesher._dy_mm = 1.0
        mesher._grids = {0: grid}

        benchmark(mesher.build_conductance_matrix, 0)


# ---------------------------------------------------------------------------
#  Benchmarks: field calculator
# ---------------------------------------------------------------------------

class TestFieldCalculatorBenchmarks:
    """Benchmark analytical field calculations."""

    @pytest.mark.benchmark
    @pytest.mark.parametrize("n_segments", [10, 50, 200])
    def test_biot_savart_segments(self, benchmark, n_segments):
        """Time to compute B-field from a multi-segment trace."""
        from simsuite.app.field_calculator import (
            compute_b_field_from_current, SensorRegion,
        )

        # Horizontal line of n_segments
        points = [(float(i), 0.0) for i in range(n_segments + 1)]
        sensor = SensorRegion(
            name="test_sensor",
            x_min=-5, x_max=5,
            y_min=4.5, y_max=5.5,
            z_min=-0.5, z_max=0.5,
        )

        benchmark(
            compute_b_field_from_current,
            mesh_x=np.linspace(-10, 200, 500),
            mesh_y=np.linspace(-10, 10, 200),
            mesh_z=np.linspace(-5, 5, 50),
            current_a=1.0,
            trace_points=points,
            trace_z_mm=0.0,
            trace_width_mm=0.3,
            sensor_region=sensor,
        )

    @pytest.mark.benchmark
    @pytest.mark.parametrize("grid_size", [50, 100, 200])
    def test_field_slice_extraction(self, benchmark, grid_size):
        """Time to extract a 2D slice from 3D field data."""
        from simsuite.app.field_calculator import extract_field_slice

        mx = np.linspace(-10, 10, grid_size)
        my = np.linspace(-10, 10, grid_size)
        mz = np.linspace(-2, 2, max(10, grid_size // 10))

        # Synthetic H-field: (3, nx, ny, nz)
        field = np.random.randn(3, len(mx), len(my), len(mz))

        benchmark(extract_field_slice, mx, my, mz, field, "z", 0.0)


# ---------------------------------------------------------------------------
#  Benchmarks: solver post-processing
# ---------------------------------------------------------------------------

class TestSolverBenchmarks:
    """Benchmark solver post-processing (current density, power grids)."""

    @pytest.mark.benchmark
    @pytest.mark.parametrize("grid_size", [50, 100, 200])
    def test_current_density_vectorized(self, benchmark, grid_size):
        """Time to compute current density via np.gradient (vectorized)."""
        nx = ny = grid_size
        dx = dy = 1e-3  # 1mm in meters
        thick_m = 35e-6
        sigma = 5.8e7
        sheet_rho = 1.0 / (sigma * thick_m)

        # Synthetic voltage grid with smooth gradient
        x = np.linspace(0, 1, nx)
        y = np.linspace(0, 1, ny)
        xx, yy = np.meshgrid(x, y, indexing='ij')
        vgrid = 3.3 * (1 - xx) + 0.5 * np.sin(2 * np.pi * yy)

        def _compute():
            dvdx, dvdy = np.gradient(vgrid, dx, dy)
            jgrid = np.sqrt(dvdx**2 + dvdy**2) / sheet_rho
            pgrid = jgrid**2 * sheet_rho
            return jgrid, pgrid

        benchmark(_compute)

    @pytest.mark.benchmark
    @pytest.mark.parametrize("n_nodes", [1000, 5000, 20000])
    def test_spsolve_threshold(self, benchmark, n_nodes):
        """Benchmark the direct / iterative solver crossover threshold."""
        from scipy.sparse import diags as spdiags
        from scipy.sparse.linalg import spsolve

        # Create a simple 1D Laplacian with Dirichlet BCs
        n = int(np.sqrt(n_nodes))
        main_diag = 2.0 * np.ones(n)
        off_diag = -1.0 * np.ones(n - 1)
        G = spdiags(
            [off_diag, main_diag, off_diag],
            [-1, 0, 1], n, n,
            format='csr',
        )
        b = np.ones(n)
        b[0] = b[-1] = 0.0

        benchmark(spsolve, G, b)
