"""Analytical validation of the coupled electro-thermal solver.

Each test compares ``PIThermalSolver._solve_coupled_layers`` against a
closed-form or exactly-assembled reference for a case small enough to
solve by hand.  The solver carries a +1e-10 diagonal regularization, so
absolute temperature tolerances are 1e-3 K (observed errors ~2e-4 K).

References
----------
T1  single layer, uniform power, convection both faces:
        T = T_amb + pg / (2 h)                       (exact)
T2  two identical layers, uniform power each:
        T = T_amb + pg / h                           (exact)
T2b two layers, power only in top: 2x2 per-column
    analytic series-parallel solution
T3  non-uniform power: total convected loss == total injected power
T4  linearity: doubling power doubles every temperature rise
T5  two-cell row: 2x2 nodal analytic solution
T6  mirrored power -> mirrored temperature field
T7  non-square cells (dx != dy): lateral conductance orientation.
    Regression test for the axis transposition fixed 2026-12-10: the
    east block (axis-1 steps) must use k*t*dx/dy and the south block
    (axis-0 steps) k*t*dy/dx — the same convention as mesher.py.
"""
from __future__ import annotations

import numpy as np

from simsuite.pi.thermal import PIThermalSolver

T_AMB = 25.0
A_CELL = 1e-6          # 1 mm x 1 mm cell area, m^2
K_CU = 385.0           # W/(m K)
THICK = 0.035          # mm copper thickness


class _StubMesh:
    """Minimal mesh stub: full copper, square-or-rect cells."""

    def __init__(self, nx: int, ny: int, dx_mm: float = 1.0, dy_mm: float = 1.0):
        self.nx = nx
        self.ny = ny
        self.dx_mm = dx_mm
        self.dy_mm = dy_mm
        self.x0 = 0.0
        self.y0 = 0.0

    def get_grid(self, layer_id: int) -> np.ndarray:
        return np.ones((self.nx, self.ny))


def _thermal(nx, ny, layers=(0,), h=10.0, t_amb=T_AMB, thick=THICK,
             power=None, dx=1.0, dy=1.0):
    """Run the layered thermal solve with stubbed board/mesh state."""
    solver = PIThermalSolver.__new__(PIThermalSolver)
    solver._board = None
    solver._extractor = None
    solver._ambient_c = t_amb
    solver._h_convection = h
    solver._iterations = []
    mesh = _StubMesh(nx, ny, dx, dy)
    layer_ids = list(layers)
    thick_map = {lid: thick for lid in layer_ids}
    if power is None:
        power = {lid: np.full((nx, ny), 200.0) for lid in layer_ids}
    return solver._solve_coupled_layers(power, layer_ids, thick_map, {}, mesh)


class TestThermalAnalytical:
    def test_single_layer_uniform_exact(self):
        """T1: T = T_amb + pg/(2h) for one layer cooled on both faces."""
        grids = _thermal(10, 10, power={0: np.full((10, 10), 200.0)})
        exact = T_AMB + 200.0 / (2 * 10.0)
        assert abs(grids[0].mean() - exact) < 1e-3

    def test_two_layer_symmetric_exact(self):
        """T2: two layers each dissipating pg, cooled on outer faces."""
        pg = np.full((10, 10), 200.0)
        grids = _thermal(10, 10, layers=(0, 1), power={0: pg, 1: pg})
        exact = T_AMB + 200.0 / 10.0
        assert abs(grids[0].mean() - exact) < 1e-3

    def test_two_layer_asymmetric_analytic(self):
        """T2b: power only in the top layer; per-column 2x2 analytic."""
        pg_top = np.full((2, 2), 200.0)
        grids = _thermal(2, 2, layers=(0, 1), power={0: pg_top, 1: np.zeros((2, 2))})
        # Analytic per-column: top node P + (Tb-Tt)/Rd + h(Tamb-Tt) = 0 ...
        # solved in the audit session: Tt=35.033223, Tb=34.966777.
        assert abs(grids[0].mean() - 35.033223) < 1e-3
        assert abs(grids[1].mean() - 34.966777) < 1e-3

    def test_global_power_conservation(self):
        """T3: non-uniform power — injected == convected."""
        rng = np.random.default_rng(7)
        pg = rng.uniform(0.0, 500.0, (10, 10))
        grids = _thermal(10, 10, power={0: pg})
        p_in = float((pg * A_CELL).sum())
        p_out = float((10.0 * A_CELL * (grids[0] - T_AMB) * 2).sum())
        assert abs(p_in - p_out) / p_in < 1e-4

    def test_linearity(self):
        """T4: doubling every power density doubles every temperature rise."""
        rng = np.random.default_rng(7)
        pg = rng.uniform(0.0, 500.0, (10, 10))
        g1 = _thermal(10, 10, power={0: pg})
        g2 = _thermal(10, 10, power={0: 2 * pg})
        dt1 = g1[0] - T_AMB
        dt2 = g2[0] - T_AMB
        mask = ~np.isnan(dt1)
        assert np.abs(2 * dt1[mask] - dt2[mask]).max() < 1e-8

    def test_two_cell_row_analytic(self):
        """T5: two cells in a row, one heated — 2x2 nodal analytic."""
        grids = _thermal(2, 1, power={0: np.array([[200.0], [0.0]])})
        gl = K_CU * THICK * 1e-3            # lateral conductance, W/K
        hc = 2 * 10.0 * A_CELL             # two convection faces per node
        p = 200.0 * A_CELL
        t0 = T_AMB + p * (gl + hc) / (hc * (2 * gl + hc))
        t1 = (gl * t0 + hc * T_AMB) / (gl + hc)
        assert abs(grids[0][0, 0] - t0) < 1e-3
        assert abs(grids[0][1, 0] - t1) < 1e-3

    def test_mirror_symmetry(self):
        """T6: mirrored power distribution -> mirrored temperature."""
        pg = np.zeros((10, 1))
        pg[2, 0] = 300.0
        pg[7, 0] = 300.0
        grids = _thermal(10, 1, power={0: pg})
        row = grids[0][:, 0]
        assert np.abs(row - row[::-1]).max() < 1e-9

    def test_non_square_cell_orientation(self):
        """T7: dx != dy — lateral conductances must follow the step axis.

        Axis-0 steps (spacing dx, face dy) use k*t*dy/dx; axis-1 steps
        (spacing dy, face dx) use k*t*dx/dy.  Before the 2026-12-10 fix
        the two were swapped; this test pins the corrected orientation
        against an exactly-assembled 4-node reference.
        """
        dx_m, dy_m = 2e-3, 1e-3
        cell_area = dx_m * dy_m
        h_cell = 2 * 10.0 * cell_area       # two faces, single layer
        p = 100.0 * cell_area

        def reference(g_axis0: float, g_axis1: float) -> np.ndarray:
            k = np.zeros((4, 4))
            b = np.zeros(4)
            idx = {(0, 0): 0, (1, 0): 1, (0, 1): 2, (1, 1): 3}
            for (_i, _j), n in idx.items():
                k[n, n] += h_cell
                b[n] += h_cell * T_AMB
            b[0] += p
            links = [((0, 0), (1, 0), g_axis0), ((0, 1), (1, 1), g_axis0),
                     ((0, 0), (0, 1), g_axis1), ((1, 0), (1, 1), g_axis1)]
            for (a, c, g) in links:
                na, nb = idx[a], idx[c]
                k[na, na] += g
                k[nb, nb] += g
                k[na, nb] -= g
                k[nb, na] -= g
            return np.linalg.solve(k, b) - T_AMB

        g_ok = K_CU * THICK * 1e-3 * (dy_m / dx_m)   # axis-0: k t dy/dx
        g_ok1 = K_CU * THICK * 1e-3 * (dx_m / dy_m)  # axis-1: k t dx/dy
        t_correct = reference(g_ok, g_ok1)
        t_transposed = reference(g_ok1, g_ok)

        grids = _thermal(2, 2, dx=2.0, dy=1.0,
                         power={0: np.array([[100.0, 0.0], [0.0, 0.0]])})
        dt = grids[0] - T_AMB
        sol = np.array([dt[0, 0], dt[1, 0], dt[0, 1]])
        err_correct = np.abs(sol - t_correct[:3]).max()
        err_transposed = np.abs(sol - t_transposed[:3]).max()
        assert err_correct < 1e-4
        assert err_correct < err_transposed
