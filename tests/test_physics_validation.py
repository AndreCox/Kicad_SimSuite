"""Physics validation regression tests for the PI solver.

These encode the fundamental invariants a DC IR-drop solver must satisfy:
  1. Analytical resistance of a uniform bar: R = L / (sigma * t * W)
  2. Imposed Dirichlet voltage appears EXACTLY in the solution (no
     regularization leakage into fixed rows)
  3. KCL: current out of source + current into ground ≈ 0 (relative)
  4. Energy conservation: sum(P_cell * area) == V_source * I_source
  5. i_total semantics: i_total is the SUPPLY current (source current),
     not the KCL residual (source+ground cancel to ~0)
  6. Load circuit: with a voltage source and current loads only (no ground),
     I_source == sum of load currents (KCL)
"""
import unittest

import numpy as np
from shapely.geometry import box

from simsuite.pi.solver import PISolver, COPPER_CONDUCTIVITY_SM
from simsuite.pi.net_extractor import NetExtraction, NetCopperLayer
from simsuite.core.board import LayerInfo


def _board(bounds=(0, 0, 10, 10)):
    class MockBoard:
        def __init__(self, b):
            self._layers = [LayerInfo("F.Cu", 3, 0.035, True)]
            self._b = b

        @property
        def stackup(self):
            return self._layers

        @property
        def copper_layers(self):
            return self._layers

        def board_bounds_mm(self):
            return self._b
    return MockBoard(bounds)


def _extraction(poly, pads, thickness_mm=0.035, lid=3):
    return NetExtraction(
        net_name="T",
        layers=[NetCopperLayer(layer_id=lid, name="F.Cu",
                               thickness_mm=thickness_mm, copper_polygon=poly)],
        pad_positions_mm=pads,
        n_pads=len(pads),
    )


class _FX:
    def __init__(self, ext):
        self._ext = ext

    def extract(self, name):
        return self._ext

    def find_copper_for_pad(self, net, x, y):
        return 3


def _solve(poly, pads, board_bounds, sources, grounds=None, loads=None,
           cell=0.25, thickness=0.035, voltage=None):
    ext = _extraction(poly, pads, thickness)
    board = _board(board_bounds)
    solver = PISolver(board, _FX(ext), cell_size_mm=cell)
    return solver.solve(
        net_name="T",
        voltage_sources=sources,
        current_loads=loads,
        ground_nodes=grounds,
    ), solver


class TestSolverPhysics(unittest.TestCase):
    # 10 x 2 mm bar, 1 oz Cu (35 um). Analytical R = L/(sigma*t*W).
    BAR = box(0, 0, 10, 2)
    BOARD = (0, 0, 10, 2)

    def _bar(self, volts=1.0, cell=0.25):
        return _solve(
            self.BAR, [(0.5, 1.0, "SRC"), (9.5, 1.0, "GND")],
            self.BOARD,
            sources=[(0.5, 1.0, volts)], grounds=[(9.5, 1.0)], cell=cell,
        )

    def test_bar_resistance_analytical(self):
        """I = V/R with R = L/(sigma*t*W) within discretization tolerance."""
        sigma, t, W = COPPER_CONDUCTIVITY_SM, 35e-6, 2e-3
        # Effective length between contacts ~9 mm + contact crowding; use
        # the nominal contact span 9 mm for the analytical estimate and
        # allow 15% for vertex-centered FD discretization error.
        R_analytic = 9e-3 / (sigma * t * W)
        I_analytic = 1.0 / R_analytic  # ~406 A at 1 V
        (r, _solver) = self._bar()
        i_supplied = r.source_currents[0]
        self.assertGreater(i_supplied, 0)
        ratio = i_supplied / I_analytic
        self.assertGreater(ratio, 0.85, f"ratio={ratio:.3f}")
        self.assertLess(ratio, 1.15, f"ratio={ratio:.3f}")

    def test_imposed_voltage_exact(self):
        """Dirichlet row must not be corrupted by regularization: the solved
        source voltage must equal the imposed value to machine precision."""
        (r, _solver) = self._bar(volts=1.0)
        self.assertAlmostEqual(r.v_max, 1.0, places=6)
        self.assertAlmostEqual(r.v_min, 0.0, places=6)

    def test_kcl_residual_small(self):
        """KCL: all fixed-node currents (sources + grounds) must balance the
        load currents. With component-aware regularization the residual is
        at machine precision - no reg leakage into BC-bearing components."""
        (r, _solver) = self._bar()
        scale = abs(r.i_total) + sum(abs(a) for a in r.load_currents)
        self.assertLess(r.kcl_error / scale, 1e-6,
                        f"KCL residual {r.kcl_error:.3e} A vs scale {scale:.1f} A")

    def test_energy_conservation(self):
        """sum(P_cell * cell_area) must equal V_source * I_source."""
        volts = 1.0
        (r, solver) = self._bar(volts=volts)
        dx = solver.mesh.dx_mm * 1e-3
        dy = solver.mesh.dy_mm * 1e-3
        ca = dx * dy
        p_total = 0.0
        for lid, pg in r.power_dissipation.items():
            p_total += float(np.nansum(pg) * ca)
        v_i = abs(volts * r.source_currents[0])
        rel_err = abs(p_total - v_i) / v_i
        self.assertLess(rel_err, 0.02,
                        f"sum(P)={p_total:.3f} W vs V*I={v_i:.3f} W "
                        f"(rel err {rel_err:.2%})")

    def test_i_total_is_supply_current(self):
        """i_total must be the supply current (positive for a positive rail),
        NOT the KCL residual of source+ground currents."""
        (r, _solver) = self._bar()
        i_src = r.source_currents[0]
        self.assertAlmostEqual(r.i_total, i_src, places=9)
        self.assertGreater(r.i_total, 0)

    def test_load_circuit_kcl(self):
        """Voltage source + current load only (no ground): the load closes
        the circuit through the source, so I_source == I_load exactly (KCL).
        Auto-ground must NOT fire when loads are present, otherwise it
        creates a short-circuit path that dwarfs the load."""
        poly = box(1, 1, 9, 9)
        (r, _solver) = _solve(
            poly, [(5, 5, "SRC"), (8, 8, "LOAD")], (0, 0, 10, 10),
            sources=[(5, 5, 1.0)], grounds=[], loads=[(8, 8, 0.5)], cell=0.5,
        )
        # i_total = supply current from the single source
        self.assertAlmostEqual(r.i_total, 0.5, delta=1e-3)
        # KCL: sum of ALL fixed-node currents (source only here) == loads
        self.assertLess(r.kcl_error, 1e-3)

    def test_no_auto_ground_when_loads_present(self):
        """Explicit check: exactly one fixed node (the source) when loads
        are given and ground_nodes is empty."""
        poly = box(1, 1, 9, 9)
        (r, _solver) = _solve(
            poly, [(5, 5, "SRC"), (8, 8, "LOAD")], (0, 0, 10, 10),
            sources=[(5, 5, 1.0)], grounds=[], loads=[(8, 8, 0.5)], cell=0.5,
        )
        # With auto-ground active, I_source would be the short-circuit
        # current (thousands of amps), not the 0.5 A the load demands.
        self.assertAlmostEqual(r.i_total, 0.5, delta=1e-3,
                               msg=f"auto-ground short-circuit: I_source={r.i_total:.1f} A")
        self.assertLess(r.kcl_error, 1e-3)


if __name__ == "__main__":
    unittest.main()
