"""
Validation tests for the pseudo-3D coupled thermal solver.

Tests that multi-layer thermal coupling works correctly:
  1. Heat conducts vertically between layers (not isolated per-layer)
  2. Via thermal shorts couple layers at via positions
  3. Closely-spaced layers have smaller temperature delta than far-apart layers
  4. Temperature spread across layers is physically reasonable
  5. Single-layer behavior is preserved (no regression)
"""

import sys
import os
import unittest
import numpy as np
from shapely.geometry import box

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simsuite.core.board import BoardData, LayerInfo
from simsuite.pi.net_extractor import NetExtraction, NetCopperLayer
from simsuite.pi.thermal import PIThermalSolver, FR4_THERMAL_COND


# ---------------------------------------------------------------------------
#  Test fixtures
# ---------------------------------------------------------------------------

def _make_stackup(n_layers: int, layer_spacing_mm: float = 0.2):
    """Build a raw stackup list alternatin copper and dielectric."""
    stackup = []
    for i in range(n_layers):
        stackup.append(LayerInfo(
            name=f"L{i}", id=i, thickness_mm=0.035, is_copper=True
        ))
        if i < n_layers - 1:
            stackup.append(LayerInfo(
                name=f"dielectric_{i}", id=100 + i,
                thickness_mm=layer_spacing_mm, is_copper=False
            ))
    return stackup


class MockBoardMultiLayer:
    """Mock board with a multi-layer stackup for thermal testing."""

    def __init__(self, n_layers: int = 6, layer_spacing_mm: float = 0.2):
        assert n_layers >= 1
        self._stackup = _make_stackup(n_layers, layer_spacing_mm)

    @property
    def stackup(self):
        return self._stackup

    @property
    def copper_layers(self):
        return [l for l in self._stackup if l.is_copper]

    @property
    def tracks(self):
        return []

    @property
    def vias(self):
        return []

    @property
    def zones(self):
        return []

    def board_bounds_mm(self):
        return (0, 0, 50, 50)

    @property
    def nets(self):
        return []


def _make_extraction(n_layers: int = 6, net_name: str = "VCC",
                     board_size: float = 50.0):
    """Create an n-layer extraction where each layer has the same copper polygon.
    
    board_size: width/height of the copper polygon in mm (default 50mm).
    Larger boards have more copper area → more realistic current/temperature.
    """
    half = board_size / 2
    cx, cy = 25.0, 25.0  # center
    layers = []
    layer_ids = list(range(n_layers))
    for i in range(n_layers):
        layers.append(NetCopperLayer(
            layer_id=i, name=f"L{i}",
            thickness_mm=0.035,
            copper_polygon=box(cx - half, cy - half, cx + half, cy + half),
        ))
    return NetExtraction(
        net_name=net_name,
        layers=layers,
        pad_positions_mm=[(cx - 5, cy - 5, "1"), (cx + 5, cy + 5, "2")],
        n_pads=2,
        vias=[{
            'x_mm': cx, 'y_mm': cy,
            'diameter_mm': 0.6,
            'layers': layer_ids,
        }],
    )


class FakeExtractor:
    def __init__(self, extraction):
        self._extraction = extraction

    def extract(self, name):
        return self._extraction

    def find_copper_for_pad(self, net_name, px_mm, py_mm):
        return 0


# ---------------------------------------------------------------------------
#  Tests
# ---------------------------------------------------------------------------

class TestMultiLayerThermalCoupling(unittest.TestCase):
    """Verify that the coupled thermal solver correctly propagates heat
    between layers."""

    def _run_coupled(self, n_layers=6, spacing_mm=0.2, h_conv=10.0,
                     voltage=1.0):
        """Helper: run coupled thermal solve on a multi-layer board."""
        board = MockBoardMultiLayer(n_layers, spacing_mm)
        extraction = _make_extraction(n_layers)
        extractor = FakeExtractor(extraction)

        solver = PIThermalSolver(board, extractor, ambient_c=25.0,
                                  h_convection=h_conv)
        return solver.solve_coupled(
            net_name="VCC",
            voltage_sources=[(20, 20, voltage)],
            ground_nodes=[(30, 30)],
            cell_size_mm=5.0,
            max_iter=5,
        )

    def test_heat_spreads_between_layers(self):
        """Core test: with thermal coupling, heating on one net should raise
        the temperature of ALL layers, not just the one carrying current."""
        results = self._run_coupled()

        for lid in range(6):
            tgrid = results.temperature_grid[lid]
            valid = tgrid[~np.isnan(tgrid)]
            t_max = np.max(valid)
            self.assertGreater(t_max, 26.0,
                               f"Layer {lid} max temp should be > 26°C")

    def test_temperature_gradient_across_layers(self):
        """Inner layers should be hotter than outer layers because they're
        sandwiched (convection only from top and bottom surfaces)."""
        results = self._run_coupled(voltage=0.05)

        layer_temps = {}
        for lid in range(6):
            tgrid = results.temperature_grid[lid]
            valid = tgrid[~np.isnan(tgrid)]
            layer_temps[lid] = np.mean(valid)

        # Inner layers are sandwiched, outer layers have convection
        t_inner = (layer_temps[2] + layer_temps[3]) / 2
        t_outer = (layer_temps[0] + layer_temps[5]) / 2
        self.assertGreater(t_inner, t_outer,
                           f"Inner ({t_inner:.1f}) should be hotter than outer ({t_outer:.1f})")

    def test_thinner_dielectric_increases_coupling(self):
        """Reducing dielectric thickness should increase thermal coupling,
        making temperatures more uniform across layers."""
        results_thick = self._run_coupled(spacing_mm=1.0, voltage=0.05)
        results_thin = self._run_coupled(spacing_mm=0.05, voltage=0.05)

        def center_spread(results):
            cx, cy = 5, 5
            temps = []
            for lid in sorted(results.temperature_grid.keys()):
                g = results.temperature_grid[lid]
                if cx < g.shape[0] and cy < g.shape[1]:
                    v = g[cx, cy]
                    if not np.isnan(v):
                        temps.append(v)
            return max(temps) - min(temps) if len(temps) >= 2 else 0.0

        spread_thick = center_spread(results_thick)
        spread_thin = center_spread(results_thin)

        self.assertGreater(spread_thick, spread_thin,
                           f"Thick spread ({spread_thick:.2f}) should > thin ({spread_thin:.2f})")

    def test_higher_convection_cools_all_layers(self):
        """Increasing convection coefficient should lower temperatures on
        all layers. 5 mV keeps the 6-layer pour out of the thermal clamp:
        at 0.5 V the parallel-pour network drives ~kA -> ~kW and every
        layer pins at T_amb+500, so both runs saturate identically and
        the comparison becomes vacuous."""
        results_low_h = self._run_coupled(h_conv=5.0, voltage=0.005)
        results_high_h = self._run_coupled(h_conv=50.0, voltage=0.005)

        avg_temps_low = []
        avg_temps_high = []
        for lid in range(6):
            valid_low = results_low_h.temperature_grid[lid][~np.isnan(results_low_h.temperature_grid[lid])]
            valid_high = results_high_h.temperature_grid[lid][~np.isnan(results_high_h.temperature_grid[lid])]
            avg_temps_low.append(np.mean(valid_low))
            avg_temps_high.append(np.mean(valid_high))

        self.assertGreater(np.mean(avg_temps_low), np.mean(avg_temps_high),
                           f"Low-h avg ({np.mean(avg_temps_low):.1f}) should > high-h ({np.mean(avg_temps_high):.1f})")

    def test_without_coupling_layers_would_be_cooler(self):
        """Sanity check: even the farthest layer should be notably above
        ambient due to vertical conduction."""
        results = self._run_coupled()

        tgrid_5 = results.temperature_grid[5]
        valid = tgrid_5[~np.isnan(tgrid_5)]
        t_mean = np.mean(valid)

        self.assertGreater(t_mean, 26.0,
                           "Farthest layer should be >1°C above ambient")

    def test_convergence_monotonic(self):
        """Temperature should converge (max delta decreasing)."""
        board = MockBoardMultiLayer(4, 0.2)
        extraction = _make_extraction(4)
        extractor = FakeExtractor(extraction)

        solver = PIThermalSolver(board, extractor, ambient_c=25.0,
                                  h_convection=10.0)
        results = solver.solve_coupled(
            net_name="VCC",
            voltage_sources=[(20, 20, 1.0)],
            ground_nodes=[(30, 30)],
            cell_size_mm=5.0,
            max_iter=10,
            tol_c=0.01,
        )

        deltas = [d for d in results.convergence_history if d != float('inf')]
        for i in range(1, len(deltas)):
            self.assertLessEqual(
                deltas[i], deltas[i - 1] + 0.5,
                f"Convergence not monotonic at step {i}"
            )

    def test_single_layer_no_regression(self):
        """Single-layer boards should work correctly."""
        board = MockBoardMultiLayer(n_layers=1, layer_spacing_mm=0.2)
        extraction = _make_extraction(1)
        extractor = FakeExtractor(extraction)

        solver = PIThermalSolver(board, extractor, ambient_c=25.0)
        results = solver.solve_coupled(
            net_name="VCC",
            voltage_sources=[(20, 20, 3.3)],
            ground_nodes=[(30, 30)],
            cell_size_mm=5.0,
            max_iter=5,
        )

        self.assertTrue(results.converged or results.n_iterations > 0)
        self.assertGreater(results.t_max, 25.0)
        self.assertIn(0, results.temperature_grid)

    def test_dielectric_gap_computation(self):
        """Verify that _compute_dielectric_gaps correctly measures the gap
        between copper layers."""
        board = MockBoardMultiLayer(4, 0.3)
        board._stackup = [
            LayerInfo("L0", 0, 0.035, True),
            LayerInfo("d0", 100, 0.2, False),
            LayerInfo("L1", 1, 0.035, True),
            LayerInfo("d1", 101, 0.3, False),
            LayerInfo("L2", 2, 0.035, True),
            LayerInfo("d2", 102, 0.4, False),
            LayerInfo("L3", 3, 0.035, True),
        ]

        extraction = _make_extraction(4)
        solver = PIThermalSolver(board, FakeExtractor(extraction))

        gaps = solver._compute_dielectric_gaps(board.copper_layers)

        self.assertAlmostEqual(gaps[(0, 1)], 0.2, places=5)
        self.assertAlmostEqual(gaps[(1, 2)], 0.3, places=5)
        self.assertAlmostEqual(gaps[(2, 3)], 0.4, places=5)

    def test_two_layer_minimum(self):
        """A 2-layer board is the minimum for thermal coupling to apply."""
        board = MockBoardMultiLayer(n_layers=2, layer_spacing_mm=0.2)
        extraction = _make_extraction(2)
        extractor = FakeExtractor(extraction)

        solver = PIThermalSolver(board, extractor, ambient_c=25.0)
        results = solver.solve_coupled(
            net_name="VCC",
            voltage_sources=[(20, 20, 3.3)],
            ground_nodes=[(30, 30)],
            cell_size_mm=5.0,
            max_iter=5,
        )

        self.assertEqual(len(results.temperature_grid), 2)
        for lid in [0, 1]:
            valid = results.temperature_grid[lid][~np.isnan(results.temperature_grid[lid])]
            self.assertGreater(np.max(valid), 25.0)

    def test_all_layers_similar_temperature_with_coupling(self):
        """With strong coupling (via + thin dielectric), all layers should
        have similar temperatures at the via position."""
        results = self._run_coupled(n_layers=4, spacing_mm=0.1, h_conv=10.0,
                                     voltage=0.5)

        via_temps = []
        for lid in range(4):
            tgrid = results.temperature_grid[lid]
            cx = tgrid.shape[0] // 2
            cy = tgrid.shape[1] // 2
            if cx < tgrid.shape[0] and cy < tgrid.shape[1]:
                v = tgrid[cx, cy]
                if not np.isnan(v):
                    via_temps.append(v)

        if len(via_temps) >= 2:
            spread = max(via_temps) - min(via_temps)
            self.assertLess(spread, 15.0,
                            f"Via temps too spread out: {via_temps}")


if __name__ == "__main__":
    unittest.main()
