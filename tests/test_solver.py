import unittest
import numpy as np
from shapely.geometry import box, Polygon

from simsuite.pi.mesher import PIMesher
from simsuite.pi.solver import PISolver
from simsuite.pi.net_extractor import NetExtraction, NetCopperLayer, NetExtractor
from simsuite.pi.power_tree import PowerTreeDetector, PowerRail, SourceAssignment, LoadAssignment
from simsuite.core.board import BoardData, LayerInfo


def _make_mock_extraction(net_name: str = "VCC") -> NetExtraction:
    layers = [
        NetCopperLayer(layer_id=3, name="F.Cu", thickness_mm=0.035, copper_polygon=box(1, 1, 9, 9)),
    ]
    return NetExtraction(
        net_name=net_name,
        layers=layers,
        pad_positions_mm=[(5, 5, "1"), (8, 8, "2")],
        n_pads=2,
    )


class MockBoard:
    def __init__(self):
        self._layers = [LayerInfo("F.Cu", 3, 0.035, True)]
        self._nets = []

    @property
    def stackup(self):
        return self._layers

    @property
    def copper_layers(self):
        return self._layers

    def board_bounds_mm(self):
        return (0, 0, 10, 10)

    def get_zone_polygons_for_net(self, name, lid):
        if name == "VCC" and lid == 3:
            return [box(1, 1, 9, 9)]
        return []

    def get_pads_for_net(self, name):
        from simsuite.core.board import PadInfo
        if name == "VCC":
            return [
                PadInfo("1", 5, 5, "VCC"),
                PadInfo("2", 8, 8, "VCC"),
            ]
        return []

    def get_tracks_for_net(self, name):
        return []

    def get_zones_for_net(self, name):
        return []

    @property
    def tracks(self):
        return []

    @property
    def vias(self):
        return []

    @property
    def zones(self):
        return []

    @property
    def nets(self):
        return []


class TestPIMesher(unittest.TestCase):
    def setUp(self):
        self.extraction = _make_mock_extraction()

    def test_mesh_creates_grid(self):
        mesher = PIMesher(self.extraction, cell_size_mm=1.0)
        mesher.mesh()
        self.assertGreater(mesher.nx, 1)
        self.assertGreater(mesher.ny, 1)

    def test_mesh_creates_grids_for_all_layers(self):
        mesher = PIMesher(self.extraction, cell_size_mm=1.0)
        mesher.mesh()
        for layer in self.extraction.layers:
            grid = mesher.get_grid(layer.layer_id)
            self.assertIsNotNone(grid)
            self.assertEqual(grid.shape, (mesher.nx, mesher.ny))

    def test_conductance_matrix_built(self):
        mesher = PIMesher(self.extraction, cell_size_mm=1.0)
        mesher.mesh()
        G, n_active, node_map = mesher.build_conductance_matrix(source_layer=3)
        self.assertGreater(n_active, 0)
        self.assertIsNotNone(G)

    def test_conductance_matrix_symmetric(self):
        mesher = PIMesher(self.extraction, cell_size_mm=1.0)
        mesher.mesh()
        G, n_active, _ = mesher.build_conductance_matrix(source_layer=3)
        diff = (G - G.T).multiply(1).sum()
        self.assertAlmostEqual(diff, 0, places=10)

    def test_empty_polygon(self):
        empty = NetCopperLayer(layer_id=3, name="F.Cu", thickness_mm=0.035, copper_polygon=Polygon())
        ext = NetExtraction(net_name="empty", layers=[empty])
        mesher = PIMesher(ext, cell_size_mm=1.0)
        mesher.mesh()
        grid = mesher.get_grid(3)
        self.assertIsNotNone(grid)
        self.assertEqual(np.count_nonzero(grid), 0)


class TestPISolver(unittest.TestCase):
    def test_solve_no_copper(self):
        empty = NetCopperLayer(layer_id=3, name="F.Cu", thickness_mm=0.035, copper_polygon=Polygon())
        ext = NetExtraction(net_name="empty", layers=[empty])
        board = MockBoard()
        from simsuite.pi.net_extractor import NetExtractor
        net_extractor = NetExtractor(board)

        class FakeNetExtractor:
            def extract(self, name):
                return ext

        solver = PISolver(board, FakeNetExtractor(), cell_size_mm=1.0)
        with self.assertRaises(RuntimeError):
            solver.solve(net_name="empty")

    def test_solve_basic(self):
        extraction = _make_mock_extraction()
        board = MockBoard()

        class FakeNetExtractor:
            def extract(self, name):
                return extraction

        solver = PISolver(board, FakeNetExtractor(), cell_size_mm=1.0)
        results = solver.solve(
            net_name="VCC",
            voltage_sources=[(5, 5, 3.3)],
            ground_nodes=[(8, 8)],
        )
        self.assertIsNotNone(results)
        self.assertGreater(results.n_nodes, 0)
        self.assertAlmostEqual(results.v_max, 3.3, places=1)
        self.assertAlmostEqual(results.v_min, 0.0, places=1)
        self.assertIsNotNone(results.current_density)

        vgrid = results.voltage_grid[3]
        self.assertTrue(np.isnan(vgrid[0, 0]))
        self.assertTrue(np.isnan(vgrid[-1, -1]))
        self.assertTrue(np.isfinite(vgrid).any())

    def test_solve_rejects_off_copper_bcs(self):
        extraction = _make_mock_extraction()
        board = MockBoard()

        class FakeNetExtractor:
            def extract(self, name):
                return extraction

            def find_copper_for_pad(self, net_name, px_mm, py_mm):
                return None

        solver = PISolver(board, FakeNetExtractor(), cell_size_mm=1.0)
        with self.assertRaises(RuntimeError):
            solver.solve(
                net_name="VCC",
                voltage_sources=[(-5.0, -5.0, 3.3)],
                ground_nodes=[(-4.0, -4.0)],
            )

    def test_solve_with_loads(self):
        extraction = _make_mock_extraction()
        board = MockBoard()

        class FakeNetExtractor:
            def extract(self, name):
                return extraction

        solver = PISolver(board, FakeNetExtractor(), cell_size_mm=1.0)
        results = solver.solve(
            net_name="VCC",
            voltage_sources=[(5, 5, 3.3)],
            current_loads=[(8, 8, 0.5)],
            ground_nodes=[],
        )
        self.assertIsNotNone(results)
        self.assertGreater(results.n_nodes, 0)

    def test_solve_no_bcs_falls_back(self):
        extraction = _make_mock_extraction()
        board = MockBoard()

        class FakeNetExtractor:
            def extract(self, name):
                return extraction

        solver = PISolver(board, FakeNetExtractor(), cell_size_mm=1.0)
        results = solver.solve(net_name="VCC", voltage_sources=None, ground_nodes=None)
        self.assertIsNotNone(results)
        self.assertGreater(results.n_nodes, 0)

    def test_solve_small_cell_boundary_pad(self):
        extraction = _make_mock_extraction()
        board = MockBoard()

        class FakeNetExtractor:
            def extract(self, name):
                return extraction

        for cell_size in (0.3, 0.5, 0.7, 0.9, 1.0):
            solver = PISolver(board, FakeNetExtractor(), cell_size_mm=cell_size)
            results = solver.solve(
                net_name="VCC",
                voltage_sources=[(1.01, 5.0, 3.3)],
                ground_nodes=[(8.99, 5.0)],
            )
            self.assertIsNotNone(results)
            self.assertAlmostEqual(results.v_max, 3.3, places=1)
            self.assertAlmostEqual(results.v_min, 0.0, places=1)


class TestPowerTree(unittest.TestCase):
    def test_net_voltage_guess(self):
        from simsuite.pi.power_tree import PowerTreeDetector
        self.assertEqual(PowerTreeDetector._guess_voltage("3V3"), 3.3)
        self.assertEqual(PowerTreeDetector._guess_voltage("VCC3V3"), 3.3)
        self.assertEqual(PowerTreeDetector._guess_voltage("5V"), 5.0)
        self.assertEqual(PowerTreeDetector._guess_voltage("GND"), 0.0)
        self.assertIsNone(PowerTreeDetector._guess_voltage("SOME_SIGNAL"))


class TestNetExtractor(unittest.TestCase):
    def test_extraction_creation(self):
        ext = _make_mock_extraction("3V3")
        self.assertEqual(ext.net_name, "3V3")
        self.assertEqual(len(ext.layers), 1)
        self.assertEqual(ext.n_pads, 2)
        self.assertEqual(len(ext.pad_positions_mm), 2)


class TestThermalSolver(unittest.TestCase):
    def test_thermal_coupled_solve(self):
        from simsuite.pi.thermal import PIThermalSolver
        extraction = _make_mock_extraction()
        board = MockBoard()

        class FakeNetExtractor:
            def extract(self, name):
                return extraction
            def find_copper_for_pad(self, net_name, px_mm, py_mm):
                return 3

        thermal_solver = PIThermalSolver(board, FakeNetExtractor(), ambient_c=25.0)
        results = thermal_solver.solve_coupled(
            net_name="VCC",
            voltage_sources=[(5, 5, 3.3)],
            ground_nodes=[(8, 8)],
            cell_size_mm=1.0,
            max_iter=3,
        )
        self.assertIsNotNone(results)
        self.assertTrue(results.converged or results.n_iterations > 0)
        self.assertGreaterEqual(results.t_max, 25.0)
        self.assertIn(3, results.temperature_grid)
        self.assertEqual(results.temperature_grid[3].shape, results.pi_results.voltage_grid[3].shape)

    def test_temperature_increases_resistance(self):
        from simsuite.pi.thermal import PIThermalSolver
        from simsuite.pi.solver import PISolver
        extraction = _make_mock_extraction()
        board = MockBoard()

        class FakeNetExtractor:
            def extract(self, name):
                return extraction
            def find_copper_for_pad(self, net_name, px_mm, py_mm):
                return 3

        # 5 mV keeps the pour in a physically sane regime (~9 A, ~45 mW,
        # delta-T ~ 35 C). At 3.3 V the pour carries ~5900 A -> ~19 kW,
        # T_max pins at the solver's 500 C clamp, and the coupled-vs-
        # isothermal comparison becomes vacuous (see skill reference
        # electro-thermal-test-debugging).
        volts = 0.005
        # Isothermal
        solver = PISolver(board, FakeNetExtractor(), cell_size_mm=1.0)
        iso_results = solver.solve(
            net_name="VCC",
            voltage_sources=[(5, 5, volts)],
            ground_nodes=[(8, 8)],
        )

        # Coupled
        thermal_solver = PIThermalSolver(board, FakeNetExtractor(), ambient_c=20.0, h_convection=10.0)
        coupled_results = thermal_solver.solve_coupled(
            net_name="VCC",
            voltage_sources=[(5, 5, volts)],
            ground_nodes=[(8, 8)],
            cell_size_mm=1.0,
            max_iter=5,
        )

        self.assertGreater(coupled_results.t_max, 20.0)
        self.assertLess(coupled_results.pi_results.i_total, iso_results.i_total)


if __name__ == "__main__":
    unittest.main()

