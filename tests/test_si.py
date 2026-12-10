import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from simsuite.core.board import LayerInfo, NetInfo, is_power_net_name
from simsuite.si.crosstalk import CrosstalkAnalyzer, CrosstalkResult
from simsuite.si.openems_bridge import OpenEMSConfig, OpenEMSProject
from simsuite.si.s_param import SParamAnalyzer
from simsuite.si.stackup import DielectricLayer, StackupBuild, build_stackup
from simsuite.si.trace_extractor import TraceExtractor, TraceNet, TraceSegment, _check_parallel_coupling


class _StackupBoard:
    def __init__(self, layers):
        self._stackup = layers

    @property
    def stackup(self):
        return self._stackup


class _NetsBoard:
    def __init__(self):
        self._nets = [NetInfo(0, 'CLK'), NetInfo(1, 'DQ0'), NetInfo(2, 'VCC')]
        self._stackup = [LayerInfo('F.Cu', 3, 0.035, True)]

    @property
    def stackup(self):
        return self._stackup

    def net_names(self):
        return [n.name for n in self._nets]

    def power_nets(self):
        return ['VCC', 'GND', 'VDD', 'VSS', '3V3', '5V', '1V8', 'VIN', 'V+', 'V-']

    def get_tracks_for_net(self, name):
        return []

    def board_bounds_mm(self):
        return (0, 0, 10, 10)

    @property
    def copper_layers(self):
        return [self._stackup[0]]


class TestStackup(unittest.TestCase):
    def test_default_layers(self):
        sb = StackupBuild(layers=[
            DielectricLayer(thickness_mm=0.8, er=4.5, name='top-bot'),
        ])
        self.assertEqual(sb.total_height_mm, 0.8)
        self.assertEqual(sb.n_copper_layers, 0)

    def test_build_stackup_empty(self):
        result = build_stackup(_StackupBoard([]))  # type: ignore
        self.assertIsInstance(result, StackupBuild)

    def test_build_stackup_single_copper(self):
        result = build_stackup(_StackupBoard([
            LayerInfo('F.Cu', 3, 0.035, True),
        ]))  # type: ignore
        self.assertEqual(result.n_copper_layers, 1)

    def test_build_stackup_two_copper(self):
        result = build_stackup(_StackupBoard([
            LayerInfo('F.Cu', 3, 0.035, True),
            LayerInfo('Dielectric', 10, 0.8, False),
            LayerInfo('B.Cu', 0, 0.035, True),
        ]))  # type: ignore
        self.assertEqual(len(result.layers), 1)
        self.assertAlmostEqual(result.layers[0].thickness_mm, 0.8)


class TestTraceExtractor(unittest.TestCase):
    def setUp(self):
        self.board = _NetsBoard()

    def test_extract_signal_nets(self):
        extractor = TraceExtractor(self.board)  # type: ignore
        nets = extractor.extract_signal_nets()
        self.assertIn('CLK', nets)
        self.assertIn('DQ0', nets)
        self.assertNotIn('VCC', nets)

    def test_trace_net_from_segments(self):
        net = TraceNet('CLK', [
            TraceSegment('CLK', 3, (0, 0), (10, 0), 0.3, 10.0),
            TraceSegment('CLK', 3, (10, 0), (10, 5), 0.3, 5.0),
        ])
        self.assertEqual(net.total_length_mm, 15.0)
        self.assertEqual(net.avg_width_mm, 0.3)
        self.assertEqual(net.layers, {3})

    def test_trace_net_single_segment(self):
        net = TraceNet('TEST', [
            TraceSegment('TEST', 0, (1, 1), (4, 5), 0.5, 5.0),
        ])
        self.assertAlmostEqual(net.total_length_mm, 5.0)
        self.assertAlmostEqual(net.avg_width_mm, 0.5)

    def test_coupled_pair_detection_parallel(self):
        a = TraceSegment('A', 3, (0, 0), (10, 0), 0.3, 10.0)
        b = TraceSegment('B', 3, (0, 0.5), (10, 0.5), 0.3, 10.0)
        length, spacing, _ = _check_parallel_coupling(a, b, max_spacing_mm=3.0)
        self.assertGreater(length, 0)
        self.assertIsNotNone(spacing)
        if spacing is not None:
            self.assertAlmostEqual(spacing, 0.5, places=4)

    def test_coupled_pair_detection_no_coupling(self):
        a = TraceSegment('A', 3, (0, 0), (10, 0), 0.3, 10.0)
        b = TraceSegment('B', 3, (20, 0), (30, 0), 0.3, 10.0)
        length, _, _ = _check_parallel_coupling(a, b, max_spacing_mm=3.0)
        self.assertEqual(length, 0)

    def test_coupled_pair_detection_perpendicular(self):
        # Perpendicular crossing → no parallel coupling
        a = TraceSegment('A', 3, (0, 0), (10, 0), 0.3, 10.0)
        b = TraceSegment('B', 3, (5, -5), (5, 5), 0.3, 10.0)
        length, _, _ = _check_parallel_coupling(a, b, max_spacing_mm=3.0)
        self.assertEqual(length, 0)

    def test_coupled_pair_projection_at_end_gives_half_length(self):
        # b's start projects onto a's ENDPOINT: the ±alen/2 window clipped
        # to [0, alen] yields half the segment. (Regression: swapped clamp
        # constants once made coupling_length the full segment always.)
        a = TraceSegment('A', 3, (0, 0), (10, 0), 0.3, 10.0)
        b = TraceSegment('B', 3, (10, 0.5), (20, 0.5), 0.3, 10.0)
        length, _, _ = _check_parallel_coupling(a, b, max_spacing_mm=3.0)
        self.assertAlmostEqual(length, 5.0, places=4)

    def test_find_coupled_pairs(self):
        extractor = TraceExtractor(self.board)  # type: ignore
        pairs = extractor.find_coupled_pairs(['CLK', 'DQ0'])
        self.assertIsInstance(pairs, list)


class TestOpenEMSConfig(unittest.TestCase):
    def test_default_config(self):
        cfg = OpenEMSConfig()
        self.assertEqual(cfg.fdtd_resolution, 0.5)
        self.assertEqual(cfg.max_freq_ghz, 10.0)
        self.assertEqual(cfg.boundary_pml_cells, 8)

    def test_custom_config(self):
        cfg = OpenEMSConfig(fdtd_resolution=0.25, max_freq_ghz=20.0)
        self.assertEqual(cfg.fdtd_resolution, 0.25)
        self.assertEqual(cfg.max_freq_ghz, 20.0)


class TestOpenEMSProject(unittest.TestCase):
    def setUp(self):
        self.config = OpenEMSConfig(fdtd_resolution=0.5, max_freq_ghz=10.0)
        self.project = OpenEMSProject(self.config)
        self.project.set_stackup(StackupBuild(
            layers=[DielectricLayer(thickness_mm=0.8, er=4.3)],
        ))
        self.project.set_board_bounds(0, 0, 10, 10)
        self.project.add_ground_plane(3, {3: 0.0})

    def test_generate_single_trace_script(self):
        net = TraceNet('CLK', [
            TraceSegment('CLK', 3, (2, 2), (8, 2), 0.3, 6.0),
        ])
        self.project.add_microstrip_trace(net, {3: 0.8})
        self.project.add_trace_ports(net, excite_port_at_start=True)
        script = self.project.generate_script()

        self.assertIn('openEMS', script)
        # Endpoint trace ports are MSLPort (transmission-line port)
        self.assertIn('MSLPort(CSX, 1', script)
        self.assertIn('port_objs', script)
        self.assertIn('AddMetal', script)
        self.assertIn('AddBox', script)
        self.assertIn('SetGaussExcite', script)
        self.assertIn('SetBoundaryCond', script)
        self.assertIn('FDTD.Run', script)

    def test_generate_two_trace_script(self):
        net_a = TraceNet('CLK', [
            TraceSegment('CLK', 3, (2, 2), (8, 2), 0.3, 6.0),
        ])
        net_b = TraceNet('DQ0', [
            TraceSegment('DQ0', 3, (2, 3), (8, 3), 0.3, 6.0),
        ])
        self.project.add_microstrip_trace(net_a, {3: 0.8})
        self.project.add_trace_ports(net_a, excite_port_at_start=True)
        self.project.add_microstrip_trace(net_b, {3: 0.8})
        self.project.add_trace_ports(net_b, excite_port_at_start=False)

        script = self.project.generate_script()
        self.assertIn('trace_0_CLK', script)
        self.assertIn('trace_1_DQ0', script)
        # All four ports sit at trace ENDPOINTS -> MSLPort; interior ports
        # would fall back to LumpedPort.
        self.assertIn('MSLPort(CSX, 1', script)
        self.assertIn('MSLPort(CSX, 2', script)
        self.assertIn('MSLPort(CSX, 3', script)
        self.assertIn('MSLPort(CSX, 4', script)
        self.assertIn('excite=1', script)
        self.assertIn('priority=10', script)

    def test_generated_script_valid_python(self):
        net = TraceNet('CLK', [
            TraceSegment('CLK', 3, (2, 2), (8, 2), 0.3, 6.0),
        ])
        self.project.add_microstrip_trace(net, {3: 0.8})
        self.project.add_trace_ports(net)
        script = self.project.generate_script()
        try:
            compile(script, '<test>', 'exec')
        except SyntaxError as e:
            self.fail(f'Generated script has syntax error: {e}')

    def test_run_without_openems(self):
        net = TraceNet('CLK', [
            TraceSegment('CLK', 3, (2, 2), (8, 2), 0.3, 6.0),
        ])
        self.project.add_microstrip_trace(net, {3: 0.8})
        self.project.add_trace_ports(net)
        result = self.project.run(python_bin='nonexistent_python')
        self.assertFalse(result.success)
        self.assertIn('not found', result.stderr)

    def test_substrate_top_derived_from_stackup(self):
        """set_stackup() without an explicit substrate_top_z_mm must derive
        it from the stackup height, so the vertical mesh never collapses
        to a single z line (CartOperator::SetupCSXGrid '3 disc-lines')."""
        proj = OpenEMSProject(OpenEMSConfig())
        proj.set_stackup(StackupBuild(
            layers=[DielectricLayer(thickness_mm=0.8, er=4.3),
                    DielectricLayer(thickness_mm=0.2, er=4.3)],
        ))
        self.assertAlmostEqual(proj._substrate_top_z, 1.0)

    def test_explicit_substrate_top_wins(self):
        proj = OpenEMSProject(OpenEMSConfig())
        proj.set_stackup(StackupBuild(
            layers=[DielectricLayer(thickness_mm=0.8, er=4.3)],
        ), substrate_top_z_mm=2.5)
        self.assertAlmostEqual(proj._substrate_top_z, 2.5)

    def test_z_mesh_spans_all_metal_planes(self):
        """The generated z linspace must reach the highest metal plane
        (signal trace), not just the substrate top."""
        proj = OpenEMSProject(OpenEMSConfig())
        proj.set_stackup(StackupBuild(
            layers=[DielectricLayer(thickness_mm=0.8, er=4.3)],
        ))
        net = TraceNet('CLK', [
            TraceSegment('CLK', 3, (2, 2), (8, 2), 0.3, 1.6),  # trace above substrate
        ])
        proj.add_microstrip_trace(net, {3: 1.6})
        script = proj.generate_script()
        # z linspace upper bound must be >= the trace z (1.6), not 0.8
        self.assertRegex(script, r'np\.linspace\(0,\s*1\.6\d*,')


class TestSParamAnalyzer(unittest.TestCase):
    def test_no_file(self):
        sa = SParamAnalyzer()
        self.assertFalse(sa.is_loaded)
        self.assertEqual(sa.n_ports, 0)
        self.assertIsNone(sa.insertion_loss_max_db)

    def test_line_ends_attributes(self):
        sa = SParamAnalyzer()
        self.assertIsNone(sa.insertion_loss())

    def test_load_nonexistent_file(self):
        import skrf as rf
        if rf is None:
            self.skipTest('scikit-rf not installed')
        sa = SParamAnalyzer('/nonexistent/path.s2p')
        # Should handle gracefully
        self.assertFalse(sa.is_loaded)


class TestCrosstalkAnalyzer(unittest.TestCase):
    def setUp(self):
        self.ca = CrosstalkAnalyzer()

    def test_analytical_microstrip(self):
        result = self.ca.analyze_coupled_microstrip(
            width_mm=0.3, spacing_mm=0.3,
            height_mm=0.8, length_mm=100,
            freq_hz=1e9,
        )
        self.assertIsInstance(result, CrosstalkResult)
        self.assertEqual(result.method, 'hammerstad-jensen')
        self.assertLess(result.next_db, 0)
        self.assertLess(result.fext_db, 0)
        self.assertGreater(result.z0_single_ohms, 0)

    def test_analytical_wide_spacing(self):
        result = self.ca.analyze_coupled_microstrip(
            width_mm=0.3, spacing_mm=5.0,
            height_mm=0.8, length_mm=100,
        )
        self.assertLess(result.next_db, -30)

    def test_estimate_from_s_params(self):
        result = self.ca.estimate_from_s_params(-25.0, -40.0)
        self.assertEqual(result.method, 's-parameter')
        self.assertEqual(result.next_db, -25.0)
        self.assertEqual(result.fext_db, -40.0)

    def test_last_result(self):
        self.assertIsNone(self.ca.last_result)
        self.ca.analyze_coupled_microstrip(0.3, 0.3, 0.8, 50)
        self.assertIsNotNone(self.ca.last_result)
        self.ca.estimate_from_s_params(-30, -45)
        self.assertEqual(self.ca.last_result.method, 's-parameter')

    def test_all_results(self):
        self.ca.analyze_coupled_microstrip(0.3, 0.3, 0.8, 50)
        self.ca.analyze_coupled_microstrip(0.5, 1.0, 1.6, 100)
        self.assertEqual(len(self.ca.all_results), 2)


class TestPowerNetClassification(unittest.TestCase):
    """BoardData.power_nets() name classification (audit §20).

    The old logic compared mixed-case keywords ('Vin') against an
    upper-cased name, so 'Vin' could never match, and it had no +NNV-rail
    or VOUT pattern — power rails (+12V, +3.3V, Vout, Vin) leaked into the
    SI/EM panels' signal-net lists.
    """

    def test_vin_matches_case_insensitively(self):
        for n in ('Vin', 'VIN', 'vin', 'VIn'):
            self.assertTrue(is_power_net_name(n), n)

    def test_voltage_rail_pattern(self):
        for n in ('+12V', '+3.3V', '+5V', '+3V3', '+1V8', '+12v'):
            self.assertTrue(is_power_net_name(n), n)

    def test_vout_vbus_gnd(self):
        for n in ('Vout', 'VOUT', 'Net-(U4-VOUT)', 'VBUS', 'GND', 'Ground',
                  'GND1', 'VCC', 'VDD', 'VSS'):
            self.assertTrue(is_power_net_name(n), n)

    def test_signals_are_not_power(self):
        for n in ('CAN_H', 'CAN_L', '/MCU/Alert', '/MCU/CAN_TX', 'S1', 'S6',
                  'Current', 'Fault', 'TLM', 'Net-(Q1-G)', 'Net-(U1-FB)',
                  'Net-(U1-ISNS+)', 'unconnected-(IC2-PA0-Pad7)', 'DQ0',
                  'CLK'):
            self.assertFalse(is_power_net_name(n), n)

    def test_plus_prefix_without_voltage_is_signal(self):
        # '+3STATE' starts with +digit but is not a voltage rail — the regex
        # requires a trailing V.
        self.assertFalse(is_power_net_name('+3STATE'))


if __name__ == '__main__':
    unittest.main()
