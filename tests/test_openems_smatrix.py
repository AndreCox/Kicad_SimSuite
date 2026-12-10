"""Tests for per-port excitation + full S-matrix assembly in the SI bridge.

The historical single-run flow excites only the ports flagged ``excite``;
columns of the S-matrix belonging to unexcited ports were therefore
meaningless (documented caveat: "S12/S22 unreliable"). ``run_smatrix()``
fixes this by running the FDTD sweep once per port (``excite_only=j``) and
assembling the full (nfreq, n, n) matrix from the serialized columns.

These tests are hermetic: the subprocess layer (``_run_script``) is faked,
so no openEMS bindings or FDTD runtime are needed. Script-text checks pin
the excitation semantics; assembly checks pin the orchestrator + Touchstone
output.
"""
import os
import re
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from simsuite.si.openems_bridge import OpenEMSConfig, OpenEMSProject
from simsuite.si.stackup import DielectricLayer, StackupBuild
from simsuite.si.trace_extractor import TraceNet, TraceSegment


def _build_two_port_project():
    """Stackup + microstrip + ground + two ports (port 1 flagged excite)."""
    project = OpenEMSProject(OpenEMSConfig())
    project.set_stackup(
        StackupBuild(layers=[DielectricLayer(thickness_mm=0.8, er=4.3)]),
    )
    net = TraceNet('CLK', [
        TraceSegment('CLK', 3, (2, 2), (8, 2), 0.3, 6.0),
    ])
    project.add_microstrip_trace(net, {3: 0.8})
    project.add_ground_plane(3, {3: 0.8})
    project.add_trace_ports(net)
    return project


def _fake_column(j: int, n_freq: int, n_ports: int) -> np.ndarray:
    """Deterministic fake S-column for run j (1-based)."""
    k = np.arange(n_freq)
    col = np.empty((n_freq, n_ports), dtype=complex)
    for i in range(n_ports):
        col[:, i] = ((i + 1) * 10.0 + j) + 1j * (k * 0.001 + j * 0.1)
    return col


class TestGenerateScriptExciteOnly(unittest.TestCase):
    def test_excite_only_marks_exactly_one_port(self):
        project = _build_two_port_project()
        script = project.generate_script('/tmp/x', excite_only=2)
        # Endpoint ports are emitted as MSLPort (LumpedPort is the
        # interior-port fallback) — match either constructor.
        ports = [ln for ln in script.splitlines()
                 if 'MSLPort(CSX' in ln or 'LumpedPort(CSX' in ln]
        self.assertEqual(len(ports), 2)
        excited = [ln for ln in ports if 'excite=1' in ln]
        self.assertEqual(len(excited), 1, 'exactly one port must be excited')
        self.assertIn('MSLPort(CSX, 2,', excited[0])
        self.assertIn('excite=0', next(ln for ln in ports if 'MSLPort(CSX, 1,' in ln))

    def test_excite_only_writes_column_npz_not_touchstone(self):
        project = _build_two_port_project()
        script = project.generate_script('/tmp/x', excite_only=1)
        self.assertIn("s_col_1.npz", script)
        self.assertIn('exc_port = port_objs[0]', script)
        # Relative noise-floor guard (absolute epsilons zero tiny-uf_inc runs)
        self.assertIn('den_scale', script)
        # The full-matrix Touchstone block must NOT be emitted in this mode.
        self.assertNotIn('if n_ports >= 2:', script)

    def test_default_mode_unchanged(self):
        project = _build_two_port_project()
        script = project.generate_script('/tmp/x')
        ports = [ln for ln in script.splitlines()
                 if 'MSLPort(CSX' in ln or 'LumpedPort(CSX' in ln]
        excited = [ln for ln in ports if 'excite=1' in ln]
        self.assertEqual(len(excited), 1)
        self.assertIn('MSLPort(CSX, 1,', excited[0])  # add_trace_ports default
        # Unified single-run S-matrix block (any port count) writing one
        # Touchstone file; unexcited columns estimated/warned; no per-column
        # npz in default mode.
        self.assertIn('f"port.s{n_ports}p"', script)
        self.assertIn('unmeasured', script)
        self.assertNotIn('s_col_', script)

    def test_excite_only_out_of_range_raises(self):
        project = _build_two_port_project()
        with self.assertRaises(ValueError):
            project.generate_script('/tmp/x', excite_only=3)
        with self.assertRaises(ValueError):
            project.generate_script('/tmp/x', excite_only=0)

    def test_excite_only_script_compiles(self):
        project = _build_two_port_project()
        for j in (1, 2):
            script = project.generate_script('/tmp/x', excite_only=j)
            compile(script, f'<generated excite_only={j}>', 'exec')


class TestRunSMatrixOrchestrator(unittest.TestCase):
    def _fake_runner(self, project, n_freq=7, fail_j=None, bad_shape_j=None):
        """Replace _run_script with a fake that writes deterministic columns."""
        n_ports = len(project._ports)

        def fake(script, python_bin, timeout):
            m = re.search(r"sim_path = '([^']+)'", script)
            if m is None:
                raise AssertionError('script must declare sim_path')
            sim_dir = m.group(1)
            jm = re.search(r"s_col_(\d+)\.npz", script)
            if jm is None:
                raise AssertionError('script must serialize an s_col npz')
            j = int(jm.group(1))
            if fail_j == j:
                return 1, '', f'boom on port {j}'
            os.makedirs(sim_dir, exist_ok=True)
            col = _fake_column(j, n_freq, n_ports)
            if bad_shape_j == j:
                col = col[:, :1]
            np.savez(os.path.join(sim_dir, f's_col_{j}.npz'),
                     freq=np.linspace(1e6, 10e9, n_freq), s_col=col)
            return 0, f'Column {j} written', ''

        project._run_script = fake

    def test_assembles_full_matrix_and_touchstone(self):
        project = _build_two_port_project()
        self._fake_runner(project)
        with tempfile.TemporaryDirectory() as tmp:
            result = project.run_smatrix(sim_path=tmp)
            self.assertTrue(result.success, result.stderr)
            self.assertEqual(result.runs_completed, 2)
            self.assertEqual(result.n_ports, 2)
            s_mat = result.s_matrix
            ts_path = result.touchstone_path
            if s_mat is None or ts_path is None:
                self.fail(f'run_smatrix produced no results: {result.stderr}')
            n_freq = 7
            self.assertEqual(s_mat.shape, (n_freq, 2, 2))
            # Column j of the matrix == fake column of run j+1
            for j in range(2):
                expected = _fake_column(j + 1, n_freq, 2)
                np.testing.assert_allclose(s_mat[:, :, j], expected)
            # Touchstone: combined N-port file with per-port excitation header
            self.assertEqual(os.path.basename(ts_path), 'port.s2p')
            with open(ts_path) as fh:
                lines = fh.read().splitlines()
            self.assertIn('# GHz S MA R 50', lines)
            data_lines = [ln for ln in lines if not ln.startswith(('!', '#'))]
            self.assertEqual(len(data_lines), n_freq)
            nums = [float(t) for t in data_lines[0].split()]
            # freq + n*n ports x (mag, angle)
            self.assertEqual(len(nums), 1 + 2 * (2 * 2))
            # Round-trip the first frequency point back into the matrix
            k = 0
            for j in range(2):
                for i in range(2):
                    mag, ang = nums[1 + (j * 2 + i) * 2: 1 + (j * 2 + i) * 2 + 2]
                    rebuilt = mag * np.exp(1j * np.deg2rad(ang))
                    self.assertAlmostEqual(abs(rebuilt - s_mat[k, i, j]),
                                           0.0, delta=1e-6 * max(1.0, mag))

    def test_run_failure_reports_stderr(self):
        project = _build_two_port_project()
        self._fake_runner(project, fail_j=2)
        with tempfile.TemporaryDirectory() as tmp:
            result = project.run_smatrix(sim_path=tmp)
            self.assertFalse(result.success)
            self.assertEqual(result.runs_completed, 1)
            self.assertIn('boom on port 2', result.stderr)
            self.assertFalse(os.path.exists(os.path.join(tmp, 'port.s2p')))

    def test_column_shape_mismatch_fails(self):
        project = _build_two_port_project()
        self._fake_runner(project, bad_shape_j=1)
        with tempfile.TemporaryDirectory() as tmp:
            result = project.run_smatrix(sim_path=tmp)
            self.assertFalse(result.success)
            self.assertIn('wrong shape', result.stderr)

    def test_no_ports_fails_cleanly(self):
        project = OpenEMSProject(OpenEMSConfig())
        result = project.run_smatrix(sim_path='/tmp/should_not_exist_smatrix')
        self.assertFalse(result.success)
        self.assertIn('no ports', result.stderr)


class TestRunRefactorRegression(unittest.TestCase):
    """run() must keep its old contract after the _run_script extraction."""

    def test_run_success_without_touchstone(self):
        project = _build_two_port_project()
        project._run_script = lambda script, python_bin, timeout: (0, 'ok', '')
        with tempfile.TemporaryDirectory() as tmp:
            result = project.run(sim_path=tmp)
            self.assertTrue(result.success)
            self.assertIsNone(result.touchstone_path)
            self.assertEqual(result.n_ports, 2)

    def test_run_reports_missing_interpreter(self):
        project = _build_two_port_project()

        def boom(script, python_bin, timeout):
            raise FileNotFoundError('nope')

        project._run_script = boom
        with tempfile.TemporaryDirectory() as tmp:
            result = project.run(sim_path=tmp)
            self.assertFalse(result.success)
            self.assertIn('not found', result.stderr)


if __name__ == '__main__':
    unittest.main()
