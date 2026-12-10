"""Truncation detection for openEMS runs (max_timesteps cap).

A run that hits its timestep cap keeps an undecayed residual field; the
port-probe DFT window never converges and the S-parameters can come out
non-physical (|S21| > 1).  The bridge asks openEMS for statistics
(dump_statistics=True -> openEMS_stats.txt) and compares the executed
iteration count with the cap, surfacing a warning on the result.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simsuite.si.openems_bridge import (
    OpenEMSConfig,
    OpenEMSProject,
    SimulationResult,
    SMatrixResult,
    _parse_openems_iterations,
    _truncation_warning,
)

STATS_TEMPLATE = (
    "101101\t% number of cells\n"
    "3.851666289094389e-13\t% timestep (s)\n"
    "{iters}\t% number of iterations\n"
    "2.310999773456633e-10\t% total numerical time (s)\n"
)


def _write_stats(tmp_path, iters):
    p = tmp_path / 'openEMS_stats.txt'
    p.write_text(STATS_TEMPLATE.format(iters=iters))
    return str(tmp_path)


def test_parses_iterations_real_format(tmp_path):
    d = _write_stats(tmp_path, 600)
    assert _parse_openems_iterations(f'{d}/openEMS_stats.txt') == 600


def test_warning_when_cap_hit(tmp_path):
    d = _write_stats(tmp_path, 81000)
    w = _truncation_warning(d, 81000)
    assert w is not None
    assert '81000' in w
    assert 'max_timesteps' in w


def test_no_warning_below_cap(tmp_path):
    d = _write_stats(tmp_path, 14876)
    assert _truncation_warning(d, 40000) is None


def test_no_warning_without_stats_file(tmp_path):
    # older runs / statistics disabled -> stay quiet, never crash
    assert _truncation_warning(str(tmp_path), 1000) is None


def test_generated_script_requests_statistics():
    project = OpenEMSProject(OpenEMSConfig())
    script = project.generate_script('/tmp/ss_truncation_test')
    assert 'dump_statistics=True' in script
    assert 'FDTD.Run(sim_path, cleanup=True, dump_statistics=True)' in script


def test_result_dataclasses_carry_warning_field():
    r = SimulationResult(success=True)
    assert r.truncation_warning is None
    s = SMatrixResult(success=True)
    assert s.truncation_warning is None


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-v']))
