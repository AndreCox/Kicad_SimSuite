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
    _scan_openems_warnings,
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
    assert r.warnings == []
    s = SMatrixResult(success=True)
    assert s.truncation_warning is None
    assert s.warnings == []


# Real stderr captured from a 0.1 mm run that hit its timestep cap and from a
# clean 0.2 mm run whose z-PML was demoted to PEC — the exact lines openEMS
# prints when a run is not healthy.
REAL_BIGCAP_STDERR = """\
openEMS::SetupFDTD: Warning, the timestep seems to be very small --> long simulation. Check your mesh!?
Warning: Unused primitive (type: Box) detected in property: trace_0_MS!
Warning: Unused primitive (type: Box) detected in property: trace_0_MS!
RunFDTD: Warning: Max. number of timesteps was reached before the end-criteria of -30dB was reached...
\tYou may want to choose a higher number of max. timesteps...
"""

REAL_PEC_RESET_STDERR = """\
Operator_Ext_UPML::Create_UPML: Warning: Not enough lines in direction: 2, resetting to PEC
openEMS::SetupFDTD: Warning, max. number of timesteps is smaller than three times the excitation.
\tYou may want to choose a higher number of max. timesteps...
"""


def test_scan_finds_real_pathologies():
    found = _scan_openems_warnings(REAL_BIGCAP_STDERR)
    assert any('Max. number of timesteps was reached' in w for w in found)
    assert any('timestep seems to be very small' in w for w in found)
    # benign noise must not leak into the warnings list
    assert not any('Unused primitive' in w for w in found)


def test_scan_finds_pec_reset_and_small_nrts():
    found = _scan_openems_warnings(REAL_PEC_RESET_STDERR)
    assert any('resetting to PEC' in w for w in found)
    assert any('three times the excitation' in w for w in found)


def test_scan_dedupes_and_caps():
    line = 'Warning: Not enough lines in direction: 2, resetting to PEC'
    found = _scan_openems_warnings('\n'.join([line] * 10), limit=2)
    # identical lines dedupe to one
    assert len(found) == 1
    stderr2 = '\n'.join(
        [f'Warning: Not enough lines in direction: {i}, resetting to PEC'
         for i in range(8)])
    assert len(_scan_openems_warnings(stderr2, limit=3)) == 3


def test_scan_tolerates_missing_stderr():
    assert _scan_openems_warnings(None) == []
    assert _scan_openems_warnings('') == []
    assert _scan_openems_warnings('nothing pathological here\n') == []


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-v']))
