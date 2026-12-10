"""Tests for the dependency-free Touchstone parser (simsuite.si.touchstone)."""
from __future__ import annotations

import numpy as np
import pytest

from simsuite.si.touchstone import parse_touchstone

TWO_PORT_RI = """\
! Created by openEMS test
# GHZ S RI R 50
0.001  0.0828 0.0243  0.9998  -0.0017  0.9998  -0.0017  0.0828  0.0243
0.002  0.1600 0.0500  0.9990  -0.0030  0.9990  -0.0030  0.1600  0.0500
"""

TWO_PORT_DB = """\
# MHZ S DB R 50
1000  -21.7 16.6  -0.01  -0.1  -0.01  -0.1  -21.7 16.6
2000  -15.9 33.1  -0.02  -0.2  -0.02  -0.2  -15.9 33.1
"""

ONE_PORT = """\
# GHZ S MA R 50
1.0  0.5 30.0
2.0  0.4 45.0
"""

PER_ELEMENT_ROWS = """\
# HZ S RI R 50
1e9  0.9  0.0
1e9  0.1  0.0
1e9  0.1  0.0
1e9  0.0  0.9
2e9  0.8  0.1
2e9  0.2  0.0
2e9  0.0  0.2
2e9  0.1  0.8
"""


def test_two_port_ri_single_row(tmp_path):
    p = tmp_path / "t.s2p"
    p.write_text(TWO_PORT_RI)
    ts = parse_touchstone(p)
    assert ts.n_ports == 2
    assert len(ts.freq_hz) == 2
    assert ts.freq_hz[0] == pytest.approx(1e6)  # 0.001 GHz -> Hz
    assert ts.s[(0, 0)][0].real == pytest.approx(0.0828)
    assert ts.s[(1, 0)][0].imag == pytest.approx(-0.0017)
    # |S11| in dB at first point
    assert ts.db(0, 0)[0] == pytest.approx(
        20 * np.log10(np.hypot(0.0828, 0.0243)), rel=1e-6)


def test_two_port_db_format(tmp_path):
    p = tmp_path / "t.s2p"
    p.write_text(TWO_PORT_DB)
    ts = parse_touchstone(p)
    assert ts.n_ports == 2
    assert ts.freq_hz[0] == pytest.approx(1e9)  # 1000 MHz
    # DB data: magnitude 10^(dB/20), angle in degrees
    s11 = ts.s[(0, 0)][0]
    assert abs(s11) == pytest.approx(10 ** (-21.7 / 20), rel=1e-3)


def test_one_port(tmp_path):
    p = tmp_path / "t.s1p"
    p.write_text(ONE_PORT)
    ts = parse_touchstone(p)
    assert ts.n_ports == 1
    assert ts.pair_labels() == [(0, 0)]
    assert abs(ts.s[(0, 0)][0]) == pytest.approx(0.5)


def test_per_element_rows(tmp_path):
    p = tmp_path / "t.s2p"
    p.write_text(PER_ELEMENT_ROWS)
    ts = parse_touchstone(p)
    assert ts.n_ports == 2
    assert len(ts.freq_hz) == 2  # two frequencies, 4 rows each
    assert ts.s[(0, 0)][0] == pytest.approx(complex(0.9, 0.0))
    assert ts.s[(1, 1)][1] == pytest.approx(complex(0.1, 0.8))


def test_malformed_raises(tmp_path):
    p = tmp_path / "bad.s2p"
    p.write_text("# GHZ S RI R 50\nnot a number here\n")
    with pytest.raises(ValueError):
        parse_touchstone(p)

    p2 = tmp_path / "empty.s2p"
    p2.write_text("! only comments\n")
    with pytest.raises(ValueError):
        parse_touchstone(p2)
