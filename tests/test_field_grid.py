"""Tests for b_field_grid_mt (analytical B-field heatmap helper)."""
from __future__ import annotations

import numpy as np
import pytest

from simsuite.app.field_calculator import b_field_grid_mt

MU0 = 4 * np.pi * 1e-7


def test_shape_and_degenerate():
    xg = np.linspace(-5, 5, 11)
    yg = np.linspace(-5, 5, 7)
    B = b_field_grid_mt([(0.0, 0.0)], 0.0, 1.0, xg, yg, 0.0)
    assert B.shape == (7, 11)
    assert np.all(B == 0.0)  # <2 points -> zeros

    B2 = b_field_grid_mt([(0, 0), (0, 0)], 0.0, 1.0, xg, yg, 0.0)
    assert np.all(B2 == 0.0)  # degenerate segment skipped


def test_infinite_wire_magnitude():
    """Wire along x at z=0, 1 A.  At (0, 1mm, 0): B = mu0*I/(2*pi*r) = 0.2 mT."""
    pts = [(-10.0, 0.0), (10.0, 0.0)]
    xg = np.array([0.0])
    yg = np.array([1.0])  # mm
    B = b_field_grid_mt(pts, 0.0, 1.0, xg, yg, 0.0)
    expected_mt = MU0 * 1.0 / (2 * np.pi * 1e-3) * 1e3  # 0.2 mT
    assert B[0, 0] == pytest.approx(expected_mt, rel=0.02)


def test_current_scales_linearly():
    pts = [(-10.0, 0.0), (10.0, 0.0)]
    xg = np.linspace(-4, 4, 9)
    yg = np.linspace(0.5, 4, 8)
    B1 = b_field_grid_mt(pts, 0.0, 1.0, xg, yg, 0.0)
    B2 = b_field_grid_mt(pts, 0.0, 2.0, xg, yg, 0.0)
    assert np.allclose(B2, 2 * B1)


def test_distance_decay():
    """|B| falls as 1/r away from a long wire."""
    pts = [(-50.0, 0.0), (50.0, 0.0)]
    xg = np.array([0.0])
    B_near = b_field_grid_mt(pts, 0.0, 1.0, xg, np.array([1.0]), 0.0)
    B_far = b_field_grid_mt(pts, 0.0, 1.0, xg, np.array([2.0]), 0.0)
    ratio = B_near[0, 0] / B_far[0, 0]
    assert ratio == pytest.approx(2.0, rel=0.05)
