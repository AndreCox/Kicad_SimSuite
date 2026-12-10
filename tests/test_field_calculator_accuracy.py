"""Accuracy regression tests from the 2026-12-10 audit (docs/accuracy-audit.md §6).

The analytical B-field must be:
  * N-invariant — the field of a physical trace must not change with how
    densely its centreline is sampled (the old infinite-wire-per-segment
    superposition inflated B ~linearly with segment count: 0.20 mT at
    N=1 vs 2.75 mT at N=50 for the same 10 mm trace and sensor position,
    against an exact finite-wire value of 0.196 mT),
  * equal to the closed-form finite-wire field
    B = (mu0 I / 4 pi d)(cos a1 - cos a2),
  * fully 3-D — a diagonal trace with an out-of-plane sensor has a real
    Bx component (the old code hardcoded Bx = 0).
"""
import unittest

import numpy as np

from simsuite.app.field_calculator import (
    SensorRegion,
    b_field_grid_mt,
    compute_b_field_from_current,
)

MU0 = 4 * np.pi * 1e-7


def _sensor(cx, cy, cz, half=0.1):
    return SensorRegion(
        "s",
        x_min=cx - half, x_max=cx + half,
        y_min=cy - half, y_max=cy + half,
        z_min=cz - half, z_max=cz + half,
    )


def _run(points, sensor, current=1.0, trace_z=0.8):
    return compute_b_field_from_current(
        mesh_x=np.array([0.0]), mesh_y=np.array([0.0]),
        mesh_z=np.array([trace_z]),
        current_a=current,
        trace_points=points,
        trace_z_mm=trace_z,
        trace_width_mm=0.2,
        sensor_region=sensor,
    )


class TestNInvariance(unittest.TestCase):
    """The headline audit bug: B grew ~linearly with trace sampling density."""

    def test_b_field_independent_of_segment_count(self):
        L = 10.0  # mm
        sensor = _sensor(5.0, 1.0, 0.8)  # 1 mm from the midpoint, in-plane
        vals = []
        for n in (2, 5, 10, 50):
            pts = [(L * i / n, 0.0) for i in range(n + 1)]
            vals.append(_run(pts, sensor).b_center_mt)
        for v in vals[1:]:
            self.assertAlmostEqual(v, vals[0], delta=1e-9 * max(vals[0], 1e-12))

    def test_grid_independent_of_segment_count(self):
        L = 10.0
        xs = np.linspace(-2, 12, 29)
        ys = np.linspace(-2, 4, 25)
        grids = []
        for n in (2, 20):
            pts = [(L * i / n, 0.0) for i in range(n + 1)]
            grids.append(b_field_grid_mt(pts, 0.8, 1.0, xs, ys, 0.8))
        np.testing.assert_allclose(grids[0], grids[1], rtol=1e-9, atol=1e-15)


class TestClosedForm(unittest.TestCase):
    def test_finite_wire_exact_value(self):
        """10 mm wire, sensor 1 mm from midpoint (in-plane).

        B = (mu0 I / 4 pi d) * 2 * (half / sqrt(half^2 + d^2))
          = 0.19612 mT for I = 1 A.
        """
        d, half = 1e-3, 5e-3
        expected = MU0 * 1.0 / (4 * np.pi * d) * 2 * (half / np.hypot(d, half))
        pts = [(0.0, 0.0), (10.0, 0.0)]
        sensor = _sensor(5.0, 1.0, 0.8)  # trace at z=0.8 → 1 mm in-plane offset
        got = _run(pts, sensor).b_center_mt * 1e-3
        self.assertAlmostEqual(got, expected, delta=1e-6 * expected)

    def test_infinite_wire_limit(self):
        """1 m wire, sensor 1 mm away: B → mu0 I / (2 pi d) = 2 mT."""
        d = 1e-3
        expected = MU0 * 1.0 / (2 * np.pi * d)
        pts = [(-500.0, 0.0), (500.0, 0.0)]
        sensor = _sensor(0.0, 1.0, 0.8)
        got = _run(pts, sensor).b_center_mt * 1e-3
        self.assertAlmostEqual(got, expected, delta=1e-4 * expected)

    def test_current_sign_flips_field(self):
        pts = [(0.0, 0.0), (10.0, 0.0)]
        sensor = _sensor(5.0, 1.0, 0.8)
        r_pos = _run(pts, sensor, current=1.0)
        r_neg = _run(pts, sensor, current=-1.0)
        np.testing.assert_allclose(
            r_neg.b_center_vector, -np.array(r_pos.b_center_vector), rtol=1e-12,
        )

    def test_diagonal_trace_has_bx(self):
        """45° trace, sensor 1.2 mm above the midpoint: the field vector
        must have a genuine x-component (old code hardcoded Bx = 0)."""
        pts = [(0.0, 0.0), (10.0, 10.0)]
        sensor = _sensor(5.0, 5.0, 2.0)
        got = _run(pts, sensor)
        self.assertNotAlmostEqual(got.b_center_vector[0], 0.0, places=9)

    def test_on_axis_sensor_reads_zero(self):
        """Sensor exactly on the wire axis: the true field vanishes outside
        the segment span; the code must not fabricate a value."""
        pts = [(0.0, 0.0), (10.0, 0.0)]
        sensor = _sensor(5.0, 0.0, 0.8)
        got = _run(pts, sensor)
        self.assertAlmostEqual(got.b_center_mt, 0.0, places=12)

    def test_grid_matches_point_function(self):
        """b_field_grid_mt and compute_b_field_from_current must agree —
        same physics, polyline (not straight) trace."""
        pts = [(0.0, 0.0), (4.0, 0.0), (8.0, 3.0)]
        grid = b_field_grid_mt(pts, 0.8, 1.0, np.array([4.0]), np.array([0.5]), 1.8)
        sensor = _sensor(4.0, 0.5, 1.8, half=1e-9)
        point = _run(pts, sensor).b_center_mt
        self.assertAlmostEqual(float(grid[0, 0]), point,
                               delta=1e-9 * max(point, 1e-12))


if __name__ == "__main__":
    unittest.main()
