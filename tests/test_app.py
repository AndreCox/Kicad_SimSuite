"""Tests for the app layer (config, field calculator)."""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simsuite.app.config import SimSuiteConfig
from simsuite.app.field_calculator import (
    SensorRegion,
    compute_b_field_from_current,
    extract_field_slice,
)


class TestConfig(unittest.TestCase):
    def test_config_creates(self):
        cfg = SimSuiteConfig()
        # openEMS likely not installed in test env
        self.assertIsInstance(cfg.openems_available, bool)
        self.assertIsInstance(cfg.default_fdtd_resolution_mm, float)

    def test_detect_returns_something_or_none(self):
        # Should not crash even if openEMS not installed
        from simsuite.app.config import _detect_openems_prefix, _detect_openems_python
        result = _detect_openems_python()
        self.assertTrue(result is None or isinstance(result, str))
        result = _detect_openems_prefix()
        self.assertTrue(result is None or isinstance(result, str))

    def test_refresh_openems_rerunnable(self):
        """refresh_openems() must be safely re-runnable (point-of-use install).

        The EM panel offers an h5py install at runtime; after it succeeds the
        config must re-detect without a restart.  Both phases assert the
        reason string only — deterministic regardless of whether the test
        environment happens to have openEMS importable:
        blocked-with-h5py → 'h5py missing'; unblocked → 'analytical only'
        (returned for both a successful and a non-h5py-failed import).
        """
        import builtins
        real_import = builtins.__import__
        block = {"on": True}

        def fake_import(name, *args, **kwargs):
            if block["on"] and (name == "openEMS" or name.startswith("openEMS.")):
                raise ImportError("No module named 'h5py'")
            return real_import(name, *args, **kwargs)

        cfg = SimSuiteConfig()
        builtins.__import__ = fake_import
        try:
            cfg.refresh_openems()
            self.assertEqual(cfg.openems_unavailable_reason(), "h5py missing")
        finally:
            builtins.__import__ = real_import

        cfg.refresh_openems()
        self.assertIsInstance(cfg.openems_available, bool)
        self.assertEqual(cfg.openems_unavailable_reason(), "analytical only")


class TestSensorRegion(unittest.TestCase):
    def test_volume(self):
        s = SensorRegion("test", 0, 10, 0, 10, 0, 1)
        self.assertAlmostEqual(s.volume_mm3, 100.0)

    def test_center(self):
        s = SensorRegion("test", 0, 10, 0, 10, 0, 1)
        self.assertAlmostEqual(s.center, (5.0, 5.0, 0.5))


class TestBiotSavart(unittest.TestCase):
    def test_b_field_above_wire(self):
        """B-field at distance r from a long straight wire: B = mu0*I/(2*pi*r).

        Place sensor offset in y-direction so it's not on the wire.
        """
        sensor = SensorRegion(
            "test", x_min=-1, x_max=1, y_min=3, y_max=5, z_min=-1, z_max=1,
        )
        # Horizontal wire from (-10,0,0) to (10,0,0), sensor centered at y=4
        result = compute_b_field_from_current(
            mesh_x=np.linspace(-5, 5, 100),
            mesh_y=np.linspace(-5, 5, 100),
            mesh_z=np.linspace(-2, 2, 20),
            current_a=1.0,
            trace_points=[(-10.0, 0.0), (10.0, 0.0)],
            trace_z_mm=0.0,
            trace_width_mm=0.3,
            sensor_region=sensor,
        )
        self.assertGreater(result.b_center_mt, 0)
        self.assertGreater(result.mutual_inductance_nh, 0)
        # B = mu0*I/(2*pi*r) = 4*pi*1e-7 * 1 / (2*pi*0.004) = 2e-7/0.004 = 5e-5 T = 0.05 mT
        # (sensor at y=4mm = 0.004m)
        self.assertGreater(result.b_center_mt, 0.01)  # at least 0.01 mT

    def test_b_field_scales_with_current(self):
        """Doubling current should double B-field."""
        points = [(-10.0, 0.0), (10.0, 0.0)]
        sensor1 = SensorRegion(
            "s1", x_min=-1, x_max=1, y_min=3, y_max=5, z_min=-1, z_max=1,
        )
        sensor2 = SensorRegion(
            "s2", x_min=-1, x_max=1, y_min=3, y_max=5, z_min=-1, z_max=1,
        )
        r1 = compute_b_field_from_current(
            mesh_x=np.linspace(-5, 5, 50),
            mesh_y=np.linspace(-5, 5, 50),
            mesh_z=np.linspace(-2, 2, 10),
            current_a=1.0, trace_points=points,
            trace_z_mm=0.0, trace_width_mm=0.3, sensor_region=sensor1,
        )
        r2 = compute_b_field_from_current(
            mesh_x=np.linspace(-5, 5, 50),
            mesh_y=np.linspace(-5, 5, 50),
            mesh_z=np.linspace(-2, 2, 10),
            current_a=2.0, trace_points=points,
            trace_z_mm=0.0, trace_width_mm=0.3, sensor_region=sensor2,
        )
        ratio = r2.b_center_mt / r1.b_center_mt
        self.assertAlmostEqual(ratio, 2.0, delta=0.1)

    def test_b_field_drops_with_distance(self):
        """B-field should decrease with distance from wire."""
        points = [(-10.0, 0.0), (10.0, 0.0)]
        sensor_near = SensorRegion(
            "near", x_min=-1, x_max=1, y_min=1, y_max=3, z_min=-1, z_max=1,
        )
        sensor_far = SensorRegion(
            "far", x_min=-1, x_max=1, y_min=10, y_max=12, z_min=-1, z_max=1,
        )

        r_near = compute_b_field_from_current(
            mesh_x=np.linspace(-5, 5, 50),
            mesh_y=np.linspace(-5, 15, 150),
            mesh_z=np.linspace(-2, 2, 10),
            current_a=1.0, trace_points=points,
            trace_z_mm=0.0, trace_width_mm=0.3, sensor_region=sensor_near,
        )
        r_far = compute_b_field_from_current(
            mesh_x=np.linspace(-5, 5, 50),
            mesh_y=np.linspace(-5, 15, 150),
            mesh_z=np.linspace(-2, 2, 10),
            current_a=1.0, trace_points=points,
            trace_z_mm=0.0, trace_width_mm=0.3, sensor_region=sensor_far,
        )
        self.assertGreater(r_near.b_center_mt, r_far.b_center_mt)


class TestBiotSavartGuards(unittest.TestCase):
    """compute_b_field_from_current must fail loudly, not silently return 0."""

    @staticmethod
    def _sensor():
        return SensorRegion("s", x_min=-1, x_max=1, y_min=3, y_max=5, z_min=-1, z_max=1)

    def _call(self, trace_points, current_a=1.0):
        return compute_b_field_from_current(
            mesh_x=np.linspace(-5, 5, 10),
            mesh_y=np.linspace(-5, 5, 10),
            mesh_z=np.linspace(-2, 2, 5),
            current_a=current_a,
            trace_points=trace_points,
            trace_z_mm=0.0,
            trace_width_mm=0.3,
            sensor_region=self._sensor(),
        )

    def test_empty_trace_points_raises(self):
        with self.assertRaises(ValueError):
            self._call([])

    def test_single_point_raises(self):
        with self.assertRaises(ValueError):
            self._call([(0.0, 0.0)])

    def test_all_degenerate_segments_warns_and_returns_zero(self):
        with self.assertLogs("simsuite.app.field_calculator", level="WARNING") as cm:
            result = self._call([(0.0, 0.0), (0.0, 0.0), (0.0, 0.0)])
        self.assertTrue(any("degenerate" in m for m in cm.output))
        self.assertAlmostEqual(result.b_center_mt, 0.0)
        self.assertAlmostEqual(result.mutual_inductance_nh, 0.0)

    def test_partial_degenerate_trace_still_computes(self):
        """One zero-length segment among valid ones must not warn nor zero out."""
        result = self._call([(0.0, 0.0), (0.0, 0.0), (10.0, 0.0)])
        self.assertGreater(result.b_center_mt, 0.0)

    def test_valid_trace_does_not_warn(self):
        import logging
        logger = logging.getLogger("simsuite.app.field_calculator")
        with self.assertNoLogs(logger, level="WARNING"):
            result = self._call([(-10.0, 0.0), (10.0, 0.0)])
        self.assertGreater(result.b_center_mt, 0.0)


class TestExtractFieldSlice(unittest.TestCase):
    def test_slice_extraction(self):
        nx, ny, nz = 20, 30, 10
        mx = np.linspace(0, 20, nx)
        my = np.linspace(0, 30, ny)
        mz = np.linspace(0, 2, nz)
        # E-field: (3, nx, ny, nz)
        field = np.zeros((3, nx, ny, nz))
        field[0, :, :, :] = 1.0  # Ex = 1 everywhere

        sl = extract_field_slice(mx, my, mz, field, "z", 1.0)
        self.assertEqual(sl.axis, "z")
        np.testing.assert_allclose(sl.field_components[0], 1.0, atol=1e-10)


class TestSensorFluxIntegration(unittest.TestCase):
    """Analytical sensor flux is a real surface integral of B·n̂ over the
    sensor face (audit §8) — axis-aware, mask-aware, signed and converged.
    Replaces the old crude |B_center| × bounding-box-area approximation.
    """

    WIRE = ((-500.0, 0.0), (500.0, 0.0))  # long wire ≈ infinite along x

    def _call(self, current_a=1.0, **region_kw):
        bounds = {"x_min": -1, "x_max": 1, "y_min": 3, "y_max": 5,
                  "z_min": -1, "z_max": 1}
        for k in list(region_kw):  # bounding-box overrides, rest -> SensorRegion
            if k in bounds:
                bounds[k] = region_kw.pop(k)
        sensor = SensorRegion("s", **bounds, **region_kw)
        return compute_b_field_from_current(
            mesh_x=np.linspace(-5, 5, 50), mesh_y=np.linspace(-5, 5, 50),
            mesh_z=np.linspace(-2, 2, 20), current_a=current_a,
            trace_points=list(self.WIRE), trace_z_mm=0.0, trace_width_mm=0.3,
            sensor_region=sensor)

    def test_flux_matches_closed_form_infinite_wire(self):
        # Face at z=0 (region centre) over y∈[3,5]mm, wire along x at y=0:
        # Bz = mu0·I/(2πy), uniform in x  =>  Φ = mu0·I·Lx·ln(y2/y1)/(2π).
        expected = 2e-7 * 0.002 * np.log(5.0 / 3.0)  # Wb at I = 1 A
        r = self._call()
        self.assertAlmostEqual(r.flux_webers, expected, delta=0.01 * expected)
        self.assertAlmostEqual(r.mutual_inductance_nh, expected * 1e9,
                               delta=0.01 * expected * 1e9)

    def test_flux_density_stats_not_degenerate(self):
        # Old code returned avg == max == |B_center| by construction.
        r = self._call()
        self.assertGreater(r.flux_density_max_mt, r.flux_density_avg_mt)

    def test_signed_flux_cancels_by_symmetry(self):
        # axis='y': face spans (x, z) at y=4; By is odd in z, so the NET
        # signed flux vanishes exactly on the symmetric midpoint grid —
        # the old magnitude-based code could never produce this.
        r = self._call(axis="y")
        self.assertAlmostEqual(r.flux_webers, 0.0, delta=1e-13)
        self.assertGreater(r.flux_density_max_mt, 0.0)

    def test_mutual_inductance_is_current_independent(self):
        # M = Φ/I must not depend on the (linear) excitation current.
        r1, r3 = self._call(current_a=1.0), self._call(current_a=3.0)
        self.assertAlmostEqual(r3.mutual_inductance_nh,
                               r1.mutual_inductance_nh, delta=1e-6)
        self.assertAlmostEqual(r3.flux_webers / r1.flux_webers, 3.0,
                               delta=0.01)

    def test_circular_mask_scales_flux(self):
        # Disc of r=1mm inside the 2×2mm face captures ≈ π/4 of the flux
        # when B is near-uniform (wire far away at y≈-104mm).
        far = dict(y_min=103, y_max=105)
        rf = self._call(**far)
        rd = self._call(radius_mm=1.0, **far)
        ratio = rd.flux_webers / rf.flux_webers
        self.assertAlmostEqual(ratio, np.pi / 4, delta=0.02)

    def test_degenerate_region_returns_zero_flux(self):
        sensor = SensorRegion("s", x_min=1, x_max=1, y_min=3, y_max=5,
                              z_min=-1, z_max=1)
        r = compute_b_field_from_current(
            mesh_x=np.linspace(-5, 5, 50), mesh_y=np.linspace(-5, 5, 50),
            mesh_z=np.linspace(-2, 2, 20), current_a=1.0,
            trace_points=list(self.WIRE), trace_z_mm=0.0, trace_width_mm=0.3,
            sensor_region=sensor)
        self.assertAlmostEqual(r.flux_webers, 0.0)
        self.assertAlmostEqual(r.flux_density_max_mt, 0.0)


if __name__ == "__main__":
    unittest.main()
