"""Tests for simsuite.em.field_reader — HDF5 field dump reading.

Guards the mesh unit conversion: openEMS stores mesh line coordinates in
METRES and writes `mesh_scaling` = the sim length unit in metres (1e-3 for a
mm-based sim).  SimSuite works in mm, so mesh_files must DIVIDE by scaling
(metres -> mm), not multiply.  A regression here would make every field plot
show axes 1e6x too small.
"""
import os
import tempfile
import unittest

import numpy as np

try:
    import h5py
    HAS_H5PY = True
except ImportError:  # pragma: no cover
    HAS_H5PY = False

from simsuite.em.field_reader import FieldData, HDF5FieldReader


def _make_synthetic_hdf5(path, nx=4, ny=3, nz=2, scaling=1e-3, dump_type=0):
    """Write a minimal file matching openEMS's HDF5 field-dump layout.

    Mesh coordinates are stored in METRES (as openEMS does); with scaling=1e-3
    a coord of 0.002 m is 2 mm.
    """
    x_m = np.linspace(0.001, 0.004, nx)   # metres: 1..4 mm
    y_m = np.linspace(0.000, 0.002, ny)   # metres: 0..2 mm
    z_m = np.linspace(0.000, 0.0008, nz)  # metres: 0..0.8 mm
    with h5py.File(path, 'w') as f:
        f.attrs['dump_type'] = np.int32(dump_type)
        mesh = f.create_group('Mesh')
        mesh.attrs['mesh_type'] = np.int32(0)
        mesh.attrs['mesh_scaling'] = np.float64(scaling)
        mesh.create_dataset('x', data=x_m)
        mesh.create_dataset('y', data=y_m)
        mesh.create_dataset('z', data=z_m)
        td = f.create_group('FieldData').create_group('TD')
        data = np.zeros((3, nx, ny, nz), dtype=np.float32)
        data[0, 0, 0, 0] = 3.0  # Ex component at origin
        ds = td.create_dataset('00000000', data=data)
        ds.attrs['time'] = np.array([1.5e-10], dtype=np.float32)
    return x_m, y_m, z_m


@unittest.skipUnless(HAS_H5PY, 'h5py not installed')
class TestHDF5FieldReaderMeshUnits(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self._tmp.name, 'field.h5')
        self.x_m, self.y_m, self.z_m = _make_synthetic_hdf5(self.path)

    def tearDown(self):
        self._tmp.cleanup()

    def test_mesh_files_converts_metres_to_mm(self):
        r = HDF5FieldReader()
        r.open(self.path)
        try:
            x, y, z = r.mesh_files
            # stored metres / scaling(1e-3) == mm  ->  0.001 m -> 1.0 mm
            self.assertAlmostEqual(x[0], self.x_m[0] / 1e-3, places=6)
            self.assertAlmostEqual(x[-1], 4.0, places=6)   # 0.004 m -> 4 mm
            self.assertAlmostEqual(y[-1], 2.0, places=6)   # 0.002 m -> 2 mm
            self.assertAlmostEqual(z[-1], 0.8, places=6)   # 0.0008 m -> 0.8 mm
            # Regression guard: the old (buggy) code multiplied by scaling,
            # yielding values 1e6x too small.  Assert we are NOT in that regime.
            self.assertGreater(x[-1], 1.0)
        finally:
            r.close()

    def test_mesh_files_default_scaling_is_identity(self):
        # scaling == 1.0 -> metres pass through unchanged (no division artifact)
        p2 = os.path.join(self._tmp.name, 'field_unit.h5')
        _make_synthetic_hdf5(p2, scaling=1.0)
        r = HDF5FieldReader()
        r.open(p2)
        try:
            x, _, _ = r.mesh_files
            self.assertAlmostEqual(x[-1], 0.004, places=9)
        finally:
            r.close()


@unittest.skipUnless(HAS_H5PY, 'h5py not installed')
class TestHDF5FieldReaderRead(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self._tmp.name, 'field.h5')
        _make_synthetic_hdf5(self.path, nx=4, ny=3, nz=2, dump_type=0)

    def tearDown(self):
        self._tmp.cleanup()

    def test_dump_type_and_component_names(self):
        r = HDF5FieldReader()
        r.open(self.path)
        try:
            self.assertEqual(r.dump_type, 0)
            self.assertEqual(r.dump_type_name, 'E')
            self.assertEqual(r.component_names, ('Ex', 'Ey', 'Ez'))
        finally:
            r.close()

    def test_read_timestep_shape_and_mesh(self):
        r = HDF5FieldReader()
        r.open(self.path)
        try:
            fd = r.read_timestep(0)
            self.assertIsInstance(fd, FieldData)
            self.assertEqual(fd.field_values.shape, (3, 4, 3, 2))
            self.assertEqual(fd.dump_type, 0)
            self.assertAlmostEqual(fd.time_s, 1.5e-10, places=15)
            # mesh coords in mm
            self.assertAlmostEqual(fd.mesh_x[-1], 4.0, places=6)
            # magnitude collapses the component axis
            self.assertEqual(fd.magnitude.shape, (4, 3, 2))
            self.assertAlmostEqual(float(fd.magnitude[0, 0, 0]), 3.0, places=5)
        finally:
            r.close()

    def test_timestep_keys_sorted(self):
        r = HDF5FieldReader()
        r.open(self.path)
        try:
            self.assertEqual(r.timestep_count(), 1)
            self.assertEqual(r.timestep_keys, ['00000000'])
        finally:
            r.close()


class TestFieldDataSliceAndName(unittest.TestCase):
    """slice_2d must select the correct spatial plane, and FieldData must expose
    dump_type_name (plot_field_slice / the UI read it off a FieldData)."""

    def _field(self):
        fv = np.zeros((3, 3, 2, 2))          # (component, x, y, z)
        fv[0, 2, 0, 1] = 5.0                 # Ex marker: x idx2, y idx0, z idx1
        return FieldData(mesh_x=np.array([0., 1., 2.]), mesh_y=np.array([0., 1.]),
                         mesh_z=np.array([0., 1.]), field_values=fv, timestep=0,
                         time_s=0.0, dump_type=0)

    def test_z_slice_contains_marker_at_z1(self):
        _, _, fs, _ = self._field().slice_2d('z', 1.0)
        self.assertEqual(fs.shape, (3, 3, 2))
        self.assertTrue(np.any(np.abs(fs[0]) > 4))

    def test_x_slice_contains_marker_at_x2(self):
        _, _, fs, _ = self._field().slice_2d('x', 2.0)
        self.assertEqual(fs.shape, (3, 2, 2))
        self.assertTrue(np.any(np.abs(fs[0]) > 4))

    def test_y_slice_excludes_marker_at_y0(self):
        _, _, fs, _ = self._field().slice_2d('y', 1.0)
        self.assertEqual(fs.shape, (3, 3, 2))
        self.assertFalse(np.any(np.abs(fs[0]) > 4))

    def test_dump_type_name_on_fieldata(self):
        fd = self._field()
        self.assertEqual(fd.dump_type_name, 'E')
        fd.dump_type = 1
        self.assertEqual(fd.dump_type_name, 'H')
        fd.dump_type = 99
        self.assertEqual(fd.dump_type_name, 'Unknown(99)')


if __name__ == '__main__':
    unittest.main()
