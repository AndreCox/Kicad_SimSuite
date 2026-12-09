"""Unit tests for simsuite.em.field_visualizer_3d (no real simulation needed)."""
from __future__ import annotations

import numpy as np
import pytest

from simsuite.em.field_reader import FieldData
from simsuite.em.field_visualizer_3d import (
    ContextBox,
    _in_plane_components,
    load_peak_snapshot,
    render_cut_plane,
    render_isosurfaces,
)


def _synthetic_field(nx=6, ny=5, nz=4) -> FieldData:
    """Small deterministic field: a gaussian blob strongest at the centre."""
    x = np.linspace(-5.0, 5.0, nx)
    y = np.linspace(-4.0, 4.0, ny)
    z = np.linspace(0.0, 2.0, nz)
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    r2 = (X - 0.0) ** 2 + (Y - 0.0) ** 2 + (Z - 1.0) ** 2
    env = np.exp(-r2 / 4.0)
    fv = np.stack([env, 0.5 * env, -env], axis=0)  # (3, nx, ny, nz)
    return FieldData(
        mesh_x=x, mesh_y=y, mesh_z=z, field_values=fv,
        timestep=0, time_s=1e-9, dump_type=0,
    )


def _write_synthetic_h5(path, snapshots):
    """Write a minimal openEMS-style HDF5 field dump.

    snapshots: list of (FieldData) — written in time order with 162-step keys.
    """
    import h5py
    with h5py.File(path, 'w') as f:
        mesh = f.create_group('/Mesh')
        mesh.attrs['mesh_scaling'] = 1.0
        fd0 = snapshots[0]
        mesh.create_dataset('x', data=fd0.mesh_x)
        mesh.create_dataset('y', data=fd0.mesh_y)
        mesh.create_dataset('z', data=fd0.mesh_z)
        td = f.create_group('/FieldData/TD')
        for i, fd in enumerate(snapshots):
            ds = td.create_dataset(f'{i * 162:08d}', data=fd.field_values)
            ds.attrs['d_order'] = 'NXYZ'
            ds.attrs['time'] = np.array([fd.time_s], dtype=np.float32)


class TestLoadPeakSnapshot:
    def test_picks_strongest_snapshot(self, tmp_path):
        fd_mid = _synthetic_field()
        fd_mid.field_values = fd_mid.field_values * 0.1   # weak
        fd_strong = _synthetic_field()
        fd_strong.field_values = fd_strong.field_values * 5.0  # strong
        fd_strong.time_s = 2e-9
        fd_last = _synthetic_field()
        fd_last.field_values = fd_last.field_values * 0.5
        fd_last.time_s = 3e-9
        p = tmp_path / 'Efield.h5'
        _write_synthetic_h5(p, [fd_mid, fd_strong, fd_last])

        fd, peak = load_peak_snapshot(p)
        assert fd.timestep == 162
        assert peak == pytest.approx(5.0 * float(_synthetic_field().magnitude.max()))

    def test_stride_refines_to_true_peak(self, tmp_path):
        # true peak at index 4, hidden between coarse-scan samples (stride 3
        # sees indices 0/3/6 -> best coarse = 3; refinement window must find 4)
        scales = [1.0, 1.5, 2.0, 2.5, 9.0, 2.5, 2.0, 1.5, 1.0]
        fds = []
        for i, scale in enumerate(scales):
            fd = _synthetic_field()
            fd.field_values = fd.field_values * scale
            fd.time_s = (i + 1) * 1e-9
            fds.append(fd)
        p = tmp_path / 'Efield.h5'
        _write_synthetic_h5(p, fds)

        fd, peak = load_peak_snapshot(p, stride=3)
        assert fd.timestep == 4 * 162
        assert peak == pytest.approx(
            9.0 * float(_synthetic_field().magnitude.max()), rel=1e-6)

    def test_empty_file_raises(self, tmp_path):
        import h5py
        p = tmp_path / 'empty.h5'
        with h5py.File(p, 'w') as f:
            f.create_group('/Mesh')
            td = f.create_group('/FieldData/TD')  # no datasets
        with pytest.raises(ValueError, match='No field data'):
            load_peak_snapshot(p)


class TestInPlaneComponents:
    def test_mappings(self):
        assert _in_plane_components('x') == (1, 2)  # Ey, Ez
        assert _in_plane_components('y') == (0, 2)  # Ex, Ez
        assert _in_plane_components('z') == (0, 1)  # Ex, Ey
        assert _in_plane_components('Y') == (0, 2)  # case-insensitive


class TestRenderCutPlane:
    def test_writes_png(self, tmp_path):
        fd = _synthetic_field()
        out = tmp_path / 'cut.png'
        p = render_cut_plane(fd, out, axis='y', position=0.0)
        assert p.exists() and p.stat().st_size > 1000

    def test_region_crop(self, tmp_path):
        fd = _synthetic_field()
        out = tmp_path / 'cut_crop.png'
        p = render_cut_plane(fd, out, axis='y', position=0.0, region=(-2.0, 2.0, 0.0, 2.0))
        assert p.exists() and p.stat().st_size > 1000

    def test_region_with_no_mesh_lines_raises(self, tmp_path):
        fd = _synthetic_field()
        with pytest.raises(ValueError, match='no mesh lines'):
            render_cut_plane(fd, tmp_path / 'x.png', axis='y', region=(100.0, 200.0, 0.0, 1.0))


class TestRenderIsosurfaces:
    def test_writes_png(self, tmp_path):
        vtk = pytest.importorskip('vtk')
        fd = _synthetic_field(nx=12, ny=10, nz=8)
        out = tmp_path / 'iso.png'
        ctx = [ContextBox('box', (-5, 5, -4, 4, 0, 2), opacity=0.1)]
        p = render_isosurfaces(fd, out, context=ctx, levels=(0.1, 0.5))
        assert p.exists() and p.stat().st_size > 1000

    def test_zero_field_raises(self, tmp_path):
        vtk = pytest.importorskip('vtk')
        fd = _synthetic_field()
        fd.field_values = np.zeros_like(fd.field_values)
        with pytest.raises(ValueError, match='zero everywhere'):
            render_isosurfaces(fd, tmp_path / 'iso.png')

    def test_boundary_mask_partial_renders(self, tmp_path):
        vtk = pytest.importorskip('vtk')
        fd = _synthetic_field(nx=12, ny=10, nz=8)
        out = tmp_path / 'iso_masked.png'
        p = render_isosurfaces(fd, out, boundary_mask_cells=1,
                               levels=(0.1, 0.5))
        assert p.exists() and p.stat().st_size > 1000

    def test_boundary_mask_removes_shell_only_field(self, tmp_path):
        vtk = pytest.importorskip('vtk')
        fd = _synthetic_field(nx=12, ny=10, nz=8)
        fd.field_values = np.zeros_like(fd.field_values)
        fd.field_values[0, 0, 0, 0] = 2.0   # corner node: inside the shell
        # masking one cell layer deletes the only non-zero node -> guard fires
        with pytest.raises(ValueError, match='zero everywhere'):
            render_isosurfaces(fd, tmp_path / 'masked.png',
                               boundary_mask_cells=1)
        # without the mask the same field renders
        p = render_isosurfaces(fd, tmp_path / 'unmasked.png')
        assert p.exists() and p.stat().st_size > 1000