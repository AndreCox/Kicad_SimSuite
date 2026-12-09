from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct
import numpy as np

# openEMS field dump types -> short names (shared by FieldData and the readers).
_FIELD_TYPE_NAMES = {0: 'E', 1: 'H', 2: 'J', 3: 'RotH', 4: 'D', 5: 'B'}


@dataclass
class FieldData:
    mesh_x: np.ndarray
    mesh_y: np.ndarray
    mesh_z: np.ndarray
    field_values: np.ndarray
    timestep: int
    time_s: float
    dump_type: int
    component_names: tuple[str, ...] = ('Ex', 'Ey', 'Ez')

    @property
    def magnitude(self) -> np.ndarray:
        return np.sqrt(np.sum(self.field_values ** 2, axis=0))

    def slice_2d(self, axis: str, position: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        axis_map = {'x': 0, 'y': 1, 'z': 2}
        ax = axis_map.get(axis.lower())
        if ax is None:
            raise ValueError(f"Invalid axis: {axis}, use 'x', 'y', or 'z'")
        axes_order = [(1, 2), (0, 2), (0, 1)]
        slice_axes = axes_order[ax]
        coords = [self.mesh_x, self.mesh_y, self.mesh_z]
        idx = np.argmin(np.abs(coords[ax] - position))
        actual_pos = coords[ax][idx]
        # field_values is laid out (component, x, y, z): the component occupies
        # axis 0, so spatial axis `ax` (0=x,1=y,2=z) lives at field axis ax+1.
        field_slice = np.take(self.field_values, idx, axis=ax + 1)
        dx = coords[slice_axes[0]]
        dy = coords[slice_axes[1]]
        return dx, dy, field_slice, actual_pos

    @property
    def dims(self) -> tuple[int, int, int]:
        return self.field_values.shape[1:]

    @property
    def dump_type_name(self) -> str:
        """Short field-type name (E/H/J/...).  plot_field_slice and the UI read
        this off a FieldData instance, so it must live here, not only on the
        reader."""
        return _FIELD_TYPE_NAMES.get(self.dump_type, f'Unknown({self.dump_type})')


class HDF5FieldReader:
    def __init__(self):
        self._file = None
        self._path: str | None = None

    def open(self, path: str):
        import h5py
        self._file = h5py.File(path, 'r')
        self._path = path

    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = None

    @property
    def dump_type(self) -> int:
        return self._file.attrs.get('dump_type', 0)

    @property
    def dump_type_name(self) -> str:
        return _FIELD_TYPE_NAMES.get(self.dump_type, f'Unknown({self.dump_type})')

    @property
    def component_names(self) -> tuple[str, ...]:
        prefix = self.dump_type_name
        return (f'{prefix}x', f'{prefix}y', f'{prefix}z')

    @property
    def mesh_files(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        mesh = self._file['/Mesh']
        # openEMS stores mesh line coordinates in METRES and writes
        # `mesh_scaling` = the simulation length unit in metres (e.g. 1e-3 for a
        # mm-based sim).  SimSuite works in mm, so convert metres -> drawing
        # units (mm) by DIVIDING by the scaling.  (See openEMS/python/
        # openEMS/utilities.py `_ReadMesh` / HDF5Dump docstring.)
        scaling = float(mesh.attrs.get('mesh_scaling', 1.0)) or 1.0
        x = mesh['x'][:] / scaling
        y = mesh['y'][:] / scaling
        z = mesh['z'][:] / scaling
        return x, y, z

    @property
    def timestep_keys(self) -> list[str]:
        td = self._file.get('/FieldData/TD')
        if td is None:
            return []
        return sorted(td.keys(), key=lambda k: int(k))

    def timestep_count(self) -> int:
        return len(self.timestep_keys)

    def read_timestep(self, index: int = 0) -> FieldData:
        keys = self.timestep_keys
        if not keys:
            raise ValueError('No field data found in file')
        key = keys[min(index, len(keys) - 1)]
        td = self._file['/FieldData/TD']
        ds = td[key]
        data = ds[:]
        time_val = ds.attrs.get('time', [0.0])[0]
        x, y, z = self.mesh_files
        return FieldData(
            mesh_x=x, mesh_y=y, mesh_z=z,
            field_values=data,
            timestep=int(key),
            time_s=float(time_val),
            dump_type=self.dump_type,
            component_names=self.component_names,
        )

    @property
    def all_timesteps(self) -> list[FieldData]:
        return [self.read_timestep(i) for i in range(len(self.timestep_keys))]


class VTKFieldReader:
    def __init__(self):
        self._reader = None
        self._path: str | None = None

    def open(self, path: str):
        import vtkmodules.all as vtk
        self._reader = vtk.vtkXMLRectilinearGridReader()
        self._reader.SetFileName(path)
        self._reader.Update()
        self._path = path

    def close(self):
        self._reader = None

    def read_field(self) -> FieldData:
        if self._reader is None:
            raise RuntimeError('No file loaded')
        import vtkmodules.util.numpy_support as np_support
        from vtkmodules.util.numpy_support import vtk_to_numpy

        grid = self._reader.GetOutput()
        x_arr = vtk_to_numpy(grid.GetXCoordinates())
        y_arr = vtk_to_numpy(grid.GetYCoordinates())
        z_arr = vtk_to_numpy(grid.GetZCoordinates())

        pd = grid.GetPointData()
        array_name = pd.GetArrayName(0)
        vtk_array = pd.GetArray(0)
        if vtk_array is None:
            raise RuntimeError(f'No point data arrays found, names: {[pd.GetArrayName(i) for i in range(pd.GetNumberOfArrays())]}')
        data = vtk_to_numpy(vtk_array)
        nx, ny, nz = len(x_arr), len(y_arr), len(z_arr)
        data_3d = data.reshape(nz, ny, nx, 3).transpose(3, 2, 1, 0)
        return FieldData(
            mesh_x=x_arr, mesh_y=y_arr, mesh_z=z_arr,
            field_values=data_3d,
            timestep=0, time_s=0.0,
            dump_type=0,
            component_names=(f'{array_name}_x', f'{array_name}_y', f'{array_name}_z'),
        )
