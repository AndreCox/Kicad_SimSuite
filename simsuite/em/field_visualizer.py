from __future__ import annotations

from pathlib import Path
import numpy as np

from .field_reader import FieldData, HDF5FieldReader, VTKFieldReader


def plot_field_slice(
    field: FieldData,
    axis: str = 'z',
    position: float | None = None,
    component: int | str = 'mag',
    ax=None,
    cmap: str = 'viridis',
    title: str | None = None,
):
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))

    if position is None:
        mid = {'x': field.mesh_x, 'y': field.mesh_y, 'z': field.mesh_z}
        coord = mid[axis.lower()]
        position = float(np.mean(coord))

    dx, dy, field_slice, actual_pos = field.slice_2d(axis, position)

    if component == 'mag':
        plot_data = np.sqrt(np.sum(field_slice ** 2, axis=0))
        label = f'|{field.dump_type_name}|'
    elif isinstance(component, int) and 0 <= component <= 2:
        plot_data = field_slice[component]
        label = field.component_names[component]
    elif isinstance(component, str) and component in field.component_names:
        idx = field.component_names.index(component)
        plot_data = field_slice[idx]
        label = component
    else:
        plot_data = np.sqrt(np.sum(field_slice ** 2, axis=0))
        label = f'|{field.dump_type_name}|'

    axis_labels = {'x': ('Y', 'Z'), 'y': ('X', 'Z'), 'z': ('X', 'Y')}
    xlabel, ylabel = axis_labels[axis.lower()]

    extent = [dx[0], dx[-1], dy[0], dy[-1]]
    im = ax.imshow(plot_data.T, origin='lower', extent=extent,
                   aspect='auto', cmap=cmap, interpolation='bilinear')
    plt.colorbar(im, ax=ax, label=label)
    ax.set_xlabel(f'{xlabel} (mm)')
    ax.set_ylabel(f'{ylabel} (mm)')
    ax.set_title(title or f'{field.dump_type_name}-field {axis}-slice at {actual_pos:.3f} mm, t={field.time_s:.2e} s')
    return ax


class EMFieldVisualizer:
    def __init__(self):
        self._reader: HDF5FieldReader | VTKFieldReader | None = None
        self._current_field: FieldData | None = None

    def load_hdf5(self, path: str) -> FieldData:
        reader = HDF5FieldReader()
        reader.open(path)
        self._reader = reader
        self._current_field = reader.read_timestep(0)
        return self._current_field

    def load_vtk(self, path: str) -> FieldData:
        reader = VTKFieldReader()
        reader.open(path)
        self._reader = reader
        self._current_field = reader.read_field()
        return self._current_field

    @property
    def is_loaded(self) -> bool:
        return self._current_field is not None

    @property
    def field(self) -> FieldData | None:
        return self._current_field

    @property
    def timestep_count(self) -> int:
        if isinstance(self._reader, HDF5FieldReader):
            return self._reader.timestep_count()
        return 1

    def select_timestep(self, index: int) -> FieldData | None:
        if isinstance(self._reader, HDF5FieldReader):
            self._current_field = self._reader.read_timestep(index)
            return self._current_field
        return self._current_field

    def plot_slice(self, **kwargs):
        if self._current_field is None:
            raise RuntimeError('No field data loaded')
        return plot_field_slice(self._current_field, **kwargs)

    def close(self):
        if self._reader is not None:
            self._reader.close()
            self._reader = None
        self._current_field = None
