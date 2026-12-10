"""3D EM-field visualization for openEMS field dumps.

openEMS writes time-domain field snapshots to HDF5 (``Efield.h5`` /
``Hfield.h5``).  This module turns them into pictures:

* :func:`render_isosurfaces` — offscreen VTK render of |E|/|H| isosurfaces
  at two threshold levels, with optional PCB geometry context boxes
  (substrate, ground plane, traces) so the 3D structure reads clearly.
* :func:`render_cut_plane` — matplotlib heatmap of |field| on an arbitrary
  cut plane (x/y/z) with in-plane field vectors overlaid; the classic
  microstrip cross-section view.
* :func:`load_peak_snapshot` — picks the snapshot with the strongest field
  out of a dump file (optionally scanning every Nth snapshot first).

VTK and matplotlib are imported lazily so the rest of SimSuite never pays
for them unless rendering is requested.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from simsuite.em.field_reader import FieldData, HDF5FieldReader


@dataclass
class ContextBox:
    """Axis-aligned box describing part of the PCB geometry, in mm.

    ``bounds`` is ``(x0, x1, y0, y1, z0, z1)``.  Rendered as wireframe edges
    always; as a translucent solid when ``opacity > 0``.
    """

    label: str
    bounds: tuple[float, float, float, float, float, float]
    color: tuple[float, float, float] = (0.4, 0.4, 0.45)
    opacity: float = 0.0
    wireframe: bool = True


# --------------------------------------------------------------------------
# snapshot selection
# --------------------------------------------------------------------------

def _peak_magnitude(fd: FieldData) -> float:
    return float(np.max(fd.magnitude))


def find_field_dump(sim_dirs: Sequence[Path | str]) -> str | None:
    """Locate an openEMS E/H field dump under the given sim directories.

    Checks ``<dir>/run_msl/Efield.h5`` (the standard openEMS run layout),
    then ``<dir>/Efield.h5``, preferring E over H fields.
    """
    for base in sim_dirs:
        base = Path(base)
        for sub in (base / 'run_msl', base):
            for name in ('Efield.h5', 'Hfield.h5'):
                p = sub / name
                if p.exists():
                    return str(p)
    return None


def load_peak_snapshot(
    h5_path: str | Path,
    *,
    stride: int = 1,
) -> tuple[FieldData, float]:
    """Return ``(FieldData, peak_magnitude)`` of the strongest snapshot.

    With ``stride > 1`` only every stride-th snapshot is read for the coarse
    scan; the winner is then refined over its ``stride`` neighbours so the
    true peak is not missed.
    """
    reader = HDF5FieldReader()
    reader.open(str(h5_path))
    try:
        n = reader.timestep_count()
        if n == 0:
            raise ValueError(f'No field data found in file: {h5_path}')
        stride = max(1, min(stride, n))

        coarse_idx = list(range(0, n, stride))
        best_i, best_mag = coarse_idx[0], -1.0
        for i in coarse_idx:
            mag = _peak_magnitude(reader.read_timestep(i))
            if mag > best_mag:
                best_i, best_mag = i, mag

        lo = max(0, best_i - stride)
        hi = min(n, best_i + stride + 1)
        for i in range(lo, hi):
            fd = reader.read_timestep(i)
            mag = _peak_magnitude(fd)
            if mag > best_mag:
                best_i, best_mag = i, mag

        fd = reader.read_timestep(best_i)
        return fd, _peak_magnitude(fd)
    finally:
        reader.close()


# --------------------------------------------------------------------------
# VTK isosurface rendering
# --------------------------------------------------------------------------

def _build_rectilinear_grid(fd: FieldData, scalars: np.ndarray):
    """vtkRectilinearGrid from the dump's (possibly non-uniform) mesh lines.

    ``scalars`` has shape ``(nx, ny, nz)`` matching ``fd.dims``.  VTK orders
    rectilinear points x-fastest, hence the Fortran-order flatten.
    """
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk

    nx, ny, nz = fd.dims
    grid = vtk.vtkRectilinearGrid()
    grid.SetDimensions(nx, ny, nz)
    grid.SetXCoordinates(numpy_to_vtk(np.ascontiguousarray(fd.mesh_x)))
    grid.SetYCoordinates(numpy_to_vtk(np.ascontiguousarray(fd.mesh_y)))
    grid.SetZCoordinates(numpy_to_vtk(np.ascontiguousarray(fd.mesh_z)))
    arr = numpy_to_vtk(np.ascontiguousarray(scalars.ravel(order='F')))
    arr.SetName('mag')
    grid.GetPointData().AddArray(arr)
    grid.GetPointData().SetActiveScalars('mag')
    return grid


def _add_context_actors(ren, context: list[ContextBox]) -> None:
    import vtk

    for box in context:
        x0, x1, y0, y1, z0, z1 = box.bounds
        cube = vtk.vtkCubeSource()
        cube.SetBounds(x0, x1, y0, y1, z0, z1)
        if box.wireframe:
            edges = vtk.vtkFeatureEdges()
            edges.SetInputConnection(cube.GetOutputPort())
            edges.BoundaryEdgesOn()
            edges.FeatureEdgesOn()
            edges.NonManifoldEdgesOff()
            mapper = vtk.vtkPolyDataMapper()
            mapper.SetInputConnection(edges.GetOutputPort())
            actor = vtk.vtkActor()
            actor.SetMapper(mapper)
            actor.GetProperty().SetColor(*box.color)
            actor.GetProperty().SetLineWidth(2.0)
            ren.AddActor(actor)
        if box.opacity > 0.0:
            mapper = vtk.vtkPolyDataMapper()
            mapper.SetInputConnection(cube.GetOutputPort())
            actor = vtk.vtkActor()
            actor.SetMapper(mapper)
            actor.GetProperty().SetColor(*box.color)
            actor.GetProperty().SetOpacity(box.opacity)
            actor.GetProperty().SetInterpolationToFlat()
            ren.AddActor(actor)


def render_isosurfaces(
    fd: FieldData,
    out_png: str | Path,
    *,
    levels: tuple[float, float] | None = None,
    context: list[ContextBox] | None = None,
    size: tuple[int, int] = (1600, 1200),
    camera_azimuth: float = 35.0,
    camera_elevation: float = 22.0,
    zoom: float = 1.0,
    boundary_mask_cells: int = 0,
    title: str = '',
    unit: str = '',
    level_colors: tuple[tuple[float, float, float], tuple[float, float, float]] = (
        (0.15, 0.45, 0.85),  # low level: blue shell, translucent
        (0.90, 0.30, 0.10),  # high level: hot core, opaque
    ),
    background: tuple[float, float, float] = (0.97, 0.97, 0.98),
) -> Path:
    """Render |field| isosurfaces of ``fd`` to ``out_png`` and return the path.

    ``levels`` are absolute thresholds in field units; when ``None`` they are
    derived from the 60th/88th percentile of the non-zero magnitudes, which
    is robust against a single hot pixel (e.g. at a port corner).

    ``boundary_mask_cells`` zeroes the outermost N mesh layers before
    contouring and level selection.  Fields in the PML/absorber region are
    numerical residuals rather than physical-domain fields; unmasked, they
    can slice isosurfaces open at the domain boundary (flat clipped patches
    pressed against the walls in the render).  No-op when the grid is too
    small to mask (``min(dims) <= 2 * N``) — there the mask would delete
    the field entirely.
    """
    import vtk

    mag = fd.magnitude
    n_mask = int(boundary_mask_cells)
    if n_mask > 0 and min(mag.shape) > 2 * n_mask:
        mag = mag.copy()
        mag[:n_mask] = 0.0
        mag[-n_mask:] = 0.0
        mag[:, :n_mask] = 0.0
        mag[:, -n_mask:] = 0.0
        mag[:, :, :n_mask] = 0.0
        mag[:, :, -n_mask:] = 0.0
    nonzero = mag[mag > 0]
    if nonzero.size == 0:
        raise ValueError('Field magnitude is zero everywhere — nothing to render')
    if levels is None:
        lo_pct, hi_pct = np.percentile(nonzero, (60.0, 88.0))
        levels = (float(lo_pct), float(hi_pct))

    grid = _build_rectilinear_grid(fd, mag)

    ren = vtk.vtkRenderer()
    ren.SetBackground(*background)

    # two isosurface shells: translucent outer (weaker field), opaque inner
    for value, color, opacity in zip(levels, level_colors, (0.35, 0.95)):
        c = vtk.vtkContourFilter()
        c.SetInputData(grid)
        c.SetValue(0, value)
        c.Update()
        if c.GetOutput().GetNumberOfCells() == 0:
            continue
        normals = vtk.vtkPolyDataNormals()
        normals.SetInputConnection(c.GetOutputPort())
        normals.SetFeatureAngle(45.0)
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(normals.GetOutputPort())
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(*color)
        actor.GetProperty().SetOpacity(opacity)
        actor.GetProperty().SetSpecular(0.4)
        ren.AddActor(actor)

    if context:
        _add_context_actors(ren, context)

    ren.ResetCamera()
    cam = ren.GetActiveCamera()
    cam.Azimuth(camera_azimuth)
    cam.Elevation(camera_elevation)
    if zoom != 1.0:
        cam.Zoom(zoom)
    ren.ResetCameraClippingRange()

    if title:
        text = vtk.vtkTextActor()
        text.SetInput(title)
        text.GetTextProperty().SetFontSize(26)
        text.GetTextProperty().SetColor(0.15, 0.15, 0.2)
        text.SetDisplayPosition(24, 24)
        ren.AddActor2D(text)
        if unit:
            note = vtk.vtkTextActor()
            note.SetInput(unit)
            note.GetTextProperty().SetFontSize(20)
            note.GetTextProperty().SetColor(0.35, 0.35, 0.4)
            note.SetDisplayPosition(24, 60)
            ren.AddActor2D(note)

    rw = vtk.vtkRenderWindow()
    rw.SetOffScreenRendering(1)
    rw.AddRenderer(ren)
    rw.SetSize(*size)
    rw.Render()

    w2i = vtk.vtkWindowToImageFilter()
    w2i.SetInput(rw)
    w2i.Update()
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    png = vtk.vtkPNGWriter()
    png.SetFileName(str(out))
    png.SetInputConnection(w2i.GetOutputPort())
    png.Write()
    return out


# --------------------------------------------------------------------------
# matplotlib cut-plane rendering
# --------------------------------------------------------------------------

def _in_plane_components(cut_axis: str) -> tuple[int, int]:
    """Indices of the two field components lying in the cut plane."""
    mapping = {'x': (1, 2), 'y': (0, 2), 'z': (0, 1)}  # -> (Ey,Ez)/(Ex,Ez)/(Ex,Ey)
    return mapping[cut_axis.lower()]


def render_cut_plane(
    fd: FieldData,
    out_png: str | Path,
    *,
    axis: str = 'y',
    position: float | None = None,
    region: tuple[float, float, float, float] | None = None,
    vectors: bool = True,
    arrow_stride: int = 3,
    cmap: str = 'turbo',
    title: str = '',
    unit: str = '',
    figsize: tuple[float, float] = (11.0, 5.5),
    dpi: int = 160,
) -> Path:
    """Heatmap of |field| on a cut plane + in-plane vectors, saved to PNG.

    ``position`` defaults to the plane through the domain centre along
    ``axis``.  ``region`` optionally crops to ``(h0, h1, v0, v1)`` mm in the
    two in-plane coordinates (useful to zoom onto a trace instead of the
    whole padded domain).  Axis labels, colourbar and title are derived
    from the data.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    if position is None:
        coords = {'x': fd.mesh_x, 'y': fd.mesh_y, 'z': fd.mesh_z}[axis.lower()]
        position = float(0.5 * (coords[0] + coords[-1]))

    cx, cy, fslice, actual_pos = fd.slice_2d(axis, position)
    mag = np.sqrt(np.sum(fslice ** 2, axis=0))  # (h, v)

    i0, i1 = _in_plane_components(axis)
    u, v = fslice[i0], fslice[i1]

    if region is not None:
        h0, h1, v0, v1 = region
        hm = (cx >= h0) & (cx <= h1)
        vm = (cy >= v0) & (cy <= v1)
        if not hm.any() or not vm.any():
            raise ValueError(f'region {region} contains no mesh lines for axis={axis}')
        cx, cy = cx[hm], cy[vm]
        mag = mag[np.ix_(hm, vm)]
        u, v = u[np.ix_(hm, vm)], v[np.ix_(hm, vm)]

    # percentile-clip so one hot cell does not wash out the colormap
    vmax = float(np.percentile(mag, 99.5)) or float(mag.max()) or 1.0

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    extent = (float(cx[0]), float(cx[-1]), float(cy[0]), float(cy[-1]))
    im = ax.imshow(
        mag.T, origin='lower', extent=extent, cmap=cmap,
        vmin=0.0, vmax=vmax, aspect='equal', interpolation='bilinear',
    )
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    unit_label = f' [{unit}]' if unit else ''
    cbar.set_label(f'|{fd.dump_type_name}|{unit_label}')

    if vectors:
        X, Y = np.meshgrid(cx, cy, indexing='ij')
        umax = max(float(np.max(np.abs(u))), float(np.max(np.abs(v)))) or 1.0
        # scale arrows off the geometric mean of the spans so they stay
        # readable on both wide-flat cuts (x-z) and square ones (x-y)
        span = float(np.sqrt((cx[-1] - cx[0]) * (cy[-1] - cy[0])))
        scale = 0.05 * span / umax
        s = max(1, arrow_stride)
        ax.quiver(
            X[::s, ::s], Y[::s, ::s],
            u[::s, ::s] * scale, v[::s, ::s] * scale,
            color='white', alpha=0.85, linewidths=0.7,
            headwidth=4.0, headlength=5.0, scale_units='xy', angles='xy',
        )

    # label both in-plane axes explicitly (cut axis is excluded)
    cut_i = 'xyz'.index(axis.lower())
    h_name, v_name = [n for j, n in enumerate('xyz') if j != cut_i]
    ax.set_xlabel(f'{h_name} [mm]')
    ax.set_ylabel(f'{v_name} [mm]')
    ax.set_title(title or f'|field| on {axis}-cut at {axis}={actual_pos:.2f} mm', fontsize=12)
    ax.grid(True, color='white', alpha=0.25, linewidth=0.5)

    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out
