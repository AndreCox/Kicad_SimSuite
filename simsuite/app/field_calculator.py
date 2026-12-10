"""Post-processing for 3D electromagnetic field data.

Provides calculations useful for:
  - Coreless current sensor design (Rogowski coil, Hall effect, fluxgate)
  - Mutual inductance between traces
  - Flux density mapping around conductors
  - Near-field E/H field analysis
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class SensorRegion:
    """Defines a virtual sensor region for flux / field integration."""
    name: str
    # Axis-aligned bounding box in mm
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    z_min: float
    z_max: float
    # For circular/annular sensors: axis + radius
    axis: str = "z"  # "x", "y", or "z"
    radius_mm: float = 0.0
    inner_radius_mm: float = 0.0

    @property
    def volume_mm3(self) -> float:
        return (self.x_max - self.x_min) * (self.y_max - self.y_min) * (self.z_max - self.z_min)

    @property
    def center(self) -> tuple[float, float, float]:
        return (
            (self.x_min + self.x_max) / 2,
            (self.y_min + self.y_max) / 2,
            (self.z_min + self.z_max) / 2,
        )


@dataclass
class FieldSlice:
    """A 2D slice through 3D field data."""
    axis: str  # "x", "y", or "z"
    position_mm: float
    x_coords: np.ndarray  # mesh coordinates along first transverse axis
    y_coords: np.ndarray  # mesh coordinates along second transverse axis
    # field_components shape: (3, ny, nx) for [Ex/Ey/Ez] or [Bx/By/Bz]
    field_components: np.ndarray
    magnitude: np.ndarray  # shape: (ny, nx)


@dataclass
class CurrentSensorResult:
    """Results from a coreless current sensor calculation."""
    sensor_name: str
    trace_net_name: str
    trace_current_a: float  # Amps (from PI solver)

    # B-field at sensor center
    b_center_mt: float  # millitesla
    b_center_vector: tuple[float, float, float]  # (Bx, By, Bz) in Tesla

    # Flux through sensor region
    flux_webers: float
    flux_density_avg_mt: float  # average B over sensor region
    flux_density_max_mt: float

    # Mutual inductance
    mutual_inductance_nh: float  # nanohenries
    coupling_coefficient: float  # dimensionless (0..1 approx)

    # Frequency-dependent results (if available)
    frequency_hz: float = 0.0
    skin_depth_um: float = 0.0


@dataclass
class EMFieldResults:
    """Container for all 3D EM field simulation results."""
    # Field data (list of timesteps)
    e_field_slices: list[FieldSlice] = field(default_factory=list)
    h_field_slices: list[FieldSlice] = field(default_factory=list)

    # Computed quantities
    sensor_results: list[CurrentSensorResult] = field(default_factory=list)
    max_e_field_vm: float = 0.0
    max_h_field_am: float = 0.0
    total_power_w: float = 0.0

    # Geometry info
    mesh_bounds_mm: tuple[float, float, float, float, float, float] = (0, 0, 0, 0, 0, 0)
    mesh_resolution_mm: float = 0.0


# ---------------------------------------------------------------------------
#  Field calculation functions
# ---------------------------------------------------------------------------

def extract_field_slice(
    mesh_x: np.ndarray,
    mesh_y: np.ndarray,
    mesh_z: np.ndarray,
    field_data: np.ndarray,  # shape: (3, nx, ny, nz) for [Ex,Ey,Ez] or [Bx,By,Bz]
    axis: str,
    position_mm: float,
) -> FieldSlice:
    """Extract a 2D slice from 3D field data at a given position."""
    axis = axis.lower()
    ax_idx = {'x': 0, 'y': 1, 'z': 2}[axis]
    coord_arrays = [mesh_x, mesh_y, mesh_z]
    coord = coord_arrays[ax_idx]
    idx = int(np.argmin(np.abs(coord - position_mm)))
    actual_pos = float(coord[idx])

    # np.take removes the axis, so (3, nx, ny, nz) -> (3, ny, nz) for axis=x etc.
    components = np.take(field_data, idx, axis=ax_idx + 1)  # +1 because axis 0 is component

    # Transverse axes
    axes_order = [(1, 2), (0, 2), (0, 1)]  # for x, y, z slice axes
    ta = axes_order[ax_idx]
    x_coords = coord_arrays[ta[0]]
    y_coords = coord_arrays[ta[1]]

    magnitude = np.sqrt(np.sum(components ** 2, axis=0))

    return FieldSlice(
        axis=axis,
        position_mm=actual_pos,
        x_coords=x_coords,
        y_coords=y_coords,
        field_components=components,
        magnitude=magnitude,
    )


def compute_b_field_from_current(
    mesh_x: np.ndarray,
    mesh_y: np.ndarray,
    mesh_z: np.ndarray,
    current_a: float,
    trace_points: list[tuple[float, float]],
    trace_z_mm: float,
    trace_width_mm: float,
    sensor_region: SensorRegion,
) -> CurrentSensorResult:
    """Analytical B-field around a straight trace using Biot-Savart law.

    This is a fast analytical approximation that doesn't require running
    FDTD. Useful for initial sensor placement design.

    Uses the infinite-wire approximation for each trace segment.

    Raises:
        ValueError: if ``trace_points`` has fewer than 2 points (a field
            cannot be computed from an empty or single-point trace).
    """
    if len(trace_points) < 2:
        raise ValueError(
            "compute_b_field_from_current requires at least 2 trace points "
            f"(got {len(trace_points)}); an empty or single-point trace "
            "carries no defined current path."
        )

    cx, cy, cz = sensor_region.center
    mu0 = 4 * np.pi * 1e-7  # H/m

    bx_total, by_total, bz_total = 0.0, 0.0, 0.0
    valid_segments = 0

    for i in range(len(trace_points) - 1):
        x1, y1 = trace_points[i]
        x2, y2 = trace_points[i + 1]
        dx = x2 - x1
        dy = y2 - y1
        seg_len = np.hypot(dx, dy)
        if seg_len < 1e-12:
            continue
        valid_segments += 1

        # Midpoint of segment
        mx = (x1 + x2) / 2
        my = (y1 + y2) / 2
        mz = trace_z_mm

        # Vector from segment midpoint to sensor center (in meters)
        rx = (cx - mx) * 1e-3
        ry = (cy - my) * 1e-3
        rz = (cz - mz) * 1e-3

        # Perpendicular distance from wire to sensor center
        r_perp = np.hypot(rx, ry)
        if r_perp < 1e-6:
            r_perp = 1e-6  # floor at 1 µm to avoid singularity

        # Infinite wire approximation: B = mu0 * I / (2 * pi * r_perp)
        # Direction: tangential around the wire (right-hand rule)
        # For current in +x direction: B circles in y-z plane
        # Bx = 0, By = -B * (rz / r_perp_3d), Bz = B * (ry / r_perp_3d)
        # But for a horizontal wire (in xy plane), B is perpendicular to both
        # the wire direction and the radial vector.
        #
        # Simplified: for a wire along x-axis at y=0, z=0:
        #   B_y = 0
        #   B_z = mu0*I / (2*pi*r)  (for sensor at y=r, z=0)
        # For arbitrary wire direction, use cross product:
        #   B = (mu0*I / 4pi) * (dl × r̂) / r²
        # With infinite wire: B = mu0*I / (2*pi*r_perp)
        # Direction: perpendicular to both wire and radial vector

        b_mag = mu0 * current_a / (2 * np.pi * r_perp)

        # Wire direction unit vector
        seg_ux = dx / seg_len
        seg_uy = dy / seg_len

        # B direction = wire_dir × radial_dir (normalized)
        # For wire in xy-plane: B has z-component from cross product
        # Bx = seg_uy * rz - 0 * ry  (but rz is small for in-plane sensor)
        # By = 0 * rx - seg_ux * rz
        # Bz = seg_ux * ry - seg_uy * rx
        #
        # Simplified 2D case (wire and sensor both in xy plane, rz=0):
        # Bz = seg_ux * ry - seg_uy * rx
        # |Bz| = b_mag (since r_perp = sqrt(rx²+ry²))
        bz_val = seg_ux * ry - seg_uy * rx
        # Normalize to get direction, then scale by b_mag
        bz_dir = bz_val / r_perp if r_perp > 1e-9 else 0.0

        bz_total += b_mag * bz_dir

        # Also compute in-plane B components for 3D accuracy
        # B is perpendicular to both wire and radial
        # For wire along x: Bx=0, By=-B*(rz/r), Bz=B*(ry/r)
        by_total += -b_mag * (rz / np.hypot(r_perp, rz)) if abs(rz) > 1e-9 else 0.0

    if valid_segments == 0:
        logger.warning(
            "compute_b_field_from_current: all %d trace segments are "
            "degenerate (zero length); the resulting B-field is zero.",
            len(trace_points) - 1,
        )

    b_center = np.sqrt(bx_total ** 2 + by_total ** 2 + bz_total ** 2)
    b_center_mt = b_center * 1e3  # T -> mT

    # Flux through sensor region (approximate: B_avg * area)
    area_m2 = ((sensor_region.x_max - sensor_region.x_min) *
               (sensor_region.y_max - sensor_region.y_min)) * 1e-6  # mm² -> m²
    flux = b_center * area_m2
    flux_density_avg_mt = b_center_mt
    flux_density_max_mt = b_center_mt  # analytical: uniform across region

    # Mutual inductance: M = Phi / I
    mutual_h = flux / current_a if abs(current_a) > 1e-12 else 0.0
    mutual_nh = mutual_h * 1e9

    # Skin depth (at DC / low freq, this is infinite — set to a large value)
    # For copper at 1 MHz: ~66 um
    sigma_cu = 5.8e7  # S/m
    freq = 1e6  # assume 1 MHz for reference
    skin_depth = np.sqrt(2 / (2 * np.pi * freq * mu0 * sigma_cu))
    skin_depth_um = skin_depth * 1e6

    return CurrentSensorResult(
        sensor_name=sensor_region.name,
        trace_net_name="unknown",
        trace_current_a=current_a,
        b_center_mt=b_center_mt,
        b_center_vector=(bx_total, by_total, bz_total),
        flux_webers=flux,
        flux_density_avg_mt=flux_density_avg_mt,
        flux_density_max_mt=flux_density_max_mt,
        mutual_inductance_nh=mutual_nh,
        coupling_coefficient=min(abs(mutual_nh) / 1000, 1.0),
        frequency_hz=freq,
        skin_depth_um=skin_depth_um,
    )


def b_field_grid_mt(
    trace_points: list[tuple[float, float]],
    trace_z_mm: float,
    current_a: float,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    z_eval_mm: float,
) -> np.ndarray:
    """B-field magnitude (mT) on an XY evaluation grid — visualization helper.

    Same infinite-wire approximation as :func:`compute_b_field_from_current`
    (single-ended summation, in-plane + out-of-plane components), vectorized
    over the grid.  Returns shape ``(len(y_grid), len(x_grid))``.
    """
    if len(trace_points) < 2:
        return np.zeros((len(y_grid), len(x_grid)))

    mu0 = 4 * np.pi * 1e-7  # H/m
    X, Y = np.meshgrid(x_grid, y_grid)  # (ny, nx), mm

    by = np.zeros_like(X, dtype=float)
    bz = np.zeros_like(X, dtype=float)

    rz = (z_eval_mm - trace_z_mm) * 1e-3  # m
    for i in range(len(trace_points) - 1):
        x1, y1 = trace_points[i]
        x2, y2 = trace_points[i + 1]
        dx = x2 - x1
        dy = y2 - y1
        seg_len = np.hypot(dx, dy)
        if seg_len < 1e-12:
            continue

        mx = (x1 + x2) / 2
        my = (y1 + y2) / 2
        rx = (X - mx) * 1e-3  # m
        ry = (Y - my) * 1e-3
        r_perp = np.maximum(np.hypot(rx, ry), 1e-6)  # floor at 1 um

        b_mag = mu0 * current_a / (2 * np.pi * r_perp)
        ux = dx / seg_len
        uy = dy / seg_len
        # tangential direction (right-hand rule around the wire)
        bz += b_mag * ((ux * ry - uy * rx) / r_perp)
        r3 = np.hypot(r_perp, rz)
        by += np.where(np.abs(rz) > 1e-9, -b_mag * (rz / r3), 0.0)

    return np.sqrt(by ** 2 + bz ** 2) * 1e3  # T -> mT


def compute_b_field_fdtd(
    mesh_x: np.ndarray,
    mesh_y: np.ndarray,
    mesh_z: np.ndarray,
    h_field_data: np.ndarray,  # shape: (3, nx, ny, nz) = [Hx, Hy, Hz]
    current_a: float,
    sensor_region: SensorRegion,
    trace_net_name: str = "unknown",
) -> CurrentSensorResult:
    """Compute B-field and mutual inductance from FDTD H-field data.

    H-field data from openEMS FDTD, in A/m.
    B = mu0 * H (in free space / non-magnetic materials).
    """
    mu0 = 4 * np.pi * 1e-7

    # Convert mesh indices to find sensor region
    ix_min = int(np.argmin(np.abs(mesh_x - sensor_region.x_min)))
    ix_max = int(np.argmin(np.abs(mesh_x - sensor_region.x_max)))
    iy_min = int(np.argmin(np.abs(mesh_y - sensor_region.y_min)))
    iy_max = int(np.argmin(np.abs(mesh_y - sensor_region.y_max)))
    iz_min = int(np.argmin(np.abs(mesh_z - sensor_region.z_min)))
    iz_max = int(np.argmin(np.abs(mesh_z - sensor_region.z_max)))

    # Clamp
    ix_min, ix_max = max(0, ix_min), min(len(mesh_x) - 1, ix_max)
    iy_min, iy_max = max(0, iy_min), min(len(mesh_y) - 1, iy_max)
    iz_min, iz_max = max(0, iz_min), min(len(mesh_z) - 1, iz_max)

    # Extract H-field in sensor region
    hx = h_field_data[0, ix_min:ix_max, iy_min:iy_max, iz_min:iz_max]
    hy = h_field_data[1, ix_min:ix_max, iy_min:iy_max, iz_min:iz_max]
    hz = h_field_data[2, ix_min:ix_max, iy_min:iy_max, iz_min:iz_max]

    # B = mu0 * H
    bx = mu0 * hx
    by = mu0 * hy
    bz = mu0 * hz

    # B magnitude at center
    cx = (ix_min + ix_max) // 2
    cy = (iy_min + iy_max) // 2
    cz = (iz_min + iz_max) // 2
    b_center_vec = (
        float(bx[cx, cy, cz]),
        float(by[cx, cy, cz]),
        float(bz[cx, cy, cz]),
    )
    b_center = np.sqrt(sum(v ** 2 for v in b_center_vec))

    # Volume-averaged B
    b_avg = float(np.mean(np.sqrt(bx ** 2 + by ** 2 + bz ** 2)))
    b_max = float(np.max(np.sqrt(bx ** 2 + by ** 2 + bz ** 2)))

    # Cell volume
    if len(mesh_x) > 1:
        dx = float(np.mean(np.diff(mesh_x))) * 1e-3  # mm -> m
    else:
        dx = 1e-3
    if len(mesh_y) > 1:
        dy = float(np.mean(np.diff(mesh_y))) * 1e-3
    else:
        dy = 1e-3
    if len(mesh_z) > 1:
        dz = float(np.mean(np.diff(mesh_z))) * 1e-3
    else:
        dz = 1e-3
    cell_vol = dx * dy * dz
    n_cells = (ix_max - ix_min) * (iy_max - iy_min) * (iz_max - iz_min)

    # Flux = integral of B_normal over area
    # For a sensor whose normal is along the dominant B direction
    if sensor_region.axis == "z":
        b_normal = bz
    elif sensor_region.axis == "y":
        b_normal = by
    else:
        b_normal = bx

    flux = float(np.mean(np.abs(b_normal))) * cell_vol * n_cells / (cell_vol * n_cells)
    # Actually: flux = B_avg_normal * area
    area = (ix_max - ix_min) * dx * (iy_max - iy_min) * dy
    flux = float(np.mean(np.abs(b_normal))) * area

    mutual_h = flux / current_a if abs(current_a) > 1e-12 else 0.0
    mutual_nh = mutual_h * 1e9

    return CurrentSensorResult(
        sensor_name=sensor_region.name,
        trace_net_name=trace_net_name,
        trace_current_a=current_a,
        b_center_mt=b_center * 1e3,
        b_center_vector=b_center_vec,
        flux_webers=flux,
        flux_density_avg_mt=b_avg * 1e3,
        flux_density_max_mt=b_max * 1e3,
        mutual_inductance_nh=mutual_nh,
        coupling_coefficient=min(abs(mutual_nh) / 1000, 1.0),
    )
