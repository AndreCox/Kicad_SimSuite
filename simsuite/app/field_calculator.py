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


def _coerce_segments(trace_points: list) -> list:
    """Normalise trace geometry to a list of ``((x1,y1),(x2,y2))`` segments.

    Accepts two input forms:

    * **list of segments** ``[((x1,y1),(x2,y2)), ...]`` — the exact copper
      geometry of a net.  This is the physically correct input: a PCB net is
      a *graph* of copper segments (branches, vias, multiple layers), not
      necessarily a single path, and each segment carries the trace current
      with the fields superposing (Biot-Savart).
    * **flat polyline** ``[(x1,y1),(x2,y2), ...]`` — consecutive pairs are
      treated as segments (legacy form; exact only for one ordered path).

    The form is detected from the first element: a segment's first element is
    itself a point tuple, whereas a flat polyline's is a scalar coordinate.
    """
    if not trace_points:
        return []
    first = trace_points[0]
    if (isinstance(first, (tuple, list)) and len(first) == 2
            and isinstance(first[0], (tuple, list))):
        return [(tuple(a), tuple(b)) for a, b in trace_points]
    return [(tuple(trace_points[i]), tuple(trace_points[i + 1]))
            for i in range(len(trace_points) - 1)]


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
    """Analytical B-field around a PCB trace using Biot-Savart.

    Fast analytical approximation that doesn't require running FDTD;
    useful for initial sensor placement design.

    Each trace segment contributes the closed-form finite-straight-wire
    field  B = (mu0 I / 4 pi d) (cos a1 - cos a2)  — exact for straight
    segments and exactly additive along a collinear polyline, so the
    result does not depend on how densely the trace is sampled.  Valid
    for DC/low frequency (uniform current distribution; no skin or
    proximity-effect correction — see docs/accuracy-audit.md §6).

    Raises:
        ValueError: if ``trace_points`` describes no segment (an empty or
            single-point trace carries no defined current path).
    """
    segments = _coerce_segments(trace_points)
    if not segments:
        raise ValueError(
            "compute_b_field_from_current requires at least one trace segment "
            f"(got {len(trace_points)} points); an empty or single-point trace "
            "carries no defined current path."
        )

    cx, cy, cz = sensor_region.center
    mu0 = 4 * np.pi * 1e-7  # H/m

    bx_total, by_total, bz_total = 0.0, 0.0, 0.0
    valid_segments = 0

    for (x1, y1), (x2, y2) in segments:
        dx = x2 - x1
        dy = y2 - y1
        seg_len = np.hypot(dx, dy)
        if seg_len < 1e-12:
            continue
        valid_segments += 1

        # Endpoints and sensor position, in meters (trace at z = trace_z_mm).
        ax, ay, az = x1 * 1e-3, y1 * 1e-3, trace_z_mm * 1e-3
        bx2, by2, bz2 = x2 * 1e-3, y2 * 1e-3, az
        px, py, pz = cx * 1e-3, cy * 1e-3, cz * 1e-3

        # Unit vector along the current direction.
        Lx, Ly, Lz = bx2 - ax, by2 - ay, bz2 - az
        L = np.sqrt(Lx * Lx + Ly * Ly + Lz * Lz)
        ux, uy, uz = Lx / L, Ly / L, Lz / L

        # Endpoint-to-sensor vectors and their lengths.
        r1x, r1y, r1z = px - ax, py - ay, pz - az
        r2x, r2y, r2z = px - bx2, py - by2, pz - bz2
        n1 = np.sqrt(r1x * r1x + r1y * r1y + r1z * r1z)
        n2 = np.sqrt(r2x * r2x + r2y * r2y + r2z * r2z)
        if n1 < 1e-12 or n2 < 1e-12:
            continue  # sensor coincides with an endpoint

        # Cosines of the angles between the wire direction and the
        # endpoint-to-sensor vectors.
        cos_a1 = (ux * r1x + uy * r1y + uz * r1z) / n1
        cos_a2 = (ux * r2x + uy * r2y + uz * r2z) / n2

        # Perpendicular vector from the wire axis to the sensor
        # (foot-of-perpendicular construction).
        proj = ux * r1x + uy * r1y + uz * r1z
        dpx, dpy, dpz = r1x - proj * ux, r1y - proj * uy, r1z - proj * uz
        d = np.sqrt(dpx * dpx + dpy * dpy + dpz * dpz)
        if d < 1e-9:
            # Sensor sits on the wire axis: the true field vanishes outside
            # the segment span and is singular inside the copper; contribute
            # nothing rather than a fabricated value.
            continue

        # Closed-form field of a finite straight segment (Biot-Savart):
        #   B = (mu0 I / 4 pi) (cos a1 - cos a2) (u x d_perp) / d^2
        # Reduces to mu0 I / (2 pi d) for an infinite wire and is exactly
        # additive along a collinear polyline — the result does not depend
        # on how densely the trace centreline is sampled.
        cross_x = uy * dpz - uz * dpy
        cross_y = uz * dpx - ux * dpz
        cross_z = ux * dpy - uy * dpx
        factor = mu0 * current_a * (cos_a1 - cos_a2) / (4 * np.pi * d * d)
        bx_total += factor * cross_x
        by_total += factor * cross_y
        bz_total += factor * cross_z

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

    Closed-form finite-segment Biot-Savart (same physics as
    :func:`compute_b_field_from_current`), vectorized over the grid.
    Returns shape ``(len(y_grid), len(x_grid))``.  ``trace_points`` accepts
    the same two forms as :func:`compute_b_field_from_current` (segment list
    or flat polyline — see :func:`_coerce_segments`).
    """
    segments = _coerce_segments(trace_points)
    if not segments:
        return np.zeros((len(y_grid), len(x_grid)))

    mu0 = 4 * np.pi * 1e-7  # H/m
    X, Y = np.meshgrid(x_grid, y_grid)  # (ny, nx), mm

    # Sensor position relative to the trace plane, in meters.
    px = X * 1e-3
    py = Y * 1e-3
    pz = np.full_like(px, (z_eval_mm - trace_z_mm) * 1e-3)

    Bx = np.zeros_like(px)
    By = np.zeros_like(px)
    Bz = np.zeros_like(px)

    for (x1, y1), (x2, y2) in segments:
        dx = x2 - x1
        dy = y2 - y1
        seg_len = np.hypot(dx, dy)
        if seg_len < 1e-12:
            continue
        ux, uy = dx / seg_len, dy / seg_len  # wire direction (uz = 0)

        # Endpoint-to-sensor vectors (trace plane at z = 0 reference).
        r1x, r1y, r1z = px - x1 * 1e-3, py - y1 * 1e-3, pz
        r2x, r2y, r2z = px - x2 * 1e-3, py - y2 * 1e-3, pz
        n1 = np.sqrt(r1x**2 + r1y**2 + r1z**2)
        n2 = np.sqrt(r2x**2 + r2y**2 + r2z**2)

        cos_a1 = np.divide(ux * r1x + uy * r1y, n1,
                           out=np.zeros_like(n1), where=n1 > 1e-12)
        cos_a2 = np.divide(ux * r2x + uy * r2y, n2,
                           out=np.zeros_like(n2), where=n2 > 1e-12)

        # Perpendicular vector from the wire axis to each grid point.
        proj = ux * r1x + uy * r1y
        dpx, dpy, dpz = r1x - proj * ux, r1y - proj * uy, r1z
        d = np.sqrt(dpx**2 + dpy**2 + dpz**2)

        # u x d_perp with uz = 0:  (uy*dpz, -ux*dpz, ux*dpy - uy*dpx)
        cross_x = uy * dpz
        cross_y = -ux * dpz
        cross_z = ux * dpy - uy * dpx

        factor = np.divide(
            mu0 * current_a * (cos_a1 - cos_a2),
            4 * np.pi * np.maximum(d, 1e-9) ** 2,
            out=np.zeros_like(d),
            where=d > 1e-9,
        )
        Bx += factor * cross_x
        By += factor * cross_y
        Bz += factor * cross_z

    return np.sqrt(Bx**2 + By**2 + Bz**2) * 1e3  # T -> mT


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

    # Cell sizes (mm -> m) for the sensor-region area.
    if len(mesh_x) > 1:
        dx = float(np.mean(np.diff(mesh_x))) * 1e-3
    else:
        dx = 1e-3
    if len(mesh_y) > 1:
        dy = float(np.mean(np.diff(mesh_y))) * 1e-3
    else:
        dy = 1e-3

    # Flux = mean |B_normal| over the sensor region × its area.
    # For a sensor whose normal is along the dominant B direction
    if sensor_region.axis == "z":
        b_normal = bz
    elif sensor_region.axis == "y":
        b_normal = by
    else:
        b_normal = bx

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
    )


# ---------------------------------------------------------------------------
#  Hall-effect output estimate
# ---------------------------------------------------------------------------

# Representative silicon Hall-plate parameters — TYPICAL, not
# device-specific (the same values scripts/render_em_sensor_figures.py
# cites on its figures).  Replace with the chosen sensor's datasheet
# values for a real design.  Grounding: I_bias = 5 mA is a nominal
# control current for discrete Hall elements (FW Bell Hall catalog
# lists "Nominal control current, Icn = 5 mA" for several models);
# n = 1e21 m^-3 (1e15 cm^-3) is lightly doped Si — R_H = 1/(n·e) ≈
# 6.2e-3 m^3/C, a high-sensitivity regime; t = 50 µm is an
# element-scale active thickness.  The resulting default sensitivity
# 0.624 V/T (≈ 62 µV/G; 12.5 mV/kG at 5 mA) sits at the high end of
# bare-element catalog scales (FW Bell: BH-702 ≈ 0.15 V/(A·kG),
# FH-301 8 mV/kG at 10 mA) — same order of magnitude, so treat the
# µV number as an order-of-magnitude design estimate.
HALL_PLATE_BIAS_A = 5e-3            # bias current through the plate [A]
HALL_CARRIER_DENSITY_M3 = 1e21      # carrier density n [1/m^3], Si-ish
HALL_PLATE_THICKNESS_M = 50e-6      # active-layer thickness [m]
ELECTRON_CHARGE_C = 1.602176634e-19  # elementary charge [C] — SI 2019 exact


def hall_output_v(b_vector_t, axis: str = "z",
                  bias_a: float = HALL_PLATE_BIAS_A,
                  carrier_density_m3: float = HALL_CARRIER_DENSITY_M3,
                  thickness_m: float = HALL_PLATE_THICKNESS_M) -> float:
    """Hall-plate output voltage from a B-field vector — Tesla → volts.

    ``V_H = I_bias · B_axis / (n · e · t)`` — the standard thin-plate
    Hall-effect relation (Hall, *Semiconductors*; Baltes & Kraus,
    *Hall Devices*): the plate is biased with current ``I_bias``; the
    Lorentz force stacks charge across it until the transverse field
    balances.  The sensitivity ``1/(n·e·t)`` is a PLATE property — the
    measured (primary) current never enters the formula; it only sets
    B through the field calculation.

    ``b_vector_t`` is ``(Bx, By, Bz)`` in Tesla; ``axis`` selects the
    plate's sensitive (normal) direction, so orientation is honoured:
    a straight trace directly below a z-normal plate produces an
    in-plane field and reads ~0 here (audit §7).

    Validity: DC/low frequency — no skin/proximity correction in the
    source conductor, and plate-level offset/spin-voltage effects are
    not modelled.  Order-of-magnitude design estimate, not a device
    simulation.
    """
    idx = {'x': 0, 'y': 1, 'z': 2}[axis.lower()]
    b_axis = float(np.asarray(b_vector_t, dtype=float)[idx])
    return bias_a * b_axis / (carrier_density_m3
                              * ELECTRON_CHARGE_C * thickness_m)
