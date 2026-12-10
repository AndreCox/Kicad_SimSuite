#!/usr/bin/env python3
"""Render analytical EM figures for the coreless current sensor workflow.

These figures are generated entirely from the *shipped* analytical code path
(`simsuite.app.field_calculator.compute_b_field_from_current`, Biot-Savart /
infinite-wire approximation) — no openEMS required. They validate the sensor
design numbers the EM panel reports:

  1. |B| map around a straight power trace + an L-bend trace (field
     concentration at the corner), with the virtual sensor region marked.
  2. B-vs-distance validation against the exact infinite-wire answer
     B = mu0*I / (2*pi*r), plus a sensor-offset sweep showing |B|, flux,
     mutual inductance, skin depth and estimated Hall output voltage.

Run from the repo root:
    .venv/bin/python scripts/render_em_sensor_figures.py [output_dir]

Outputs PNGs (150 dpi) plus a printed numeric validation summary.
"""
import os
import sys

import numpy as np

sys.path.insert(0, '.')

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from simsuite.app.field_calculator import (
    HALL_CARRIER_DENSITY_M3,
    HALL_PLATE_BIAS_A,
    HALL_PLATE_THICKNESS_M,
    SensorRegion,
    compute_b_field_from_current,
    hall_output_v,
)

MU0 = 4 * np.pi * 1e-7          # H/m
SIGMA_CU = 5.8e7                # S/m
F_REF = 1e6                     # Hz, reference frequency for skin depth

# Scenario: 5 A on a power trace, sensor 1 x 1 mm region sweeping 0.1..5 mm
CURRENT_A = 5.0
SENSOR_SIZE_MM = 1.0

# Hall element assumptions — shared with simsuite.app.field_calculator so
# the figures and the EM panel can never drift apart (documented on fig6):
HALL_BIAS_A = HALL_PLATE_BIAS_A
HALL_CARRIER_DENSITY = HALL_CARRIER_DENSITY_M3
HALL_THICKNESS_M = HALL_PLATE_THICKNESS_M

# The analytical path ignores the mesh arrays; pass tiny dummies to satisfy
# the signature without allocating megabytes.
_MESH_UNUSED = np.zeros(1)


def _sensor_at(cx: float, cy: float, cz: float, name: str = "sensor") -> SensorRegion:
    h = SENSOR_SIZE_MM / 2
    return SensorRegion(
        name=name,
        x_min=cx - h, x_max=cx + h,
        y_min=cy - h, y_max=cy + h,
        z_min=cz - h, z_max=cz + h,
    )


def b_at_point(pts, cx: float, cy: float,
               current_a: float = CURRENT_A, trace_z: float = 0.0):
    """Run the shipped calculator for a sensor centered at (cx, cy, trace_z)."""
    return compute_b_field_from_current(
        _MESH_UNUSED, _MESH_UNUSED, _MESH_UNUSED,
        current_a, pts, trace_z, 0.0, _sensor_at(cx, cy, trace_z),
    )


def b_map_on_grid(trace_points, trace_z, current_a, x_range, y_range, n=200):
    """|B| (mT) on a grid in the trace plane, via the shipped calculator."""
    xs = np.linspace(x_range[0], x_range[1], n)
    ys = np.linspace(y_range[0], y_range[1], n)
    bmt = np.zeros((n, n))
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            bmt[i, j] = b_at_point(trace_points, x, y, current_a, trace_z).b_center_mt
    return xs, ys, bmt


def render_bfield_map_figure(out_dir: str) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    scenarios = [
        ("Straight power trace", [(0.0, 5.0), (30.0, 5.0)],
         (-2, 32, 0.0, 10.0), (15.0, 6.5)),
        ("L-bend trace (corner concentration)", [(2.0, 1.0), (2.0, 8.0), (28.0, 8.0)],
         (-2, 32, -2.0, 12.0), (4.0, 6.0)),
    ]

    for ax, (title, pts, (x0, x1, y0, y1), (sx, sy)) in zip(axes, scenarios):
        _, _, bmt = b_map_on_grid(pts, 0.0, CURRENT_A, (x0, x1), (y0, y1))
        # Clip to the 99.5 percentile: |B| diverges at the wire itself
        vmax = float(np.percentile(bmt, 99.5))
        im = ax.imshow(
            bmt, origin='lower',
            extent=(x0, x1, y0, y1), cmap='inferno', vmax=vmax,
            aspect='equal',
        )
        px, py = zip(*pts)
        ax.plot(px, py, color='cyan', lw=3.5, solid_capstyle='round',
                label=f'trace, I = {CURRENT_A:.0f} A')
        # Sensor region marker
        h = SENSOR_SIZE_MM / 2
        ax.add_patch(Rectangle((sx - h, sy - h), SENSOR_SIZE_MM, SENSOR_SIZE_MM,
                               fill=False, edgecolor='lime', ls='--', lw=1.5))
        res = b_at_point(pts, sx, sy)
        ax.plot(sx, sy, '+', color='lime', ms=10, mew=2)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel('x (mm)')
        ax.set_ylabel('y (mm)')
        ax.legend(loc='lower right', fontsize=9)
        ax.text(0.02, 0.97,
                f'|B| at sensor: {res.b_center_mt:.3f} mT\n'
                f'M = {res.mutual_inductance_nh:.3f} nH',
                transform=ax.transAxes, va='top', fontsize=9,
                bbox=dict(boxstyle='round', fc='black', alpha=0.55, ec='none'),
                color='white')
        cb = fig.colorbar(im, ax=ax, label='|B| (mT)')
        cb.ax.set_ylim(0, vmax)

    fig.suptitle('Coreless current sensor — analytical B-field (Biot-Savart, '
                 f'I = {CURRENT_A:.0f} A, 1×1 mm sensor region)', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = os.path.join(out_dir, 'fig5_em_bfield_map.png')
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def render_sensor_sweep_figure(out_dir: str) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    pts = [(0.0, 5.0), (30.0, 5.0)]  # >= 2 points: one trace segment

    # (a) B vs distance: calculator points vs exact infinite-wire answer
    r_mm = np.linspace(0.2, 5.0, 60)
    b_calc = [b_at_point(pts, 15.0, 5.0 + r).b_center_mt for r in r_mm]
    b_exact_mt = MU0 * CURRENT_A / (2 * np.pi * (r_mm * 1e-3)) * 1e3

    ax = axes[0]
    ax.semilogy(r_mm, b_exact_mt, 'b-', lw=2,
                label=r'analytic  $B=\mu_0 I / 2\pi r$')
    ax.semilogy(r_mm, b_calc, 'ro', ms=4, label='shipped calculator')
    ax.set_title('|B| vs sensor offset from trace (I = 5 A)', fontsize=11)
    ax.set_xlabel('distance from trace (mm)')
    ax.set_ylabel('|B| (mT, log)')
    ax.grid(alpha=0.3, which='both')
    ax.legend(fontsize=9)

    # (b) Sensor design sweep: |B|, flux, mutual inductance + Hall voltage
    offsets = np.linspace(0.25, 5.0, 40)
    b_mt, mut_nh, v_hall_uv = [], [], []
    for off in offsets:
        res = b_at_point(pts, 15.0, 5.0 + off)
        b_mt.append(res.b_center_mt)
        mut_nh.append(res.mutual_inductance_nh)
        # In this geometry (sensor in the trace plane, lateral offset) the
        # field of the straight trace is purely out-of-plane, so the z-normal
        # plate sees all of it — |B| and Bz coincide here.
        v_h = hall_output_v(res.b_center_vector, 'z')
        v_hall_uv.append(v_h * 1e6)

    ax = axes[1]
    ax.plot(offsets, b_mt, 'o-', color='tab:orange', label='|B| (mT)')
    ax.plot(offsets, mut_nh, 's-', color='tab:purple', label='mutual M (nH)')
    ax.set_xlabel('sensor offset from trace (mm)')
    ax.set_ylabel('|B| (mT)   /   M (nH)', fontsize=9)
    ax.set_title('Sensor design sweep (1×1 mm region, I = 5 A)', fontsize=11)
    ax.grid(alpha=0.3)
    # Hall output is µV-scale: twin axis so all three curves stay visible
    ax2 = ax.twinx()
    ax2.plot(offsets, v_hall_uv, '^-', color='tab:green', label='Hall Vout (µV)')
    ax2.set_ylabel('Hall Vout (µV)', fontsize=9)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=9, loc='center right')
    skin_um = np.sqrt(1.0 / (np.pi * F_REF * MU0 * SIGMA_CU)) * 1e6
    ax.text(0.98, 0.03,
            f'Cu skin depth @ {F_REF/1e6:.0f} MHz: {skin_um:.0f} µm\n'
            f'Hall: I_bias={HALL_BIAS_A*1e3:.0f} mA, '
            f'n={HALL_CARRIER_DENSITY:.0e} m⁻³, t={HALL_THICKNESS_M*1e6:.0f} µm',
            transform=ax.transAxes, ha='right', va='bottom', fontsize=8,
            bbox=dict(boxstyle='round', fc='white', alpha=0.8))

    fig.suptitle('Analytical coreless-sensor validation — Biot-Savart '
                 '(simsuite/app/field_calculator.py)', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = os.path.join(out_dir, 'fig6_em_sensor_sweep.png')
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main() -> None:
    out_dir = sys.argv[1] if len(sys.argv) > 1 else 'overnight-reports/figs'
    os.makedirs(out_dir, exist_ok=True)

    p1 = render_bfield_map_figure(out_dir)
    p2 = render_sensor_sweep_figure(out_dir)

    # Numeric validation summary
    print('=== EM analytical validation summary ===')
    for r_mm in (0.5, 1.0, 2.0, 5.0):
        res = b_at_point([(0.0, 5.0), (30.0, 5.0)], 15.0, 5.0 + r_mm)
        exact = MU0 * CURRENT_A / (2 * np.pi * r_mm * 1e-3) * 1e3
        print(f'  r={r_mm:4.1f} mm: B_calc={res.b_center_mt:8.4f} mT  '
              f'B_exact={exact:8.4f} mT  M={res.mutual_inductance_nh:.4f} nH')
    res = b_at_point([(0.0, 5.0), (30.0, 5.0)], 15.0, 6.0)
    skin_um = np.sqrt(1.0 / (np.pi * F_REF * MU0 * SIGMA_CU)) * 1e6
    print(f'  skin depth Cu @ 1 MHz: {skin_um:.1f} um')
    print(f'  flux @1mm offset: {res.flux_webers*1e9:.3f} nWb, '
          f'M={res.mutual_inductance_nh:.4f} nH')
    print(f'Wrote: {p1}')
    print(f'Wrote: {p2}')


if __name__ == '__main__':
    main()
