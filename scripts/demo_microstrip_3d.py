#!/usr/bin/env python3
"""Reproducible 3D EM-field + S-parameter demo (README gallery figures).

Runs a coarse microstrip FDTD through the SimSuite openEMS bridge (MSL
transmission-line ports extended into the PML), then renders the gallery
figures into <work-dir>/renders/:

  - fig5_em3d_efield_iso.png   |E| 3D isosurfaces (VTK offscreen)
  - fig6_em3d_hfield_iso.png   |H| 3D isosurfaces
  - fig7_em3d_efield_cut.png   |E| vertical cut through the trace
  - fig8_em3d_hfield_top.png   |H| horizontal cut mid-substrate
  - fig9_microstrip_sparams.png  |S11| / |S21| + phase

Geometry: 4 mm x 0.8 mm microstrip at z=0.8 on 0.8 mm FR4-ish substrate
(er=4.3), ground at z=0, 0.2 mm FDTD cells, 0.5 GHz Gaussian excitation,
'msl' boundary style (x/y PML, PEC ground face, MUR air face — audit
§26), HDF5 field dumps.

Requires the openEMS Python bindings plus h5py/vtk/matplotlib. Skips
cleanly with a message when the bindings are unavailable
(graceful-degradation rule).

Usage:
    python scripts/demo_microstrip_3d.py --work-dir /tmp/em3d-demo
    python scripts/demo_microstrip_3d.py --work-dir /tmp/em3d-demo --skip-render
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description='Reproducible 3D EM-field + S-parameter microstrip demo.')
    ap.add_argument('--work-dir', required=True,
                    help='directory for simulation output + figures')
    ap.add_argument('--skip-render', action='store_true',
                    help='run the FDTD simulation only (no figures)')
    args = ap.parse_args(argv)

    from simsuite.app.config import SimSuiteConfig
    if not SimSuiteConfig().openems_available:
        print('openEMS bindings not available — demo skipped '
              '(build with scripts/build_openems.sh; see README)')
        return 0

    from simsuite.si.openems_bridge import OpenEMSConfig, OpenEMSProject
    from simsuite.si.stackup import DielectricLayer, StackupBuild
    from simsuite.si.trace_extractor import TraceNet, TraceSegment

    work = os.path.abspath(args.work_dir)
    sim_dir = os.path.join(work, 'run_msl')
    fig_dir = os.path.join(work, 'renders')
    os.makedirs(sim_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    cfg = OpenEMSConfig(
        fdtd_resolution=0.2,
        max_freq_ghz=1.0,          # excitation center = 0.5 GHz
        end_criteria=1e-3,
        max_timesteps=40000,  # msl boundary style converges at ~11.7k
                              # steps (§26 wake #18); the all-PML default
                              # STAGNATES on this 1.0 mm air-gap fixture
                              # (−6.16 dB plateau, cap hit). The decay
                              # tail does NOT shrink with finer meshes —
                              # refining below ~0.15 mm needs a larger cap.
        boundary_pml_cells=8,  # x/y PML budget, clamped per direction to
                               # (mesh lines - 3) // 2 (§24).
        boundary_style='msl',  # openEMS tutorial convention: PML on x/y,
                               # PEC on the ground face (z-lo), MUR on the
                               # air face (z-hi). Face-isolation probes
                               # (§26 wake #18): PML on the ground face
                               # stagnates depth-independently (PML_1 and
                               # PML_4 alike); PEC ground face converges
                               # with Z0 within −1 % of closed form, while
                               # a PEC lid over the shallow air gap biases
                               # Z0 by −17 % (§16/§26).
        dump_fields=True,
        dump_file_type='hdf5',
        dump_over_sampling=8,      # 8 snapshots per excitation period
    )
    project = OpenEMSProject(cfg)
    project.set_stackup(
        StackupBuild(layers=[DielectricLayer(thickness_mm=0.8, er=4.3)]))
    project.set_board_bounds(0, 0, 6, 4)
    project.add_ground_plane(3, {3: 0.0})
    net = TraceNet('MS', [TraceSegment('MS', 3, (1.0, 2.0), (5.0, 2.0),
                                       0.8, 4.0)])
    project.add_microstrip_trace(net, {3: 0.8})
    project.add_trace_ports(net, excite_port_at_start=True)

    t0 = time.time()
    result = project.run(sim_path=sim_dir, timeout=900)
    print(f'FDTD: success={result.success}  ({time.time() - t0:.1f}s)')
    for w in result.warnings:
        print('NOTE:', w)
    print(f'touchstone: {result.touchstone_path}')
    if not result.success:
        print('STDERR tail:\n', result.stderr[-3000:])
        return 1
    if args.skip_render:
        return 0

    # --- dump summary ----------------------------------------------------
    import h5py
    import numpy as np
    for name in ('Efield.h5', 'Hfield.h5'):
        p = os.path.join(sim_dir, name)
        if not os.path.isfile(p):
            print(f'{name}: MISSING')
            continue
        with h5py.File(p) as f:
            td = f['FieldData/TD']
            keys = sorted(td.keys(), key=int)
            mesh = f['Mesh']
            sc = float(mesh.attrs.get('mesh_scaling', 1.0))
            xs, ys, zs = (mesh[a][:] / sc for a in 'xyz')
            last = td[keys[-1]][:]
            mag = np.sqrt((last ** 2).sum(axis=0))
            print(f'{name}: {len(keys)} snapshots, grid {last.shape[1:]},'
                  f' x[{xs.min():.2f},{xs.max():.2f}]'
                  f' y[{ys.min():.2f},{ys.max():.2f}]'
                  f' z[{zs.min():.2f},{zs.max():.2f}] mm'
                  f'  max|field|={mag.max():.4e}')

    # --- figures -----------------------------------------------------------
    from pathlib import Path

    from simsuite.em.field_reader import HDF5FieldReader
    from simsuite.em.field_visualizer_3d import (
        ContextBox,
        load_peak_snapshot,
        render_cut_plane,
        render_isosurfaces,
    )

    SIM = Path(sim_dir)
    OUT = Path(fig_dir)

    # Geometry context (matches the generated openEMS script):
    #   substrate (-7,-7,0)->(13,11,0.8), ground (-5,-5,0)->(11,9,0),
    #   DUT trace (1,1.6,0.8)->(5,2.4,0.8) + PML-extended feedlines to the
    #   domain boundary; MSL port 1 edge x=1 (feed 1.4, meas 2.6),
    #   port 2 edge x=5 (feed 4.6, meas 3.4).
    context = [
        ContextBox('substrate', (-7, 13, -7, 11, 0.0, 0.8),
                   color=(0.55, 0.72, 0.92), opacity=0.12, wireframe=False),
        ContextBox('ground', (-5, 11, -5, 9, -0.015, 0.015),
                   color=(0.35, 0.35, 0.40), opacity=1.0, wireframe=False),
        ContextBox('trace_ext_left', (-7, 1, 1.6, 2.4, 0.785, 0.815),
                   color=(0.55, 0.38, 0.14), opacity=1.0, wireframe=False),
        ContextBox('trace', (1, 5, 1.6, 2.4, 0.785, 0.815),
                   color=(0.85, 0.55, 0.20), opacity=1.0, wireframe=False),
        ContextBox('trace_ext_right', (5, 13, 1.6, 2.4, 0.785, 0.815),
                   color=(0.55, 0.38, 0.14), opacity=1.0, wireframe=False),
        ContextBox('port1_meas', (2.585, 2.615, 1.6, 2.4, 0.0, 0.8),
                   color=(0.85, 0.20, 0.20), opacity=0.85, wireframe=False),
        ContextBox('port2_meas', (3.385, 3.415, 1.6, 2.4, 0.0, 0.8),
                   color=(0.85, 0.20, 0.20), opacity=0.85, wireframe=False),
        ContextBox('port1_feed', (1.385, 1.415, 1.6, 2.4, 0.0, 0.8),
                   color=(0.95, 0.65, 0.10), opacity=0.6, wireframe=False),
        ContextBox('port2_feed', (4.585, 4.615, 1.6, 2.4, 0.0, 0.8),
                   color=(0.95, 0.65, 0.10), opacity=0.6, wireframe=False),
    ]

    e_fd, e_peak = load_peak_snapshot(SIM / 'Efield.h5', stride=4)
    print(f'E peak: |E|max={e_peak:.3f} V/m  '
          f't={e_fd.time_s * 1e9:.3f} ns  snapshot={e_fd.timestep}')

    # H snapshot closest in time to the E peak (same instant)
    with h5py.File(SIM / 'Hfield.h5', 'r') as f:
        keys = sorted(f['FieldData/TD'].keys(), key=int)
        times = [float(f['FieldData/TD'][k].attrs['time'][0]) for k in keys]
    h_idx = min(range(len(keys)), key=lambda i: abs(times[i] - e_fd.time_s))
    r = HDF5FieldReader()
    r.open(str(SIM / 'Hfield.h5'))
    try:
        h_fd = r.read_timestep(h_idx)
    finally:
        r.close()
    h_peak = float(h_fd.magnitude.max())
    print(f'H @ E-peak time: |H|max={h_peak:.3e} A/m  '
          f't={h_fd.time_s * 1e9:.3f} ns')

    e_max = float(e_fd.magnitude.max())
    h_max = float(h_fd.magnitude.max())
    # mask the 2 outermost mesh layers (PML residual) so isosurfaces close
    # inside the domain instead of being clipped at the box walls
    # zoom 1.15 (was 1.7): keeps the full substrate + context in frame —
    # 1.7 clipped the model at the canvas edges (README figure review)
    p1 = render_isosurfaces(
        e_fd, OUT / 'fig5_em3d_efield_iso.png', context=context, zoom=1.15,
        boundary_mask_cells=2,
        levels=(0.10 * e_max, 0.28 * e_max),
        title=f'Microstrip  |E| isosurfaces  (t = {e_fd.time_s * 1e9:.2f} ns)',
        unit='V/m',
    )
    p2 = render_isosurfaces(
        h_fd, OUT / 'fig6_em3d_hfield_iso.png', context=context, zoom=1.15,
        boundary_mask_cells=2,
        levels=(0.10 * h_max, 0.28 * h_max),
        camera_azimuth=-40.0, camera_elevation=28.0,
        title=f'Microstrip  |H| isosurfaces  (t = {h_fd.time_s * 1e9:.2f} ns)',
        unit='A/m',
        level_colors=((0.10, 0.55, 0.45), (0.95, 0.65, 0.10)),
    )
    p3 = render_cut_plane(
        e_fd, OUT / 'fig7_em3d_efield_cut.png', axis='y', position=2.0,
        region=(-3.0, 9.0, -0.2, 1.9),
        title='|E| — vertical cut at y = 2.0 mm (through trace)',
        unit='V/m', figsize=(12.0, 4.6),
    )
    p4 = render_cut_plane(
        h_fd, OUT / 'fig8_em3d_hfield_top.png', axis='z', position=0.4,
        region=(-1.0, 7.0, -1.5, 5.5),
        title='|H| — horizontal cut at z = 0.4 mm (mid-substrate)',
        unit='A/m', figsize=(12.0, 8.0),
    )

    # --- S-parameter plot ---------------------------------------------------
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    ts_path = os.path.join(sim_dir, 'port.s2p')
    with open(ts_path) as fh:
        ts = fh.read().splitlines()
    data = [l for l in ts if l and not l.startswith(('!', '#'))]
    rows = np.array([[float(x) for x in l.split()] for l in data])
    freq = rows[:, 0]

    def _s(k, i, j):
        b = 1 + 2 * (j * 2 + i)
        return rows[k, b] * np.exp(1j * np.radians(rows[k, b + 1]))

    s11 = np.array([_s(k, 0, 0) for k in range(len(freq))])
    s21 = np.array([_s(k, 1, 0) for k in range(len(freq))])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2))
    ax1.plot(freq, np.abs(s11), color='#d62728', lw=1.8)
    ax1.set_ylabel('|S11|')
    ax1.set_title('Reflection  (port fringing ≈ −21 dB)')
    ax1.grid(alpha=0.3)
    ax1.set_xlim(0, 1.0)
    ax2.plot(freq, np.abs(s21), color='#1f77b4', lw=1.8, label='|S21| magnitude')
    ax2b = ax2.twinx()
    ax2b.plot(freq, np.unwrap(np.angle(s21)) * 180 / np.pi, color='#7f7f7f',
              lw=1.2, ls='--', label='S21 phase')
    ax2b.set_ylabel('phase [deg]', color='#7f7f7f')
    ax2.set_ylabel('|S21|')
    ax2.set_title('Transmission  (≈ 0 dB through-line)')
    ax2.grid(alpha=0.3)
    ax2.set_xlim(0, 1.0)
    ax2.set_ylim(0.98, 1.005)
    handles = ax2.get_legend_handles_labels() + ax2b.get_legend_handles_labels()
    ax2.legend(handles[0], handles[1], loc='lower right', fontsize=9)
    fig.suptitle('4 mm microstrip through-line, 0.2 mm FDTD, MSL ports '
                 'extended into PML (0.8 mm FR4-ish, εr = 4.3)', fontsize=10)
    fig.tight_layout()
    p5 = OUT / 'fig9_microstrip_sparams.png'
    fig.savefig(p5, dpi=140)
    plt.close(fig)

    for p in (p1, p2, p3, p4, p5):
        print('wrote', p, f'({p.stat().st_size / 1024:.0f} KB)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
