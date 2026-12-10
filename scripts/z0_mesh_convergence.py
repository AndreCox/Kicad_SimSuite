#!/usr/bin/env python3
"""Z0 mesh-convergence study for the README demo microstrip (audit 1(d)).

Re-runs the demo_microstrip_3d.py geometry (w=0.8 mm, h=0.8 mm, er=4.3,
4 mm line on a 6x4 mm board) at several FDTD resolutions WITHOUT field
dumps (S-parameters only) and extracts the quasi-DC line impedance from
the reflection coefficient:

    Z_dc = Z_ref * (1 + |S11(f_min)|) / (1 - |S11(f_min)|)

Why not a TDR plateau: the 4 mm line delay (~24 ps) is far below the
TDR sample spacing of a 1 MHz-1 GHz sweep (~1 ns), so the plateau is
NOT resolvable from this sweep — the quasi-DC reflection (the line
looks lumped) is the honest mesh-sensitivity proxy, and it is what the
audit's "~61 ohm plateau" figure effectively measured.

Closed-form references for u = w/h = 1, er = 4.3:
    Hammerstad-Jensen  71.75 ohm  (validated simsuite.si.crosstalk)
    IPC-2141A          71.30 ohm  (t = 35 um copper)

max_timesteps scales as 1/resolution (CFL: dt ~ cell size), so finer
runs are not truncated in physical time.  Results are appended to the
--out JSON after every resolution, so a long sweep can be inspected
while still running.

Usage:
    /usr/bin/python3.14 scripts/z0_mesh_convergence.py \
        --resolutions 0.2 0.15 0.1 --out /tmp/z0_mesh_results.json
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

# Demo geometry — keep in sync with scripts/demo_microstrip_3d.py
STACKUP_ER = 4.3
STACKUP_H_MM = 0.8
TRACE_W_MM = 0.8
BOARD = (0, 0, 6, 4)
BASE_RESOLUTION_MM = 0.2
Z_REF_OHM = 50.0


def _z_dc_from_touchstone(path: str) -> dict:
    """Quasi-DC impedance from the first (lowest) frequency row."""
    import numpy as np
    data = np.loadtxt(path, comments=('!', '#'))
    f_ghz = data[:, 0]
    s11_mag = data[:, 1]
    gam = float(s11_mag[0])
    z_dc = Z_REF_OHM * (1 + gam) / (1 - gam)
    return {
        'f_min_ghz': float(f_ghz[0]),
        'f_max_ghz': float(f_ghz[-1]),
        'n_pts': len(f_ghz),
        's11_mag_at_fmin': gam,
        'z_dc_ohm': z_dc,
        'z_dc_dev_pct': 100.0 * (z_dc / 71.5 - 1.0),  # vs ~mid of 71.3/71.8
    }


def _probe_window_s(sim_dir: str) -> float | None:
    """Last timestamp of the port voltage probe file (seconds), if present.

    Truncation sanity check: openEMS records the excitation ('et') only
    while the source is active (~5.7 ns for the demo line at any
    resolution), but probes keep sampling until the solver stops.  A run
    that hits its max-timesteps cap keeps a probe window far beyond the
    excitation window with an undecayed residual field — the DFT of that
    window is garbage (observed: |S21| > 1 at 0.1 mm with an 81k cap).
    """
    p = os.path.join(sim_dir, 'port_ut_1B')
    if not os.path.isfile(p):
        return None
    import numpy as np
    try:
        t = np.loadtxt(p, comments='%')
        return float(t[-1, 0])
    except (OSError, ValueError, IndexError):
        return None


def run_one(resolution_mm: float, work_root: str) -> dict:
    from simsuite.app.config import SimSuiteConfig
    if not SimSuiteConfig().openems_available:
        raise RuntimeError('openEMS bindings unavailable')

    from simsuite.si.openems_bridge import OpenEMSConfig, OpenEMSProject
    from simsuite.si.stackup import DielectricLayer, StackupBuild
    from simsuite.si.trace_extractor import TraceNet, TraceSegment

    sim_dir = os.path.join(work_root, f'run_r{resolution_mm:g}')
    os.makedirs(sim_dir, exist_ok=True)

    cfg = OpenEMSConfig(
        fdtd_resolution=resolution_mm,
        max_freq_ghz=1.0,
        end_criteria=1e-3,
        # Generous cap: the decay tail does NOT scale as 1/resolution —
        # a fine-mesh run can ring long after the excitation window
        # (0.1 mm needed >81k steps vs 14.9k at 0.2 mm) and truncation
        # silently corrupts the S-parameters.  400k*(0.2/res) covers the
        # observed tail with margin; the probe-window check below flags
        # any run that still hits its cap.
        max_timesteps=int(400_000 * BASE_RESOLUTION_MM / resolution_mm),
        boundary_pml_cells=8,
        dump_fields=False,   # S-parameters only — no 100 MB h5 dumps
    )
    project = OpenEMSProject(cfg)
    project.set_stackup(
        StackupBuild(layers=[DielectricLayer(
            thickness_mm=STACKUP_H_MM, er=STACKUP_ER)]))
    project.set_board_bounds(*BOARD)
    project.add_ground_plane(3, {3: 0.0})
    net = TraceNet('MS', [TraceSegment('MS', 3, (1.0, 2.0), (5.0, 2.0),
                                       TRACE_W_MM, 4.0)])
    project.add_microstrip_trace(net, {3: STACKUP_H_MM})
    project.add_trace_ports(net, excite_port_at_start=True)

    t0 = time.time()
    result = project.run(sim_path=sim_dir, timeout=7200)
    elapsed = time.time() - t0
    out = {'resolution_mm': resolution_mm, 'success': bool(result.success),
           'elapsed_s': round(elapsed, 1),
           'touchstone': result.touchstone_path,
           'stdout_tail': (result.stdout or '')[-1500:],
           'probe_window_s': _probe_window_s(sim_dir)}
    if not result.success or not result.touchstone_path:
        out['error'] = (result.stderr or '')[-800:]
        return out
    out.update(_z_dc_from_touchstone(result.touchstone_path))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--resolutions', type=float, nargs='+',
                    default=[0.2, 0.15, 0.1])
    ap.add_argument('--work-root', default='/tmp/z0_mesh_study')
    ap.add_argument('--out', default='/tmp/z0_mesh_results.json')
    args = ap.parse_args(argv)

    os.makedirs(args.work_root, exist_ok=True)
    results = []
    if os.path.isfile(args.out):
        try:
            results = json.loads(Path(args.out).read_text())
        except (OSError, ValueError):
            results = []

    for res in args.resolutions:
        if any(r.get('resolution_mm') == res and r.get('success')
               for r in results):
            print(f'r={res:g} mm: already done — skipping', flush=True)
            continue
        print(f'r={res:g} mm: running FDTD ...', flush=True)
        try:
            r = run_one(res, args.work_root)
        except Exception as e:  # keep the sweep alive on one bad resolution
            r = {'resolution_mm': res, 'success': False, 'error': str(e)}
        results = [x for x in results if x.get('resolution_mm') != res]
        results.append(r)
        results.sort(key=lambda x: -x.get('resolution_mm', 0))
        Path(args.out).write_text(json.dumps(results, indent=2))
        print(f"  -> success={r.get('success')} "
              f"Z_dc={r.get('z_dc_ohm', float('nan')):.2f} ohm "
              f"({r.get('elapsed_s', 0)} s)", flush=True)

    print('\n=== Z0 mesh-convergence summary ===')
    print(f"{'res(mm)':>8} {'Z_dc(ohm)':>10} {'dev%':>7} {'|S11|min':>9} "
          f"{'probe_t(ns)':>12} {'time(s)':>8}")
    for r in sorted(results, key=lambda x: -x.get('resolution_mm', 0)):
        if r.get('success'):
            pt = r.get('probe_window_s')
            pt_s = f"{pt*1e9:12.2f}" if pt else f"{'-':>12}"
            # truncation flag: probe window far beyond the ~5.7 ns
            # excitation window means the run hit its timestep cap
            flag = '  <-- TRUNCATED?' if pt and pt > 1.5 * 5.73e-9 else ''
            print(f"{r['resolution_mm']:>8g} {r['z_dc_ohm']:>10.2f} "
                  f"{r['z_dc_dev_pct']:>7.1f} {r['s11_mag_at_fmin']:>9.4f} "
                  f"{pt_s} {r['elapsed_s']:>8.1f}{flag}")
        else:
            print(f"{r['resolution_mm']:>8g}  FAILED: {r.get('error', '')[:80]}")
    print('references: H-J 71.75 ohm / IPC-2141 71.30 ohm (u=1, er=4.3)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
