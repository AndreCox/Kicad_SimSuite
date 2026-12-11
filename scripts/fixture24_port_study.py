#!/usr/bin/env python3
"""24 mm fixture family port-geometry study (audit §31).

Tests §28 findings B (feed-shift) and C (port-edge extension) on the
stagnating 24 mm family (§25 mode 1). Also tests the sub-cell trace
hypothesis (widening the trace to cell-aligned widths).

Geometry: 24 mm microstrip (x 1.0 -> 25.0, y=2.0), res 1.0 mm,
cap 10k, end_criteria 1e-3, boundary_pml_cells=8 (z-clamped per §24).
Stackup: 0.8 mm, er 4.3 (same as demo/smatrix). Trace width: 0.3 mm
(§25's "0.3 mm trace at res 1.0 is sub-cell").

Cases:
  f1  baseline pml_all — expect mode-1 truncation (floor ~ -6 dB)
  f2  baseline msl     — expect stagnation persists (§29 scope limit)
  f3  msl − port-edge extension (§28 C)
  f4  msl + feed_shift=4*res (4 mm buffer, no geometry degeneracy)
  f5  msl + cell-aligned trace width 2.0 mm (sub-cell hypothesis)
  f6  msl − extension + feed_shift=4*res (combined tutorial-like)

Each case outputs: truncated?, energy floor (dB), max Σ|S|², |S11|/|S21| mean.
f1/f2 include field dumps for residual localisation (compare to §25).

Usage:
    /usr/bin/python3.14 scripts/fixture24_port_study.py \
        --cases f1 f2 f3 f4 f5 f6 --out /tmp/fixture24_results.json
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

# Fixture geometry
RES_MM = 1.0
CAP = 10_000
END_CRITERIA = 1e-3
BOARD = (0, 0, 26, 4)      # x0..x26, y0..y4
LINE_START = (1.0, 2.0)
LINE_STOP = (25.0, 2.0)
WIDTH_SUB = 0.3            # §25 sub-cell trace
WIDTH_CELL = 2.0           # cell-aligned (spans y 1..3 on integer mesh)


def _base_project(cfg_overrides: dict, width_mm: float = WIDTH_SUB):
    from simsuite.si.openems_bridge import OpenEMSConfig, OpenEMSProject
    from simsuite.si.stackup import DielectricLayer, StackupBuild
    from simsuite.si.trace_extractor import TraceNet, TraceSegment

    cfg = OpenEMSConfig(
        fdtd_resolution=RES_MM, max_freq_ghz=1.0,
        end_criteria=END_CRITERIA, max_timesteps=CAP,
        boundary_pml_cells=8, **cfg_overrides)

    project = OpenEMSProject(cfg)
    project.set_stackup(
        StackupBuild(layers=[DielectricLayer(thickness_mm=0.8, er=4.3)]))
    project.set_board_bounds(*BOARD)
    project.add_ground_plane(3, {3: 0.0})
    net = TraceNet('MS', [TraceSegment('MS', 3, LINE_START, LINE_STOP,
                                       width_mm, 4.0)])
    project.add_microstrip_trace(net, {3: 0.8})
    project.add_trace_ports(net, excite_port_at_start=True)
    return project


def _no_extend_project():
    """f1 geometry with port-edge trace extensions removed."""
    project = _base_project({'boundary_style': 'pml_all'})

    orig = project.generate_script

    def gen(*a, **kw):
        s = orig(*a, **kw)
        keep = []
        for line in s.splitlines():
            ls = line.strip()
            if ls.startswith('trace_0.AddBox'):
                m = re.search(r'start=\((-?[\d.]+),.*stop=\((-?[\d.]+),', ls)
                if m and (float(m.group(1)) < 0.9 or float(m.group(2)) > 25.1):
                    continue  # drop the port-edge extensions
            keep.append(line)
        return '\n'.join(keep)

    project.generate_script = gen
    return project


def _feed_shift_project(feed_shift: float):
    """Override FeedShift in generated script (bridge computes meas_shift from it)."""
    project = _base_project({'boundary_style': 'msl'})

    orig = project.generate_script

    def gen(*a, **kw):
        s = orig(*a, **kw)
        out = []
        for line in s.splitlines():
            if 'FeedShift=' in line and 'MSLPort' in line:
                # Replace FeedShift value; keep MeasPlaneShift (bridge-computed)
                line = re.sub(r'FeedShift=[\d.]+', f'FeedShift={feed_shift:.4f}', line)
            out.append(line)
        return '\n'.join(out)

    project.generate_script = gen
    return project


def _run(name: str, project, work: str, dump: bool = False) -> dict:
    t0 = time.time()
    r = project.run(sim_path=work, timeout=600)
    out = {'case': name, 'success': bool(r.success),
           'truncated': bool(r.truncation_warning),
           'elapsed_s': round(time.time() - t0, 1)}
    log = (r.stdout or '') + (r.stderr or '')
    energy = [l.split('Energy:')[1].strip()[:40]
              for l in log.splitlines() if 'Energy:' in l]
    out['energy_tail'] = energy[-4:]
    if r.success and r.touchstone_path and os.path.isfile(r.touchstone_path):
        import numpy as np
        with open(r.touchstone_path) as fh:
            rows = [[float(t.split()[1 + 2 * i]) for i in range(4)]
                    for t in fh
                    if t.strip() and not t.startswith(('#', '!'))
                    and len(t.split()) >= 9]
        if rows:
            m = np.array(rows)
            out.update(s11_mean=round(float(m[:, 0].mean()), 3),
                       s21_mean=round(float(m[:, 1].mean()), 3),
                       max_sum_sq=round(float((m[:, 0] ** 2
                                               + m[:, 1] ** 2).max()), 3))
    if not r.success:
        out['error'] = (r.stderr or '')[-800:]
    return out


def _localise(sim_dir: str) -> dict:
    """Region-wise sum(|E|^2) of the LAST E-field snapshot."""
    import h5py
    import numpy as np
    p = os.path.join(sim_dir, 'Efield.h5')
    if not os.path.isfile(p):
        return {'error': 'no Efield.h5'}
    with h5py.File(p) as f:
        td = f['FieldData/TD']
        keys = sorted(td.keys(), key=int)
        last = td[keys[-1]][:]
        sc = float(f['Mesh'].attrs.get('mesh_scaling', 1.0))
        xs = f['Mesh']['x'][:] / sc
        zs = f['Mesh']['z'][:] / sc
        t_last = float(td[keys[-1]].attrs['time'][0])
    e2 = (last ** 2).sum(axis=0)
    total = float(e2.sum())
    iy = np.arange(e2.shape[1])

    def band(x0, x1, z0, z1):
        ix = np.flatnonzero((xs >= x0) & (xs <= x1))
        iz = np.flatnonzero((zs >= z0) & (zs < z1))
        if ix.size == 0 or iz.size == 0:
            return None
        sub = e2[np.ix_(ix, iy, iz)]
        return {'sum': float(sub.sum()),
                'pct': round(100 * float(sub.sum()) / total, 1),
                'max': float(sub.max())}

    out = {'t_last_ns': round(t_last * 1e9, 1), 'total': total,
           'max_e2': float(e2.max())}
    # Feed-plane bin: source sheet at x=3 (port 1 edge x=1 + feed_shift 2*res=2)
    # For f4/f6 with feed_shift=4: sheet at x=5
    for nm, args in (
            ('x_feed_2mm', (2.0, 4.0, -0.1, 2.0)),   # f1/f2/f3/f5: feed plane
            ('x_feed_4mm', (4.0, 6.0, -0.1, 2.0)),   # f4/f6: feed plane
            ('x_behind_feed', (0.0, 2.0, -0.1, 2.0)),
            ('z_sub_low', (1.0, 25.0, 0.0, 0.4)),
            ('z_sub_mid', (1.0, 25.0, 0.4, 0.6)),
            ('z_sub_top', (1.0, 25.0, 0.6, 0.8)),
            ('z_air', (1.0, 25.0, 0.8, 2.0))):
        b = band(*args)
        if b:
            out[nm] = b
    return out


CASES = {
    'f1': lambda: (_base_project({'boundary_style': 'pml_all'}), True),
    'f2': lambda: (_base_project({'boundary_style': 'msl'}), True),
    'f3': lambda: (_no_extend_project(), False),
    'f4': lambda: (_feed_shift_project(4.0 * RES_MM), False),
    'f5': lambda: (_base_project({'boundary_style': 'msl'}, width_mm=WIDTH_CELL), False),
    'f6': lambda: (_feed_shift_project(4.0 * RES_MM), False),  # f6 needs no_extend too
}


def _combine_no_extend_feed_shift():
    """f6: msl, no extension, feed_shift=4*res."""
    project = _base_project({'boundary_style': 'msl'})

    orig = project.generate_script

    def gen(*a, **kw):
        s = orig(*a, **kw)
        out = []
        for line in s.splitlines():
            ls = line.strip()
            # Remove port-edge extensions
            if ls.startswith('trace_0.AddBox'):
                m = re.search(r'start=\((-?[\d.]+),.*stop=\((-?[\d.]+),', ls)
                if m and (float(m.group(1)) < 0.9 or float(m.group(2)) > 25.1):
                    continue
            # Override FeedShift
            if 'FeedShift=' in line and 'MSLPort' in line:
                line = re.sub(r'FeedShift=[\d.]+', f'FeedShift={4.0 * RES_MM:.4f}', line)
            out.append(line)
        return '\n'.join(out)

    project.generate_script = gen
    return project


CASES['f6'] = lambda: (_combine_no_extend_feed_shift(), False)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--cases', nargs='+', default=list(CASES),
                    choices=list(CASES))
    ap.add_argument('--work-root', default='/tmp/fixture24_port_study')
    ap.add_argument('--out', default='/tmp/fixture24_results.json')
    args = ap.parse_args(argv)

    os.makedirs(args.work_root, exist_ok=True)
    results = []
    if os.path.isfile(args.out):
        try:
            results = json.loads(Path(args.out).read_text())
        except (OSError, ValueError):
            results = []

    for case in args.cases:
        make, wants_dump = CASES[case]()
        sim_dir = os.path.join(args.work_root, f'run_{case}')
        os.makedirs(sim_dir, exist_ok=True)
        print(f'{case}: running ...', flush=True)
        r = _run(case, make, sim_dir)
        if wants_dump:
            r['localisation'] = _localise(sim_dir)
        results = [x for x in results if x.get('case') != case]
        results.append(r)
        Path(args.out).write_text(json.dumps(results, indent=2))
        print(f"  -> success={r['success']} truncated={r['truncated']} "
              f"({r['elapsed_s']} s)", flush=True)
        for e in r.get('energy_tail', []):
            print('     energy', e, flush=True)
        loc = r.get('localisation')
        if loc and 'total' in loc:
            print(f"     residual t={loc['t_last_ns']} ns total="
                  f"{loc['total']:.3e}  feed_2mm={loc.get('x_feed_2mm', {}).get('pct', '?')}%"
                  f"  z_sub_mid={loc.get('z_sub_mid', {}).get('pct', '?')}%",
                  flush=True)

    print('\n=== 24 mm fixture port-geometry study summary (audit §31) ===')
    for r in results:
        if r.get('case') in CASES:
            print(f"{r['case']:>4}: truncated={r.get('truncated')} "
                  f"sum_sq_max={r.get('max_sum_sq', '-')} "
                  f"s11={r.get('s11_mean', '-')} s21={r.get('s21_mean', '-')}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
