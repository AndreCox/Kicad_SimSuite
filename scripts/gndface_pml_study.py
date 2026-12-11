#!/usr/bin/env python3
"""Ground-face-PML stagnation mechanism study (audit §30).

Isolates the cell-level driver of the demo-line FDTD stagnation mode
(§25 mode 2 / §26 / §27): PML on the ground face (z-lo) stagnates, PEC
on that face converges. §27 hypothesised the PML start COINCIDING with
the PEC ground sheet at z=0 as the mechanism. This script tests that
hypothesis and the remaining candidates on the demo_microstrip_3d
geometry (res 0.2 mm, x/y PML_8, cap 40k, end_criteria 1e-3):

  e1   baseline reproduction — pml_all, ground PEC coincident with the
       domain z-lo face. Expect truncation, energy floor ~ -6 dB.
  e2   3-cell air gap BELOW the ground sheet (domain z-lo pushed to
       z=-0.6 via extra mesh lines; the sheet stays at z=0). Separation
       test: if coincidence is the driver, this converges.
  e3   1-cell air gap (-0.2). Distinguishes "coincidence" from "PML
       within a few cells of a PEC sheet".
  e4   late-time residual localisation — e1 with field dumps; region-
       wise sum(|E|^2) of the last snapshot (feed-plane bin vs ground
       band vs substrate bands).
  e6   e1 geometry WITHOUT the port-edge trace extensions (the bridge
       invention flagged by §28 finding C). Extension test.
  cmp  converged reference — boundary_style='msl' (PEC ground face),
       same bins. The stagnating runs' residual is ~6e5 x larger.

Results so far (wake #9, 2026-12-10): e2/e3/e6 all still stagnate
(separation- and extension-independent) -> the §27 coincidence
sub-hypothesis is refuted; the driver is the PML on the ground face
itself. The residual sits at the source-sheet plane (feed bin
x[1.4,1.8): 75 % of sum|E|^2, upper substrate z[0.4,0.8): 93 %), NOT
at the ground band (~0 %). Cell-level mechanism (why a ground-face PML
pins a SOURCE-localised residual) remains a hypothesis; the PML
interior is not imageable — openEMS clips dump boxes to the interior
grid, so e4 cannot see below z=0.

Usage:
    /usr/bin/python3.14 scripts/gndface_pml_study.py \
        --cases e1 e2 e3 e4 e6 cmp --out /tmp/gndface_pml_results.json
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

# Demo geometry — keep in sync with scripts/demo_microstrip_3d.py
RES_MM = 0.2
CAP = 40_000
END_CRITERIA = 1e-3
BOARD = (0, 0, 6, 4)


def _demo_project(cfg_overrides: dict, gap_cells: int = 0):
    from simsuite.si.openems_bridge import OpenEMSConfig, OpenEMSProject
    from simsuite.si.stackup import DielectricLayer, StackupBuild
    from simsuite.si.trace_extractor import TraceNet, TraceSegment

    cfg = OpenEMSConfig(
        fdtd_resolution=RES_MM, max_freq_ghz=1.0,
        end_criteria=END_CRITERIA, max_timesteps=CAP,
        boundary_pml_cells=8, **cfg_overrides)

    class GapProject(OpenEMSProject):
        """Insert negative-z mesh lines so the domain z-lo face sits
        below the ground PEC sheet (separation test)."""

        def __init__(self, config, gap=0):
            super().__init__(config)
            self._gap = gap

        def generate_script(self, *a, **kw):
            s = super().generate_script(*a, **kw)
            if self._gap <= 0:
                return s
            zs = ', '.join(f'{-RES_MM * i:.3f}'
                           for i in range(self._gap, 0, -1))
            inject = f'for z in ({zs},):\n    mesh.AddLine("z", z)\n'
            out = []
            for line in s.splitlines():
                if line.startswith('for z in np.linspace(0,'):
                    out.append(inject.rstrip('\n'))
                out.append(line)
            return '\n'.join(out)

    project = GapProject(cfg, gap=gap_cells)
    project.set_stackup(
        StackupBuild(layers=[DielectricLayer(thickness_mm=0.8, er=4.3)]))
    project.set_board_bounds(*BOARD)
    project.add_ground_plane(3, {3: 0.0})
    net = TraceNet('MS', [TraceSegment('MS', 3, (1.0, 2.0), (5.0, 2.0),
                                       0.8, 4.0)])
    project.add_microstrip_trace(net, {3: 0.8})
    project.add_trace_ports(net, excite_port_at_start=True)
    return project


def _no_extend_project():
    """e1 geometry with the port-edge trace extensions removed."""
    project = _demo_project({'boundary_style': 'pml_all'})

    orig = project.generate_script

    def gen(*a, **kw):
        s = orig(*a, **kw)
        keep = []
        for line in s.splitlines():
            ls = line.strip()
            if ls.startswith('trace_0.AddBox'):
                m = re.search(r'start=\((-?[\d.]+),.*stop=\((-?[\d.]+),',
                              ls)
                if m and (float(m.group(1)) < 0.9 or float(m.group(2)) > 5.1):
                    continue  # drop the port-edge extensions
            keep.append(line)
        return '\n'.join(keep)

    project.generate_script = gen
    return project


def _run(name: str, project, work: str) -> dict:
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
    # feed-plane window (port-1 region), x and z profiles
    for nm, args in (
            ('x_feed_plane', (1.4, 1.8, -0.1, 1.8)),
            ('x_behind_feed', (0.8, 1.4, -0.1, 1.8)),
            ('z_ground_band', (0.8, 3.2, 0.0, 0.2)),
            ('z_sub_low', (0.8, 3.2, 0.2, 0.4)),
            ('z_sub_mid', (0.8, 3.2, 0.4, 0.6)),
            ('z_sub_top', (0.8, 3.2, 0.6, 0.8)),
            ('z_air', (0.8, 3.2, 0.8, 1.8))):
        b = band(*args)
        if b:
            out[nm] = b
    return out


CASES = {
    'e1': lambda: (_demo_project({'boundary_style': 'pml_all'}), False),
    'e2': lambda: (_demo_project({'boundary_style': 'pml_all'},
                                 gap_cells=3), False),
    'e3': lambda: (_demo_project({'boundary_style': 'pml_all'},
                                 gap_cells=1), False),
    'e4': lambda: (_demo_project({'boundary_style': 'pml_all',
                                  'dump_fields': True,
                                  'dump_over_sampling': 1}), True),
    'e6': lambda: (_no_extend_project(), False),
    'cmp': lambda: (_demo_project({'boundary_style': 'msl',
                                   'dump_fields': True,
                                   'dump_over_sampling': 1}), True),
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--cases', nargs='+', default=list(CASES),
                    choices=list(CASES))
    ap.add_argument('--work-root', default='/tmp/gndface_pml_study')
    ap.add_argument('--out', default='/tmp/gndface_pml_results.json')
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
                  f"{loc['total']:.3e}  feed-bin="
                  f"{loc.get('x_feed_plane', {}).get('pct', '?')}%  "
                  f"ground-band={loc.get('z_ground_band', {}).get('pct', '?')}%",
                  flush=True)

    print('\n=== ground-face-PML study summary (audit §30) ===')
    for r in results:
        if r.get('case') in CASES:
            print(f"{r['case']:>4}: truncated={r.get('truncated')} "
                  f"sum_sq_max={r.get('max_sum_sq', '-')}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
