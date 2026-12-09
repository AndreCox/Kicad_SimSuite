#!/usr/bin/env python3
"""Render 3D EM-field diagrams from an openEMS simulation directory.

Reads ``Efield.h5`` / ``Hfield.h5`` written by the SimSuite openEMS bridge
(``dump_fields=True``), picks the strongest time snapshot of each and
renders four PNGs into ``--out-dir``:

* ``em3d_efield_iso.png`` / ``em3d_hfield_iso.png`` — 3D isosurface shells
  of |E| / |H| (VTK offscreen).
* ``em3d_efield_cut_y.png`` — vertical cut through the domain centre along
  x-z with field vectors (classic transmission-line cross-section).
* ``em3d_hfield_top.png`` — horizontal cut above mid-height with in-plane
  vectors.

Optional ``--context-json`` draws PCB geometry boxes (substrate / ground /
traces) into the 3D views.  Format: list of
``{"label": str, "bounds": [x0,x1,y0,y1,z0,z1], "color": [r,g,b],
"opacity": float, "wireframe": bool}`` (mm, 0..1 colors).

Usage:
    python scripts/render_em_fields_3d.py --sim-dir path/to/sim [--out-dir renders]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# allow running from a source checkout without installation
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simsuite.em.field_reader import HDF5FieldReader  # noqa: E402
from simsuite.em.field_visualizer_3d import (  # noqa: E402
    ContextBox,
    load_peak_snapshot,
    render_cut_plane,
    render_isosurfaces,
)


def _load_context(path: str | None) -> list[ContextBox]:
    if not path:
        return []
    data = json.loads(Path(path).read_text())
    return [
        ContextBox(
            label=item.get('label', ''),
            bounds=tuple(item['bounds']),
            color=tuple(item.get('color', (0.4, 0.4, 0.45))),
            opacity=float(item.get('opacity', 0.0)),
            wireframe=bool(item.get('wireframe', True)),
        )
        for item in data
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Render 3D EM-field diagrams from an openEMS simulation directory.')
    parser.add_argument('--sim-dir', required=True, help='openEMS simulation directory')
    parser.add_argument('--out-dir', default=None, help='output directory (default: <sim-dir>/renders)')
    parser.add_argument('--context-json', default=None, help='PCB geometry context boxes (see module docstring)')
    parser.add_argument('--stride', type=int, default=4, help='peak-scan stride over snapshots')
    args = parser.parse_args(argv)

    sim_dir = Path(args.sim_dir)
    out_dir = Path(args.out_dir) if args.out_dir else sim_dir / 'renders'
    out_dir.mkdir(parents=True, exist_ok=True)
    context = _load_context(args.context_json)

    e_path = sim_dir / 'Efield.h5'
    h_path = sim_dir / 'Hfield.h5'
    for p in (e_path, h_path):
        if not p.exists():
            print(f'ERROR: missing field dump: {p}', file=sys.stderr)
            return 1

    e_fd, e_peak = load_peak_snapshot(e_path, stride=args.stride)
    h_fd, h_peak = load_peak_snapshot(h_path, stride=args.stride)
    print(f'E peak |E| = {e_peak:.4g} V/m at t = {e_fd.time_s * 1e9:.3f} ns (snapshot {e_fd.timestep})')
    print(f'H peak |H| = {h_peak:.4g} A/m at t = {h_fd.time_s * 1e9:.3f} ns (snapshot {h_fd.timestep})')

    # render both fields at the E-peak time for physical consistency:
    # pick the H snapshot closest in time to the E peak.
    r = HDF5FieldReader()
    r.open(str(h_path))
    try:
        keys = r.timestep_keys
        best = min(range(len(keys)), key=lambda i: abs(float(r.read_timestep(i).time_s) - e_fd.time_s))
        h_fd = r.read_timestep(best)
    finally:
        r.close()

    outputs = [
        render_isosurfaces(
            e_fd, out_dir / 'em3d_efield_iso.png', context=context,
            title=f'|E| isosurfaces — t = {e_fd.time_s * 1e9:.2f} ns', unit='V/m',
        ),
        render_isosurfaces(
            h_fd, out_dir / 'em3d_hfield_iso.png', context=context,
            title=f'|H| isosurfaces — t = {h_fd.time_s * 1e9:.2f} ns', unit='A/m',
            level_colors=((0.10, 0.55, 0.45), (0.95, 0.65, 0.10)),
            camera_azimuth=-40.0, camera_elevation=28.0,
        ),
        render_cut_plane(
            e_fd, out_dir / 'em3d_efield_cut_y.png', axis='y',
            title='|E| — vertical cut (x–z plane)', unit='V/m',
        ),
        render_cut_plane(
            h_fd, out_dir / 'em3d_hfield_top.png', axis='z',
            title='|H| — horizontal cut (x–y plane, top view)', unit='A/m',
        ),
    ]
    for p in outputs:
        print(f'wrote {p}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())