from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import math
import sys
import textwrap
import subprocess
import tempfile
import os

import numpy as np

from simsuite.core.board import BoardData
from simsuite.si.stackup import build_stackup, StackupBuild, DielectricLayer
from simsuite.si.trace_extractor import TraceSegment, TraceNet, CoupledPair

# Import the global config singleton for subprocess env
from simsuite.app.config import config as _app_config


@dataclass
class OpenEMSConfig:
    fdtd_resolution: float = 0.5
    max_freq_ghz: float = 10.0
    boundary_pml_cells: int = 8
    end_criteria: float = 1e-4
    max_timesteps: int = 100000
    dump_fields: bool = True
    dump_file_type: str = 'hdf5'
    dump_interval: int = 10


@dataclass
class SimulationPort:
    number: int
    net_name: str
    x_mm: float
    y_mm: float
    impedance: float = 50.0
    excite: bool = False


@dataclass
class SimulationTrace:
    net_name: str
    layer_id: int
    points: list[tuple[float, float]]
    width_mm: float
    z_mm: float
    is_reference: bool = False


@dataclass
class SimulationResult:
    touchstone_path: str | None = None
    success: bool = False
    stdout: str = ''
    stderr: str = ''
    n_ports: int = 0


def _probe_python_version(python_bin: str) -> tuple[int, int] | None:
    """Best-effort: ask ``python_bin`` for its (major, minor) version.

    Used so run() can put the ABI-matched bindings directory on the child's
    PYTHONPATH even when an explicit interpreter is requested. Returns None
    when the probe fails (caller falls back to the cached parent-tagged env).
    """
    try:
        probe = subprocess.run(
            [python_bin, '-c',
             'import sys; print(sys.version_info[0], sys.version_info[1])'],
            capture_output=True, text=True, timeout=15,
        )
        if probe.returncode == 0:
            parts = probe.stdout.split()
            if len(parts) == 2:
                return (int(parts[0]), int(parts[1]))
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return None


class OpenEMSProject:
    def __init__(self, config: OpenEMSConfig | None = None):
        self._config = config or OpenEMSConfig()
        self._traces: list[SimulationTrace] = []
        self._ports: list[SimulationPort] = []
        self._stackup: StackupBuild | None = None
        self._board_bounds: tuple[float, float, float, float] | None = None
        self._substrate_top_z: float = 0.0

    def set_stackup(self, stackup: StackupBuild, substrate_top_z_mm: float = 0.0):
        self._stackup = stackup
        z_top = substrate_top_z_mm
        if z_top <= 0 and stackup is not None and stackup.layers:
            # Derive from the stackup when not given explicitly: a 0 top
            # collapses the vertical mesh to a single z line and the
            # generated script then fails in CartOperator::SetupCSXGrid
            # ("at least 3 disc-lines in every direction").
            z_top = stackup.total_height_mm
        self._substrate_top_z = z_top

    def set_board_bounds(self, x0: float, y0: float, x1: float, y1: float):
        self._board_bounds = (x0, y0, x1, y1)

    def add_microstrip_trace(self, net: TraceNet, layer_to_z: dict[int, float]):
        if not net.segments:
            return
        z = layer_to_z.get(net.segments[0].layer_id, self._substrate_top_z)
        points = []
        for seg in net.segments:
            points.append(seg.start_mm)
        last = net.segments[-1]
        points.append(last.end_mm)
        self._traces.append(SimulationTrace(
            net_name=net.net_name,
            layer_id=net.segments[0].layer_id,
            points=points,
            width_mm=net.avg_width_mm or 0.2,
            z_mm=z,
        ))

    def add_ground_plane(self, layer_id: int, layer_to_z: dict[int, float]):
        z = layer_to_z.get(layer_id, 0.0)
        bound = self._board_bounds or (0, 0, 100, 100)
        margin = 5
        pts = [
            (bound[0] - margin, bound[1] - margin),
            (bound[2] + margin, bound[1] - margin),
            (bound[2] + margin, bound[3] + margin),
            (bound[0] - margin, bound[3] + margin),
        ]
        self._traces.append(SimulationTrace(
            net_name='GND',
            layer_id=layer_id,
            points=pts,
            width_mm=0,
            z_mm=z,
            is_reference=True,
        ))

    def add_port(self, name: str, net: TraceNet, impedance: float = 50.0,
                 excite: bool = False, position_idx: int = 0):
        if not net.segments:
            return
        seg = net.segments[position_idx] if position_idx < len(net.segments) else net.segments[-1]
        pos = seg.start_mm if position_idx == 0 else seg.end_mm
        port_num = len(self._ports) + 1
        self._ports.append(SimulationPort(
            number=port_num,
            net_name=name,
            x_mm=pos[0],
            y_mm=pos[1],
            impedance=impedance,
            excite=excite,
        ))

    def add_trace_ports(self, net: TraceNet, impedance: float = 50.0,
                        excite_port_at_start: bool = True):
        num = len(self._ports) + 1
        if excite_port_at_start:
            self._ports.append(SimulationPort(num, net.net_name, net.segments[0].start_mm[0],
                                              net.segments[0].start_mm[1], impedance, True))
            num += 1
            self._ports.append(SimulationPort(num, net.net_name, net.segments[-1].end_mm[0],
                                              net.segments[-1].end_mm[1], impedance, False))
        else:
            self._ports.append(SimulationPort(num, net.net_name, net.segments[0].start_mm[0],
                                              net.segments[0].start_mm[1], impedance, False))
            num += 1
            self._ports.append(SimulationPort(num, net.net_name, net.segments[-1].end_mm[0],
                                              net.segments[-1].end_mm[1], impedance, True))

    def generate_script(self, sim_path: str = '/tmp/simsuite_openems') -> str:
        cfg = self._config
        lines: list[str] = []
        _w = lines.append

        _w('#!/usr/bin/env python3')
        _w('import numpy as np')
        _w('import os, sys')
        _w('from openEMS import openEMS')
        _w('from CSXCAD import ContinuousStructure')
        _w('from openEMS.ports import LumpedPort')
        _w('')
        _w(f'sim_path = {sim_path!r}')
        _w(f'os.makedirs(sim_path, exist_ok=True)')
        _w('')

        _w('# FDTD solver')
        _w(f'FDTD = openEMS(EndCriteria={cfg.end_criteria}, NrTS={cfg.max_timesteps})')
        _w('CSX = ContinuousStructure()')
        _w('FDTD.SetCSX(CSX)')
        _w('mesh = CSX.GetGrid()')
        _w('mesh.SetDeltaUnit(1e-3)  # mm')
        _w('')

        if not self._traces:
            x_min, x_max = -5, 5
            y_min, y_max = -5, 5
        else:
            all_x: list[float] = []
            all_y: list[float] = []
            for trace in self._traces:
                for pt in trace.points:
                    all_x.append(pt[0])
                    all_y.append(pt[1])
            x_min, x_max = min(all_x), max(all_x)
            y_min, y_max = min(all_y), max(all_y)

        pad = max(cfg.fdtd_resolution * 10, 2.0)

        _w('# ----- Mesh: extend bounds for PML -----')
        _w(f'x_ext = np.array([{x_min - pad:.3f}, {x_max + pad:.3f}])')
        _w(f'y_ext = np.array([{y_min - pad:.3f}, {y_max + pad:.3f}])')

        for trace in self._traces:
            if trace.is_reference:
                continue
            w = trace.width_mm
            for pt in trace.points:
                x, y = pt
                _w(f'x_ext = np.unique(np.concatenate([x_ext, np.linspace({x - w:.4f}, {x + w:.4f}, 5)]))')
                _w(f'y_ext = np.unique(np.concatenate([y_ext, np.linspace({y - w:.4f}, {y + w:.4f}, 5)]))')

        _w('for x in x_ext: mesh.AddLine("x", x)')
        _w('for y in y_ext: mesh.AddLine("y", y)')
        # Vertical mesh must span every metal plane (ports run from z=0 up
        # to the trace z) and never collapse to fewer than 3 lines.
        z_mesh_top = self._substrate_top_z
        sig_zs = [t.z_mm for t in self._traces if not t.is_reference]
        if sig_zs:
            z_mesh_top = max(z_mesh_top, max(sig_zs))
        if z_mesh_top <= 0:
            z_mesh_top = 0.8  # matches the no-stackup substrate default
        _w(f'for z in np.linspace(0, {z_mesh_top:.3f}, max(5, int({z_mesh_top:.3f} / {cfg.fdtd_resolution}) + 2)):')
        _w('    mesh.AddLine("z", z)')
        _w('')

        _w('# ----- Materials -----')
        stackup = self._stackup
        if stackup and stackup.layers:
            for i, d in enumerate(stackup.layers):
                _w(f'substrate_{i} = CSX.AddMaterial("substrate_{i}", '
                   f'epsilon={d.er}, mue=1.0, kappa=0.0)')
        else:
            _w('substrate = CSX.AddMaterial("substrate", epsilon=4.3, mue=1.0, kappa=0.0)')

        _w('')
        _w('# ----- Substrate volume -----')
        if stackup and stackup.layers:
            z_pos = 0.0
            for i, d in enumerate(stackup.layers):
                z_top = z_pos + d.thickness_mm
                _w(f'substrate_{i}.AddBox('
                   f'start=({x_min - pad:.2f}, {y_min - pad:.2f}, {z_pos:.4f}), '
                   f'stop=({x_max + pad:.2f}, {y_max + pad:.2f}, {z_top:.4f}), priority=0)')
                z_pos = z_top
        else:
            sub_h = self._substrate_top_z if self._substrate_top_z > 0 else 0.8
            _w('substrate.AddBox('
               f'start=({x_min - pad:.2f}, {y_min - pad:.2f}, 0), '
               f'stop=({x_max + pad:.2f}, {y_max + pad:.2f}, {sub_h}), priority=0)')
        _w('')

        _w('# ----- Metals -----')
        gnd_num = 0
        ref_traces = [t for t in self._traces if t.is_reference]
        for t in ref_traces:
            _w(f'gnd_{gnd_num} = CSX.AddMetal("gnd_{gnd_num}")')
            xs = [p[0] for p in t.points]
            ys = [p[1] for p in t.points]
            _w(f'gnd_{gnd_num}.AddBox('
               f'start=({min(xs):.3f}, {min(ys):.3f}, {t.z_mm:.4f}), '
               f'stop=({max(xs):.3f}, {max(ys):.3f}, {t.z_mm:.4f}), priority=10)')
            gnd_num += 1

        sig_traces = [t for t in self._traces if not t.is_reference]
        trace_by_name: dict[str, SimulationTrace] = {t.net_name: t for t in sig_traces}
        for idx, t in enumerate(sig_traces):
            safe_name = t.net_name.replace(' ', '_').replace('.', '_').replace('/', '_')
            _w(f'trace_{idx} = CSX.AddMetal("trace_{idx}_{safe_name}")')
            pts = t.points
            for k in range(len(pts) - 1):
                x1, y1 = pts[k]
                x2, y2 = pts[k + 1]
                lx, ly = x2 - x1, y2 - y1
                seg_len = math.hypot(lx, ly)
                if seg_len < 1e-12:
                    continue
                ux, uy = lx / seg_len, ly / seg_len
                px, py = -uy * t.width_mm / 2, ux * t.width_mm / 2
                corners = [(x1 + px, y1 + py), (x1 - px, y1 - py),
                           (x2 - px, y2 - py), (x2 + px, y2 + py)]
                xs = [c[0] for c in corners]
                ys = [c[1] for c in corners]
                _w(f'trace_{idx}.AddBox('
                   f'start=({min(xs):.4f}, {min(ys):.4f}, {t.z_mm:.4f}), '
                   f'stop=({max(xs):.4f}, {max(ys):.4f}, {t.z_mm:.4f}), priority=10)')
        _w('')

        _w('# ----- Ports (LumpedPort objects) -----')
        _w('port_objs = []')
        for port in self._ports:
            t = trace_by_name.get(port.net_name)
            if t is None or len(t.points) < 1:
                continue
            pts = t.points
            nearest = min(pts, key=lambda p: math.hypot(p[0] - port.x_mm, p[1] - port.y_mm))
            port_x, port_y = nearest
            w = t.width_mm
            z_top = t.z_mm
            port_num = port.number
            R = port.impedance
            excite_val = 1 if port.excite else 0
            _w(f'_p = LumpedPort(CSX, {port_num}, {R}, '
               f'({port_x:.4f}, {port_y - w/2:.4f}, 0), '
               f'({port_x:.4f}, {port_y + w/2:.4f}, {z_top:.4f}), '
               f'"z", excite={excite_val}, priority=20)')
            _w('port_objs.append(_p)')
        _w('')

        if cfg.dump_fields:
            ft = 1 if cfg.dump_file_type.lower() == 'hdf5' else 0
            _w('# ----- Field dumps -----')
            _w('dump_e = CSX.AddDump("Efield")')
            _w(f'dump_e.SetDumpType(0)')
            _w(f'dump_e.SetDumpMode(0)')
            _w(f'dump_e.SetFileType({ft})')
            _w(f'dump_e.AddBox(start=({x_min - pad:.2f}, {y_min - pad:.2f}, 0), '
               f'stop=({x_max + pad:.2f}, {y_max + pad:.2f}, {z_mesh_top:.4f}), priority=0)')
            _w('dump_h = CSX.AddDump("Hfield")')
            _w(f'dump_h.SetDumpType(1)')
            _w(f'dump_h.SetDumpMode(0)')
            _w(f'dump_h.SetFileType({ft})')
            _w(f'dump_h.AddBox(start=({x_min - pad:.2f}, {y_min - pad:.2f}, 0), '
               f'stop=({x_max + pad:.2f}, {y_max + pad:.2f}, {z_mesh_top:.4f}), priority=0)')
            _w('')

        _w('# ----- Excitation & BC -----')
        _w(f'FDTD.SetGaussExcite({cfg.max_freq_ghz / 2}e9, {cfg.max_freq_ghz / 2}e9)')
        pml = f"['PML_{cfg.boundary_pml_cells}'] * 6"
        _w(f'FDTD.SetBoundaryCond({pml})')
        _w('')
        _w('# ----- Run -----')
        _w('FDTD.Run(sim_path, cleanup=True)')
        _w('')

        max_freq_ghz = cfg.max_freq_ghz
        _w('# ----- Post-process: CalcPort + Touchstone -----')
        _w('n_ports = len(port_objs)')
        _w('if n_ports >= 2:')
        _w(f'    freq = np.linspace(1e6, {max_freq_ghz}e9, 1001)')
        _w('    for p in port_objs:')
        _w('        p.CalcPort(sim_path, freq, ref_impedance=50)')
        _w('')
        _w('    # Calculate S-parameters')
        _w('    n = n_ports')
        _w('    s = np.zeros((len(freq), n, n), dtype=complex)')
        _w('    for i, pi in enumerate(port_objs):')
        _w('        for j, pj in enumerate(port_objs):')
        _w('            if i == j:')
        _w('                # reflection: S_ii = V_ref_i / V_inc_i')
        _w('                s[:, i, j] = pj.uf_ref / pj.uf_inc')
        _w('            else:')
        _w('                # S_ij when port j is excited')
        _w('                s[:, i, j] = pi.uf_ref / pj.uf_inc')
        _w('')
        _w('    # Write Touchstone file')
        _w('    ts_path = os.path.join(sim_path, f"port.s{n_ports}p")')
        _w('    header = f"# GHz S MA R 50\\n"')
        _w('    with open(ts_path, "w") as fh:')
        _w('        fh.write(f"! Generated by KiCad SimSuite openEMS\\n")')
        _w('        fh.write(header)')
        _w('        for k in range(len(freq)):')
        _w('            line = f"{freq[k]/1e9:.9f}"')
        _w('            for j in range(n_ports):')
        _w('                for i in range(n_ports):')
        _w('                    mag = abs(s[k, i, j])')
        _w('                    ang = np.angle(s[k, i, j], deg=True)')
        _w('                    line += f" {mag:.10f} {ang:.6f}"')
        _w('            fh.write(line + "\\n")')
        _w('    print(f"Touchstone written: {ts_path}", flush=True)')
        _w('elif n_ports == 1:')
        _w(f'    freq = np.linspace(1e6, {max_freq_ghz}e9, 1001)')
        _w('    port_objs[0].CalcPort(sim_path, freq, ref_impedance=50)')
        _w('    s11 = port_objs[0].uf_ref / port_objs[0].uf_inc')
        _w('    ts_path = os.path.join(sim_path, "port.s1p")')
        _w('    with open(ts_path, "w") as fh:')
        _w('        fh.write("! Generated by KiCad SimSuite openEMS\\n")')
        _w('        fh.write("# GHz S MA R 50\\n")')
        _w('        for k in range(len(freq)):')
        _w('            mag = abs(s11[k])')
        _w('            ang = np.angle(s11[k], deg=True)')
        _w('            fh.write(f"{freq[k]/1e9:.9f} {mag:.10f} {ang:.6f}\\n")')
        _w('    print(f"Touchstone written: {ts_path}", flush=True)')
        _w('print("SIMULATION COMPLETE", flush=True)')

        return '\n'.join(lines)

    def run(self, python_bin: str | None = None, sim_path: str = '/tmp/simsuite_openems',
            timeout: int = 600) -> SimulationResult:
        # Default to the interpreter running SimSuite: the openEMS Python
        # bindings are built for a specific CPython ABI, and a bare
        # 'python3' on PATH can be a different version (-> the child fails
        # to load the .so, e.g. "No module named 'CSXCAD.CSXCAD'").
        if python_bin is None:
            python_bin = sys.executable or 'python3'
        script = self.generate_script(sim_path)
        # Build the environment for the child process so it can import openEMS
        # even when we're using a bundled/vendor install or a custom prefix.
        # Probe the child's actual ABI: bindings are CPython-version-tagged,
        # so an explicitly requested interpreter (e.g. KiCad's embedded 3.11
        # while the plugin dev-venv is 3.12) needs its own site-packages dir
        # on PYTHONPATH, not the parent's.
        child_version = _probe_python_version(python_bin)
        child_env = (
            _app_config.subprocess_env(py_version=child_version)
            if child_version is not None
            else _app_config.subprocess_env()
        ) or None
        with tempfile.NamedTemporaryFile(suffix='.py', mode='w', delete=False) as f:
            f.write(script)
            script_path = f.name
        try:
            result = subprocess.run(
                [python_bin, script_path],
                capture_output=True, text=True, timeout=timeout,
                env=child_env,
            )
            touchstone = None
            sp = Path(sim_path)
            for ext in ['.s%dp' % len(self._ports), '.s2p', '.s4p']:
                ts = sp / f'port{ext}'
                if ts.exists():
                    touchstone = str(ts)
                    break
            if result.returncode == 0 or (result.returncode != 0 and touchstone):
                return SimulationResult(
                    touchstone_path=touchstone,
                    success=result.returncode == 0,
                    stdout=result.stdout,
                    stderr=result.stderr,
                    n_ports=len(self._ports),
                )
            return SimulationResult(
                success=False,
                stdout=result.stdout,
                stderr=result.stderr,
                n_ports=len(self._ports),
            )
        except FileNotFoundError:
            return SimulationResult(
                success=False,
                stdout='',
                stderr=f'Python interpreter not found: {python_bin}',
                n_ports=len(self._ports),
            )
        finally:
            os.unlink(script_path)
