from __future__ import annotations

import math
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Import the global config singleton for subprocess env
from simsuite.app.config import config as _app_config
from simsuite.si.stackup import StackupBuild
from simsuite.si.trace_extractor import TraceNet


@dataclass
class OpenEMSConfig:
    fdtd_resolution: float = 0.5
    max_freq_ghz: float = 10.0
    boundary_pml_cells: int = 8
    # Boundary-face style. "pml_all" (default): PML on all six faces with
    # the per-direction budget clamp (§24). "msl": the openEMS tutorial
    # convention for microstrip/panel geometries — PML on x/y (clamped),
    # PEC on the ground face (z-lo), MUR on the air face (z-hi). PML on
    # the ground face stagnates depth-independently on MSL fixtures
    # (audit §26/§30: separating it from a coincident PEC sheet does not
    # cure it; the residual pins at the source sheet plane); z-hi PML
    # converges but biases Z0 +8 % vs the MUR lid (-1 %). Assumes the
    # reference ground sits at the bottom copper plane (§23 z-map).
    boundary_style: str = "pml_all"
    end_criteria: float = 1e-4
    max_timesteps: int = 100000
    dump_fields: bool = True
    dump_file_type: str = 'hdf5'
    # TD field snapshots per excitation period. openEMS schedules dumps every
    # Nyquist/OverSampling timesteps (Nyquist = timesteps per excitation
    # period), so this is the only knob the solver exposes for dump density.
    # 4 = openEMS global default.
    dump_over_sampling: int = 4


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
    # Real copper geometry: each track segment as ((x1,y1),(x2,y2)).  A PCB
    # net is a graph of segments (branches, vias, several layers), not one
    # ordered path, so `points` (a polyline through the segment start-points)
    # can stitch unrelated tracks with artificial jumps.  The metal builder
    # and domain bounds use `segments` when present so the FDTD meshes the
    # actual copper; `points` is kept for port nearest-point/end lookup.
    segments: list[tuple[tuple[float, float], tuple[float, float]]] | None = None


@dataclass
class SimulationResult:
    touchstone_path: str | None = None
    success: bool = False
    stdout: str = ''
    stderr: str = ''
    n_ports: int = 0
    truncation_warning: str | None = None
    warnings: list[str] = field(default_factory=list)


@dataclass
class SMatrixResult:
    """Result of a full per-port-excitation S-matrix sweep (run_smatrix)."""
    success: bool = False
    n_ports: int = 0
    runs_completed: int = 0
    freq_hz: np.ndarray | None = None
    s_matrix: np.ndarray | None = None  # (nfreq, n, n) complex; [:, i, j] = S_ij
    touchstone_path: str | None = None
    stderr: str = ''
    truncation_warning: str | None = None
    warnings: list[str] = field(default_factory=list)


def _parse_openems_iterations(stats_path: str) -> int | None:
    """Iterations executed, from openEMS ``openEMS_stats.txt`` (or None).

    The file is written by the solver when ``FDTD.Run(dump_statistics=
    True)``; the line of interest looks like ``600\\t% number of
    iterations``.
    """
    try:
        with open(stats_path) as fh:
            for line in fh:
                parts = line.strip().split('\t')
                if len(parts) >= 2 and parts[-1].strip() == '% number of iterations':
                    return int(float(parts[0]))
    except (OSError, ValueError):
        return None
    return None


def _truncation_warning(sim_path: str, max_timesteps: int) -> str | None:
    """Warning text when the FDTD run hit its max-timesteps cap, else None.

    A truncated run keeps an undecayed residual field: the port-probe DFT
    window never converges and the S-parameters can come out
    non-physical (observed on the demo microstrip at 0.1 mm cells:
    |S21| > 1 with an 81k cap, clean run at 0.2/0.15 mm).  Finer meshes
    need proportionally more steps for the same decay tail — the tail
    does NOT shrink with the cell size.
    """
    iters = _parse_openems_iterations(os.path.join(sim_path, 'openEMS_stats.txt'))
    if iters is not None and iters >= max_timesteps:
        return (f'FDTD reached max_timesteps={max_timesteps} before the fields '
                f'decayed to end_criteria — S-parameters may be unreliable. '
                f'Increase max_timesteps (the decay tail grows for finer '
                f'meshes, it does not shrink).')
    return None


# openEMS announces every pathology it hits on stderr (verified against real
# runs: cap truncation, z-PML silently demoted to PEC, NrTS below 3x the
# excitation length, over-small timestep). Surface them instead of swallowing.
_KNOWN_OPENEMS_WARNINGS = (
    'Max. number of timesteps was reached',
    'Not enough lines in direction',
    'smaller than three times the excitation',
    'timestep seems to be very small',
    'resetting to PEC',
)


def _scan_openems_warnings(stderr: str | None, limit: int = 6) -> list[str]:
    """Deduped list of known openEMS warning lines from a run's stderr."""
    if not stderr:
        return []
    seen: list[str] = []
    for line in stderr.splitlines():
        line = line.strip()
        if not line:
            continue
        if any(k in line for k in _KNOWN_OPENEMS_WARNINGS) and line not in seen:
            seen.append(line)
            if len(seen) >= limit:
                break
    return seen


def _pml_budget_for_lines(requested: int, n_lines: int) -> int:
    """PML cell budget honored by openEMS for ``n_lines`` mesh lines.

    ``Operator_Ext_UPML::Create_UPML`` (operator_ext_upml.cpp) silently
    demotes a whole direction to PEC when
    ``(size_lo + 1) + (size_hi + 1) >= GetNumberOfLines(dir)`` — with
    PML on both faces at budget ``b`` that is ``2*(b + 1) >= n_lines``
    (``GetNumberOfLines`` counts MESH LINES, the ``full`` flag is
    ignored).  The largest honored budget is therefore
    ``(n_lines - 3) // 2``; the result is clamped to ``requested``
    (floor 1 — below that even ``PML_1`` demotes).  A thin dielectric
    stack gives the z direction far fewer lines than x/y, so one budget
    for all six faces either demotes z (the panel default PML_8 on a
    typical stackup mesh) or over-absorbs x/y — clamp per direction.
    """
    return max(1, min(requested, (n_lines - 3) // 2))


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


def build_layer_z_map(board, stackup: StackupBuild | None = None,
                      trace_z_fallback: float = 0.8) -> dict[int, float]:
    """Per-copper-layer z (mm) for the FDTD structure (audit §23).

    Convention (matches the verified demo pattern and the port-probe
    geometry in :meth:`OpenEMSProject.generate_script`): ``z = 0`` is
    the BOTTOM copper plane and z increases UPWARD — top-layer traces
    sit on top of the dielectric stack with air above them, the
    reference ground goes on the bottom layer, and the ports probe
    from the trace plane down toward the ground.

    ``board.copper_layers`` is top→bottom (ascending layer id) and
    ``stackup.layers`` (from :func:`build_stackup`) enumerates the
    dielectric gaps in the same top→bottom order, so the copper layer
    at top→bottom position k has ``sum(thicknesses[k:])`` of
    dielectric below it.  Without a (complete) stackup every layer
    but the bottom one — which stays at z = 0 as the reference — is
    placed at ``trace_z_fallback``.
    """
    coppers = board.copper_layers  # top→bottom
    if not coppers:
        return {}
    ds = [d.thickness_mm for d in (stackup.layers if stackup else [])]
    n = len(coppers)
    z: dict[int, float] = {}
    for k, cl in enumerate(coppers):
        if n > 1 and len(ds) >= n - 1:
            z[cl.id] = float(sum(ds[k:k + n - 1]))
        else:
            z[cl.id] = 0.0 if k == n - 1 else trace_z_fallback
    return z


class OpenEMSProject:
    def __init__(self, config: OpenEMSConfig | None = None):
        self._config = config or OpenEMSConfig()
        self._traces: list[SimulationTrace] = []
        self._ports: list[SimulationPort] = []
        self._stackup: StackupBuild | None = None
        self._board_bounds: tuple[float, float, float, float] | None = None
        self._substrate_top_z: float = 0.0
        # Setup-time notes (e.g. PML budget clamped to the mesh line
        # count) from the most recent generate_script() call; run() and
        # run_smatrix() surface them alongside the scanned openEMS
        # warnings so a silently degraded boundary reaches the user.
        self._setup_warnings: list[str] = []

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
        # NOTE: the whole trace is placed at the FIRST segment's layer z —
        # a multi-layer net's off-layer segments are meshed at this plane
        # (full per-layer grouping would ripple into port/trace naming; the
        # XY copper geometry below is exact regardless).
        z = layer_to_z.get(net.segments[0].layer_id, self._substrate_top_z)
        # `points` stays the start-point polyline: port end/nearest-point
        # lookups rely on points[0]/points[-1] being the net's extremes.
        # `segments` carries the REAL copper — the metal builder and domain
        # bounds use it so a branched / multi-layer net is meshed as its
        # actual tracks instead of a start-point zig-zag of artificial jumps
        # (same bug class as the EM field-map overlay, audit §18/§19).
        points = [seg.start_mm for seg in net.segments]
        points.append(net.segments[-1].end_mm)
        segments = [(seg.start_mm, seg.end_mm) for seg in net.segments]
        self._traces.append(SimulationTrace(
            net_name=net.net_name,
            layer_id=net.segments[0].layer_id,
            points=points,
            width_mm=net.avg_width_mm or 0.2,
            z_mm=z,
            segments=segments,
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

    def generate_script(self, sim_path: str = '/tmp/simsuite_openems',
                        excite_only: int | None = None) -> str:
        """Generate the child-process openEMS script.

        ``excite_only`` (1-based port number) restricts excitation to a
        single port: the run then contributes exactly one COLUMN of the
        S-matrix and serializes it to ``s_col_<n>.npz`` for assembly by
        :meth:`run_smatrix`. When None, every port flagged ``excite`` is
        excited in the single run; measured columns follow the openEMS
        tutorial convention ``S_ij = p_i.uf_ref / p_exc.uf_inc``. Columns
        of unexcited ports cannot be measured in one run — for 2-port
        projects they are estimated via reciprocity + port symmetry (noted
        in the Touchstone header and stdout); for larger N they are zero
        with a stdout warning. Use :meth:`run_smatrix` for the exact
        N-port matrix.
        """
        cfg = self._config
        if excite_only is not None and (
                not isinstance(excite_only, int)
                or not (1 <= excite_only <= len(self._ports))):
            raise ValueError(
                f'excite_only={excite_only!r} out of range: project has '
                f'{len(self._ports)} port(s)')
        self._setup_warnings = []
        lines: list[str] = []
        _w = lines.append

        _w('#!/usr/bin/env python3')
        _w('import numpy as np')
        _w('import os, sys')
        _w('from openEMS import openEMS')
        _w('from CSXCAD import ContinuousStructure')
        _w('from openEMS.ports import LumpedPort, MSLPort')
        _w('')
        _w(f'sim_path = {sim_path!r}')
        _w('os.makedirs(sim_path, exist_ok=True)')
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
                # Bound the domain by the REAL copper (every segment
                # endpoint) when available, so the start-point polyline can
                # never clip the mesh around an off-path track end.
                bound_pts = ([p for seg in trace.segments for p in seg]
                             if trace.segments else trace.points)
                for pt in bound_pts:
                    all_x.append(pt[0])
                    all_y.append(pt[1])
            x_min, x_max = min(all_x), max(all_x)
            y_min, y_max = min(all_y), max(all_y)

        res = max(cfg.fdtd_resolution, 1e-6)
        pad = max(res * 10, 2.0)

        _w('# ----- Mesh: extend bounds for PML -----')
        # Uniform ~res-spaced background grid across the whole domain. The
        # old scheme refined only around trace endpoints, which left giant
        # cells (10+ mm) across long trace middles and in the PML region —
        # CFL is set by the smallest cell, so the big cells bought nothing
        # but inaccuracy and poor PML absorption.
        _w(f'n_x = max(1, int(np.ceil(({x_max + pad:.4f} - ({x_min - pad:.4f})) / {res:.4f})))')
        _w(f'x_ext = np.linspace({x_min - pad:.4f}, {x_max + pad:.4f}, n_x + 1)')
        _w(f'n_y = max(1, int(np.ceil(({y_max + pad:.4f} - ({y_min - pad:.4f})) / {res:.4f})))')
        _w(f'y_ext = np.linspace({y_min - pad:.4f}, {y_max + pad:.4f}, n_y + 1)')
        _w('for x in x_ext: mesh.AddLine("x", x)')
        _w('for y in y_ext: mesh.AddLine("y", y)')
        # Vertical mesh must span every metal plane (ports run from z=0 up
        # to the trace z) and never collapse to fewer than 3 lines.
        z_mesh_top = self._substrate_top_z
        all_zs = [t.z_mm for t in self._traces]
        if all_zs:
            z_mesh_top = max(z_mesh_top, max(all_zs))
        if z_mesh_top <= 0:
            z_mesh_top = 0.8  # matches the no-stackup substrate default
        _w(f'for z in np.linspace(0, {z_mesh_top:.3f}, max(5, int({z_mesh_top:.3f} / {res:.4f}) + 2)):')
        _w('    mesh.AddLine("z", z)')
        # Metal/dielectric interface planes that miss the uniform z grid get
        # their own line — but only when far enough from it that the extra
        # line cannot create a degenerate (near-zero-width) cell.
        n_base_z = max(5, int(z_mesh_top / res) + 2)
        base_z = np.linspace(0, z_mesh_top, n_base_z)
        base_z_spacing = z_mesh_top / (n_base_z - 1) if n_base_z > 1 else z_mesh_top
        plane_zs = {t.z_mm for t in self._traces}
        if self._stackup and self._stackup.layers:
            # z is measured UP from the bottom plane while the dielectric
            # list runs top→bottom — accumulate the interface depths from
            # the bottom up so every mesh line sits at its physical depth.
            z_cum = 0.0
            for d in reversed(self._stackup.layers):
                z_cum += d.thickness_mm
                plane_zs.add(z_cum)
        extra_z = [round(float(p), 6) for p in sorted(plane_zs)
                   if 0.0 < p < z_mesh_top
                   and float(np.min(np.abs(base_z - p))) > base_z_spacing / 4.0]
        if extra_z:
            _w(f'for z in {extra_z!r}:')
            _w('    mesh.AddLine("z", z)')
        # Air gap above the highest metal: microstrip fringing/radiated
        # fields live ABOVE the trace, so the mesh and the dump box must
        # extend past it — the top PML then absorbs the outgoing wave
        # instead of the domain ending exactly at the trace plane.
        air_gap = max(4.0 * res, 1.0)
        z_air_top = z_mesh_top + air_gap
        n_air = max(1, math.ceil(air_gap / res))
        _w(f'for z in np.linspace({z_mesh_top:.3f}, {z_air_top:.3f}, {n_air + 1})[1:]:')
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
            # Boxes stack UP from z=0 (the bottom plane); the dielectric
            # list runs top→bottom, so material i (layers[i], ε of the
            # gap above copper i) is placed at the reversed position —
            # each ε stays with its physical depth (audit §23).
            z_pos = 0.0
            for i in reversed(range(len(stackup.layers))):
                d = stackup.layers[i]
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
        ref_traces = [t for t in self._traces if t.is_reference]
        for gnd_num, t in enumerate(ref_traces):
            _w(f'gnd_{gnd_num} = CSX.AddMetal("gnd_{gnd_num}")')
            xs = [p[0] for p in t.points]
            ys = [p[1] for p in t.points]
            _w(f'gnd_{gnd_num}.AddBox('
               f'start=({min(xs):.3f}, {min(ys):.3f}, {t.z_mm:.4f}), '
               f'stop=({max(xs):.3f}, {max(ys):.3f}, {t.z_mm:.4f}), priority=10)')

        sig_traces = [t for t in self._traces if not t.is_reference]
        trace_by_name: dict[str, SimulationTrace] = {t.net_name: t for t in sig_traces}
        trace_var_by_name: dict[str, str] = {}
        for idx, t in enumerate(sig_traces):
            safe_name = t.net_name.replace(' ', '_').replace('.', '_').replace('/', '_')
            _w(f'trace_{idx} = CSX.AddMetal("trace_{idx}_{safe_name}")')
            trace_var_by_name[t.net_name] = f'trace_{idx}'
            # Build the metal from the REAL copper segments (one box per
            # track); fall back to consecutive point pairs for traces that
            # carry no segment info.  The old start-point polyline linked
            # unrelated tracks with artificial jump boxes across empty space.
            segs = (t.segments if t.segments
                    else list(zip(t.points[:-1], t.points[1:])))
            for (x1, y1), (x2, y2) in segs:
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

        _w('# ----- Ports -----')
        _w('# Trace-END ports use MSLPort (transmission-line port: planar E/H')
        _w('# probes at a measurement plane, auto Z_ref extraction — the')
        _w('# openEMS-tutorial standard, e.g. Tutorials/MSL_NotchFilter.py).')
        _w('# Interior ports fall back to LumpedPort (vertical gap source).')
        _w('port_objs = []')
        gnd_zs = [t.z_mm for t in ref_traces]
        for port in self._ports:
            t = trace_by_name.get(port.net_name)
            if t is None or len(t.points) < 1:
                continue
            pts = t.points
            near_idx = min(range(len(pts)),
                           key=lambda k: math.hypot(pts[k][0] - port.x_mm,
                                                    pts[k][1] - port.y_mm))
            port_x, port_y = pts[near_idx]
            w = t.width_mm
            z_top = t.z_mm
            port_num = port.number
            R = port.impedance
            if excite_only is not None:
                excite_val = 1 if port.number == excite_only else 0
            else:
                excite_val = 1 if port.excite else 0
            # Inward direction at a trace ENDPOINT — MSLPort orients its
            # feed/measurement planes from sign(stop - start), so start is
            # the line edge and stop points INTO the trace. Getting this
            # backwards would put the port box outside the line.
            inward = None
            seg_len = 0.0
            if len(pts) >= 2:
                if near_idx == 0:
                    inward = (pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])
                elif near_idx == len(pts) - 1:
                    inward = (pts[-2][0] - pts[-1][0], pts[-2][1] - pts[-1][1])
                if inward is not None:
                    seg_len = math.hypot(*inward)
            if inward is not None and seg_len >= max(4.0 * res, 0.4):
                if abs(inward[0]) >= abs(inward[1]):
                    prop_axis = 'x'
                    dir_sign = 1 if inward[0] >= 0 else -1
                else:
                    prop_axis = 'y'
                    dir_sign = 1 if inward[1] >= 0 else -1
                feed_shift = max(2.0 * res, 0.2)
                meas_shift = 0.4 * seg_len
                meas_shift = max(meas_shift, feed_shift + 2.0 * res)
                meas_shift = min(meas_shift, 0.7 * seg_len)
                depth = min(meas_shift + 2.0 * res, seg_len)
                # Voltage probe spans the trace plane down to the ground plane
                z_bot = 0.0
                for gz in gnd_zs:
                    if abs(gz - z_top) > 1e-9:
                        z_bot = gz
                        break
                if prop_axis == 'x':
                    start = (port_x, port_y - w / 2, z_top)
                    stop = (port_x + dir_sign * depth, port_y + w / 2, z_bot)
                else:
                    start = (port_x - w / 2, port_y, z_top)
                    stop = (port_x + w / 2, port_y + dir_sign * depth, z_bot)
                metal_var = trace_var_by_name.get(port.net_name, 'trace_0')
                _w(f'_p = MSLPort(CSX, {port_num}, {metal_var}, '
                   f'({start[0]:.4f}, {start[1]:.4f}, {start[2]:.4f}), '
                   f'({stop[0]:.4f}, {stop[1]:.4f}, {stop[2]:.4f}), '
                   f'"{prop_axis}", "z", excite={excite_val}, '
                   f'FeedShift={feed_shift:.4f}, '
                   f'MeasPlaneShift={meas_shift:.4f}, priority=10)')
                # Port-edge extension: carry the trace metal from the port
                # edge outward to the domain boundary so the port sees a
                # continuous line that the PML absorbs. Without it the
                # trace ends in open air just behind the feed and the
                # open-end reflection inflates |S11| toward 1 (A/B verified
                # on a 4mm demo line: 0.985 -> 0.089 at 0.5 GHz).
                if prop_axis == 'x':
                    y0, y1 = port_y - w / 2, port_y + w / 2
                    if dir_sign > 0:
                        x_bnd = x_min - pad
                        if port_x - x_bnd > res:
                            _w(f'{metal_var}.AddBox(start=({x_bnd:.4f}, {y0:.4f}, {z_top:.4f}), '
                               f'stop=({port_x:.4f}, {y1:.4f}, {z_top:.4f}), priority=10)')
                    else:
                        x_bnd = x_max + pad
                        if x_bnd - port_x > res:
                            _w(f'{metal_var}.AddBox(start=({port_x:.4f}, {y0:.4f}, {z_top:.4f}), '
                               f'stop=({x_bnd:.4f}, {y1:.4f}, {z_top:.4f}), priority=10)')
                else:
                    x0, x1 = port_x - w / 2, port_x + w / 2
                    if dir_sign > 0:
                        y_bnd = y_min - pad
                        if port_y - y_bnd > res:
                            _w(f'{metal_var}.AddBox(start=({x0:.4f}, {y_bnd:.4f}, {z_top:.4f}), '
                               f'stop=({x1:.4f}, {port_y:.4f}, {z_top:.4f}), priority=10)')
                    else:
                        y_bnd = y_max + pad
                        if y_bnd - port_y > res:
                            _w(f'{metal_var}.AddBox(start=({x0:.4f}, {port_y:.4f}, {z_top:.4f}), '
                               f'stop=({x1:.4f}, {y_bnd:.4f}, {z_top:.4f}), priority=10)')
            else:
                _w(f'_p = LumpedPort(CSX, {port_num}, {R}, '
                   f'({port_x:.4f}, {port_y - w / 2:.4f}, 0), '
                   f'({port_x:.4f}, {port_y + w / 2:.4f}, {z_top:.4f}), '
                   f'"z", excite={excite_val}, priority=20)')
            _w('port_objs.append(_p)')
        _w('')

        if cfg.dump_fields:
            ft = 1 if cfg.dump_file_type.lower() == 'hdf5' else 0
            # openEMS schedules TD snapshots every Nyquist/OverSampling
            # timesteps (Nyquist = timesteps per excitation period), so
            # OverSampling is the only knob for dump density. 4 = solver
            # default; higher = more snapshots per period (bigger files).
            overs = max(1, int(cfg.dump_over_sampling))
            _w('# ----- Field dumps -----')
            _w('dump_e = CSX.AddDump("Efield")')
            _w('dump_e.SetDumpType(0)')
            _w('dump_e.SetDumpMode(0)')
            _w(f'dump_e.SetFileType({ft})')
            _w(f'dump_e.SetOverSampling({overs})')
            _w(f'dump_e.AddBox(start=({x_min - pad:.2f}, {y_min - pad:.2f}, 0), '
               f'stop=({x_max + pad:.2f}, {y_max + pad:.2f}, {z_air_top:.4f}), priority=0)')
            _w('dump_h = CSX.AddDump("Hfield")')
            _w('dump_h.SetDumpType(1)')
            _w('dump_h.SetDumpMode(0)')
            _w(f'dump_h.SetFileType({ft})')
            _w(f'dump_h.SetOverSampling({overs})')
            _w(f'dump_h.AddBox(start=({x_min - pad:.2f}, {y_min - pad:.2f}, 0), '
               f'stop=({x_max + pad:.2f}, {y_max + pad:.2f}, {z_air_top:.4f}), priority=0)')
            _w('')

        _w('# ----- Excitation & BC -----')
        _w(f'FDTD.SetGaussExcite({cfg.max_freq_ghz / 2}e9, {cfg.max_freq_ghz / 2}e9)')
        # Per-direction PML budgets, clamped to the mesh line counts:
        # openEMS silently demotes a whole direction to PEC when
        # 2*(budget+1) >= mesh lines (operator_ext_upml.cpp Create_UPML),
        # and a thin dielectric stack gives z far fewer lines than x/y —
        # one budget for all six faces either demotes z (the old uniform
        # PML_8 on a typical panel mesh) or over-absorbs x/y.
        res_s = float(f'{res:.4f}')
        n_lines_x = max(1, math.ceil(
            (float(f'{x_max + pad:.4f}') - float(f'{x_min - pad:.4f}'))
            / res_s)) + 1
        n_lines_y = max(1, math.ceil(
            (float(f'{y_max + pad:.4f}') - float(f'{y_min - pad:.4f}'))
            / res_s)) + 1
        # z: base grid + surviving interface lines + air-gap lines — the
        # same counts the emitted script produces (no AddLine duplicates:
        # extras are filtered off the base grid, air lines start above
        # z_mesh_top).
        n_base_z_script = max(5, int(float(f'{z_mesh_top:.3f}') / res_s + 2))
        n_lines_z = n_base_z_script + len(extra_z) + n_air
        _req = cfg.boundary_pml_cells
        style = cfg.boundary_style
        if style not in ('pml_all', 'msl'):
            raise ValueError(
                f'unknown boundary_style {style!r} '
                f'(expected "pml_all" or "msl")')
        budgets: dict[str, int] = {}
        for _dir_name, _n_lines in (('x', n_lines_x), ('y', n_lines_y)):
            _b = _pml_budget_for_lines(_req, _n_lines)
            budgets[_dir_name] = _b
            if _b < _req:
                note = (f'PML budget for {_dir_name}: requested {_req} cells, '
                        f'mesh honors {_b} ({_n_lines} {_dir_name} mesh lines '
                        f'-- openEMS demotes to PEC when 2*(budget+1) >= '
                        f'line count)')
                if note not in self._setup_warnings:
                    self._setup_warnings.append(note)
                _w(f'# NOTE: {note}')
        if style == 'msl':
            # Tutorial convention (audit §26): PEC on the ground face, MUR
            # on the air face. z-PML at the ground face stagnates
            # depth-independently (§30: a 1-3 cell separation from a
            # coincident PEC sheet does not cure it — the driver is the
            # face PML itself; the residual pins at the source sheet
            # plane); z-hi PML converges but biases Z0 +8 % vs the MUR
            # lid (-1 %).
            bc = ([f'PML_{budgets["x"]}'] * 2 + [f'PML_{budgets["y"]}'] * 2
                  + ['PEC', 'MUR'])
            note = ("boundary_style='msl': PEC on the ground face (z-lo), "
                    'MUR on the air face (z-hi) -- openEMS tutorial '
                    'convention for microstrip/panel geometries (audit §26)')
            if note not in self._setup_warnings:
                self._setup_warnings.append(note)
            _w(f'# NOTE: {note}')
        else:
            _b = _pml_budget_for_lines(_req, n_lines_z)
            budgets['z'] = _b
            if _b < _req:
                note = (f'PML budget for z: requested {_req} cells, '
                        f'mesh honors {_b} ({n_lines_z} z mesh lines '
                        f'-- openEMS demotes to PEC when 2*(budget+1) >= '
                        f'line count)')
                if note not in self._setup_warnings:
                    self._setup_warnings.append(note)
                _w(f'# NOTE: {note}')
            bc = ([f'PML_{budgets["x"]}'] * 2 + [f'PML_{budgets["y"]}'] * 2
                  + [f'PML_{budgets["z"]}'] * 2)
        _w(f'FDTD.SetBoundaryCond({bc!r})')
        _w('')
        _w('# ----- Run -----')
        # dump_statistics writes openEMS_stats.txt (iterations executed,
        # timestep, total numerical time) — run() uses it to detect a
        # max-timesteps truncation and warn instead of silently returning
        # a non-converged touchstone.
        _w('FDTD.Run(sim_path, cleanup=True, dump_statistics=True)')
        _w('')

        max_freq_ghz = cfg.max_freq_ghz
        _w('# ----- Post-process: CalcPort + Touchstone -----')
        if excite_only is not None:
            # Per-port excitation sweep: this run contributes ONE column of
            # the S-matrix (column `excite_only`: S_ij for every port i, with
            # port `excite_only` driven). Serialize freq + column to an npz
            # so run_smatrix() can assemble the full N-port matrix from N
            # runs. Early return keeps the default single-run path byte-for-
            # byte identical.
            _w(f'freq = np.linspace(1e6, {max_freq_ghz}e9, 1001)')
            _w('for p in port_objs:')
            _w('    p.CalcPort(sim_path, freq, ref_impedance=50)')
            _w(f'exc_port = port_objs[{excite_only - 1}]')
            _w('den = exc_port.uf_inc')
            # Relative noise floor: uf_inc/uf_ref absolute magnitudes can be
            # tiny (truncated coarse-mesh excitation) while their RATIOS are
            # physically meaningful — an absolute epsilon would zero the whole
            # column. Scale by the column's own peak instead.
            _w('den_scale = float(np.max(np.abs(den))) if den.size else 0.0')
            _w('num = np.stack([pi.uf_ref for pi in port_objs], axis=1).astype(complex)')
            _w('s_col = np.divide(num, den[:, None],')
            _w('                  out=np.zeros_like(num),')
            _w('                  where=np.abs(den)[:, None] > 1e-12 * den_scale)')
            _w(f"np.savez(os.path.join(sim_path, 's_col_{excite_only}.npz'),")
            _w('          freq=freq, s_col=s_col)')
            _w(f'print(f"Column {excite_only}/{{len(port_objs)}} written", flush=True)')
            _w('print("SIMULATION COMPLETE", flush=True)')
            return '\n'.join(lines)
        _w('n_ports = len(port_objs)')
        _w(f'freq = np.linspace(1e6, {max_freq_ghz}e9, 1001)')
        _w('for p in port_objs:')
        _w('    p.CalcPort(sim_path, freq, ref_impedance=50)')
        _w('')
        _w('# S_ij of excited port j: S_ij = p_i.uf_ref / p_j.uf_inc')
        _w('# (openEMS tutorial convention, e.g. MSL_NotchFilter.py).')
        _w('n = n_ports')
        _w('s = np.zeros((len(freq), n, n), dtype=complex)')
        _w('exc_idx = [k for k, p in enumerate(port_objs) if p.excite]')
        _w('if not exc_idx:')
        _w('    exc_idx = [0]')
        _w('for j in exc_idx:')
        _w('    den = port_objs[j].uf_inc')
        _w('    den_scale = float(np.max(np.abs(den))) if den.size else 0.0')
        _w('    num = np.stack([pi.uf_ref for pi in port_objs], axis=1).astype(complex)')
        _w('    s[:, :, j] = np.divide(num, den[:, None],')
        _w('                          out=np.zeros_like(num),')
        _w('                          where=np.abs(den)[:, None] > 1e-12 * den_scale)')
        _w('# Columns of UNexcited ports cannot be measured in a single run:')
        _w('# 2-port -> estimate via reciprocity (S_ij = S_ji) + port symmetry')
        _w('# (S_jj = S_ii); larger N -> zero + stdout warning.')
        _w('unmeasured = [j for j in range(n) if j not in exc_idx]')
        _w('for j in unmeasured:')
        _w('    if n == 2 and (1 - j) in exc_idx:')
        _w('        s[:, 1 - j, j] = s[:, j, 1 - j]')
        _w('        s[:, j, j] = s[:, 1 - j, 1 - j]')
        _w('    else:')
        _w('        print(f"WARNING: S-column {j + 1} is zero - port {j + 1} was not excited in this single run; use run_smatrix() for the full N-port matrix", flush=True)')
        _w('if unmeasured and n == 2:')
        _w('    print("NOTE: single-run mode - unexcited column(s) estimated via reciprocity/symmetry; run run_smatrix() for exact values", flush=True)')
        _w('')
        _w('# Write Touchstone file')
        _w('ts_path = os.path.join(sim_path, f"port.s{n_ports}p")')
        _w('with open(ts_path, "w") as fh:')
        _w('    fh.write("! Generated by KiCad SimSuite openEMS\\n")')
        _w('    fh.write(f"! Excited port(s): {[k + 1 for k in exc_idx]}; ")')
        _w('    fh.write("! unexcited columns estimated (reciprocity/symmetry) or zero; run run_smatrix() for the exact matrix\\n")')
        _w('    fh.write("# GHz S MA R 50\\n")')
        _w('    for k in range(len(freq)):')
        _w('        line = f"{freq[k]/1e9:.9f}"')
        _w('        for j in range(n_ports):')
        _w('            for i in range(n_ports):')
        _w('                mag = abs(s[k, i, j])')
        _w('                ang = np.angle(s[k, i, j], deg=True)')
        _w('                line += f" {mag:.10f} {ang:.6f}"')
        _w('        fh.write(line + "\\n")')
        _w('print(f"Touchstone written: {ts_path}", flush=True)')
        _w('print("SIMULATION COMPLETE", flush=True)')

        return '\n'.join(lines)

    def _run_script(self, script: str, python_bin: str | None,
                    timeout: int) -> tuple[int, str, str]:
        """Write ``script`` to a temp file and execute it with ``python_bin``.

        Resolves the child interpreter's ABI so the ABI-matched openEMS
        bindings directory lands on the child's PYTHONPATH. Propagates
        FileNotFoundError / TimeoutExpired; callers decide how to report.
        """
        if python_bin is None:
            python_bin = sys.executable or 'python3'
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
            proc = subprocess.run(
                [python_bin, script_path],
                capture_output=True, text=True, timeout=timeout,
                env=child_env,
            )
            return proc.returncode, proc.stdout, proc.stderr
        finally:
            os.unlink(script_path)

    def run(self, python_bin: str | None = None, sim_path: str = '/tmp/simsuite_openems',
            timeout: int = 600) -> SimulationResult:
        # Default to the interpreter running SimSuite: the openEMS Python
        # bindings are built for a specific CPython ABI, and a bare
        # 'python3' on PATH can be a different version (-> the child fails
        # to load the .so, e.g. "No module named 'CSXCAD.CSXCAD'").
        if python_bin is None:
            python_bin = sys.executable or 'python3'
        script = self.generate_script(sim_path)
        try:
            returncode, stdout, stderr = self._run_script(script, python_bin, timeout)
        except FileNotFoundError:
            return SimulationResult(
                success=False,
                stdout='',
                stderr=f'Python interpreter not found: {python_bin}',
                n_ports=len(self._ports),
            )
        touchstone = None
        sp = Path(sim_path)
        for ext in [f'.s{len(self._ports)}p', '.s2p', '.s4p']:
            ts = sp / f'port{ext}'
            if ts.exists():
                touchstone = str(ts)
                break
        if returncode == 0 or (returncode != 0 and touchstone):
            return SimulationResult(
                touchstone_path=touchstone,
                success=returncode == 0,
                stdout=stdout,
                stderr=stderr,
                n_ports=len(self._ports),
                truncation_warning=_truncation_warning(
                    str(sp), self._config.max_timesteps),
                warnings=[*self._setup_warnings,
                          *_scan_openems_warnings(stderr)],
            )
        return SimulationResult(
            success=False,
            stdout=stdout,
            stderr=stderr,
            n_ports=len(self._ports),
            # A truncated run can ALSO fail post-processing (empty probe
            # DFT -> no touchstone, rc != 0); the truncation warning and
            # scanned openEMS warnings must still be surfaced, not buried
            # in the raw stderr dump.  (Empirically verified: openEMS
            # writes openEMS_stats.txt even when the cap is hit.)
            truncation_warning=_truncation_warning(
                str(sp), self._config.max_timesteps),
            warnings=[*self._setup_warnings,
                      *_scan_openems_warnings(stderr)],
        )

    def run_smatrix(self, sim_path: str = '/tmp/simsuite_openems_smatrix',
                    python_bin: str | None = None,
                    timeout: int = 600) -> SMatrixResult:
        """Full N-port S-matrix via per-port excitation (one FDTD run per port).

        Run ``j`` excites ONLY port ``j`` and serializes its S-column
        (``s_col_j.npz``); the columns are assembled into the full
        ``(nfreq, n, n)`` matrix and written as a combined ``port.sNp``
        Touchstone under ``sim_path``. This replaces the old single-run
        approximation, where columns of unexcited ports were meaningless.

        Cost: n FDTD runs (each with its own ``_port<j>`` subdirectory under
        ``sim_path``). For passive reciprocal structures the result should
        satisfy S_ij ≈ S_ji — a useful sanity check.
        """
        n = len(self._ports)
        result = SMatrixResult(n_ports=n)
        if n == 0:
            result.stderr = 'run_smatrix: no ports defined on this project'
            return result
        if python_bin is None:
            python_bin = sys.executable or 'python3'
        columns: list[np.ndarray] = []
        freq: np.ndarray | None = None
        errors: list[str] = []
        truncations: list[str] = []
        warnings: list[str] = []
        try:
            for j in range(1, n + 1):
                port_sim = os.path.join(sim_path, f'_port{j}')
                script = self.generate_script(port_sim, excite_only=j)
                returncode, _stdout, stderr = self._run_script(script, python_bin, timeout)
                npz = Path(port_sim) / f's_col_{j}.npz'
                if returncode != 0 or not npz.exists():
                    # The failed port's run may still have been truncated
                    # (stats file is written even when the cap is hit);
                    # surface that instead of only the rc/error text.
                    warn = _truncation_warning(port_sim, self._config.max_timesteps)
                    if warn:
                        truncations.append(f'port {j}: {warn}')
                    for wline in _scan_openems_warnings(stderr):
                        tagged = f'port {j}: {wline}'
                        if tagged not in warnings:
                            warnings.append(tagged)
                    errors.append(f'port {j} run failed (rc={returncode}): '
                                  f'{(stderr or "").strip()[-400:]}')
                    break
                warn = _truncation_warning(port_sim, self._config.max_timesteps)
                if warn:
                    truncations.append(f'port {j}: {warn}')
                for wline in _scan_openems_warnings(stderr):
                    tagged = f'port {j}: {wline}'
                    if tagged not in warnings:
                        warnings.append(tagged)
                with np.load(npz) as data:
                    col = np.asarray(data['s_col'])
                    if freq is None:
                        freq = np.asarray(data['freq'])
                if col.ndim != 2 or col.shape[1] != n or col.shape[0] != len(freq):
                    errors.append(f'port {j} column has wrong shape {col.shape} '
                                  f'(expected ({len(freq)}, {n}))')
                    break
                columns.append(col)
                result.runs_completed += 1
            # The mesh (and any PML-budget clamp note) is identical across
            # the per-port excitation runs — surface it once, untagged.
            warnings = [n for n in self._setup_warnings if n not in warnings] \
                + warnings
            if len(columns) != n or freq is None:
                result.stderr = '\n'.join(errors) or f'only {len(columns)}/{n} columns computed'
                if truncations:
                    result.truncation_warning = '; '.join(truncations)
                result.warnings = warnings
                return result
            s_matrix = np.empty((len(freq), n, n), dtype=complex)
            for j, col in enumerate(columns):
                s_matrix[:, :, j] = col
            os.makedirs(sim_path, exist_ok=True)
            ts_path = os.path.join(sim_path, f'port.s{n}p')
            with open(ts_path, 'w') as fh:
                fh.write('! Generated by KiCad SimSuite openEMS '
                         '(per-port excitation sweep)\n')
                fh.write('# GHz S MA R 50\n')
                for k in range(len(freq)):
                    line = f'{freq[k] / 1e9:.9f}'
                    for j in range(n):
                        for i in range(n):
                            mag = abs(s_matrix[k, i, j])
                            ang = np.angle(s_matrix[k, i, j], deg=True)
                            line += f' {mag:.10f} {ang:.6f}'
                    fh.write(line + '\n')
            result.success = True
            result.freq_hz = freq
            result.s_matrix = s_matrix
            result.touchstone_path = ts_path
            if truncations:
                result.truncation_warning = '; '.join(truncations)
            result.warnings = warnings
            return result
        except FileNotFoundError:
            result.stderr = f'Python interpreter not found: {python_bin}'
            return result
