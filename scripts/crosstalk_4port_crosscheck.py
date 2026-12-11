#!/usr/bin/env python3
"""4-port coupled-microstrip FDTD vs analytical crosstalk cross-check.

Audit §12 follow-up / §22 "tightening path".  The analytical
``CrosstalkAnalyzer`` (Hammerstad-Jensen + Simonovich Kb/Kf) reports
absolute NEXT/FEXT as engineering estimates: the reference-amplitude
convention (Va vs Va/2) and the Ke-vs-Ke' normalisation were quantified
against the rigorous TWO-MODE PLATEAU (a hand derivation), not against a
full-wave solver.  This script closes that gap with real FDTD:

  * builds a symmetric two-line / 4-port microstrip fixture through the
    shipped bridge (``boundary_style='msl'`` — the §26/§29 validated
    boundary convention),
  * excites the AGGRESSOR near-end port (port 1) and measures the excited
    column: S11 (agg reflection), S21 (agg through), S31 (NEXT),
    S41 (FEXT) — the unexcited columns are zero by design (single run),
  * compares |S31|, |S41| against ``analyze_coupled_microstrip()`` on the
    SAME geometry (copper thickness 0 = the FDTD sheet-metal convention),
    and against the rigorous two-mode FEXT plateau (Va/4)|dTD|/TR.

Measurement planes — why TWO variants run
-----------------------------------------
MSLPort samples the total voltage/current at the mesh line snapped to
``start[prop] + MeasPlaneShift*direction`` (vendor ports.py:340-379) and
separates travelling waves THERE (``uf_inc = 0.5*(uf_tot + if_tot*Z_ref)``,
ports.py:230-232).  The bridge default ``MeasPlaneShift = 0.4*seg_len``
(openems_bridge.py:576) puts the plane 8 mm INSIDE a 20 mm line:

  * ``default`` variant: the shipped pattern as-is.  S31 then only sees
    NEXT wavelets generated BEHIND the victim plane (x_g > 9 mm: 12 of
    20 mm of line) and S41 only FEXT wavelets generated in FRONT of it —
    a mixed quantity, NOT edge-referenced NEXT/FEXT.  This variant
    characterises what the shipped 4-port pattern actually measures.
  * ``edge`` variant: the victim ports' (3, 4) MeasPlaneShift is text-
    overridden to the feed-shift distance (0.5 mm at res 0.25), putting
    the measurement plane at the line EDGE.  The travelling-wave split
    there then classifies correctly: at port 3 (near end) everything
    backwards-travelling is "reflected" (= NEXT) and everything
    forwards-travelling is "incident"; at port 4 (far end) the FEXT
    wavelets (towards the far end) land in "reflected".  This is the
    edge-referenced quantity the analytical model describes — the
    primary cross-check measurement.

Parasitic extension coupling (bounded, modelled)
------------------------------------------------
Every endpoint port emits a metal extension from the port edge to the
domain boundary (openems_bridge.py:599-628; required for the matched
through-case termination, §31 finding C).  The mesh domain spans the
GROUND extent ± pad (ground = board bounds + 5 mm margin,
openems_bridge.py:291-297; pad = max(10*res, 2)), so each extension is
8.5 mm long at the defaults — and only the outer PML_CELLS*res (2.0 mm,
at the domain face) is PML-shielded; ~6.5 mm of it couples in parallel
at the same gap as the main line.  The two lines' extensions run
parallel to each other, so a parasitic coupling remains (the script
parses the exact box geometry from the generated text):

  * S31 (edge plane): + far-end-extension backward wavelets —
    full-amplitude driver, <= ~(ext_far − pml)/L of NEXT
    (<= ~32% at the defaults, coherent-addition bound).
  * S41 (edge plane): + near-end-extension forward wavelets driven by
    the backwards-launched feed wave (half amplitude) —
    <= ~0.5*(ext_near − pml)/L (<= ~16% at the defaults).

Both bounds assume coherent addition and uniform coupling density; the
measured ratios are reported against the UNCORRECTED model predictions,
with these bounds as the interpretation band.  The default-vs-edge
variant pair further constrains the artifact: both variants share the
same extension geometry, so the edge-minus-default difference isolates
the mainline coupling between the two measurement planes.

Conventions
-----------
Bridge port convention (audit §28, openEMS tutorial): S_ij = p_i.uf_ref /
p_exc.uf_inc — a travelling-wave ratio normalised by the INCIDENT wave at
the excited port; MSLPort auto-extracts each line's Z_ref, so identical
lines cancel in the ratio.  The analytical model refers its amplitudes to
the aggressor step Va: next_v = Kb·Va·min(1, L/Lsat),
fext_v = (Va/2)(Ke−Km)·TD/TR.  The measured ratios therefore quantify the
convention factor directly — |S41|/|fext_v| ≈ 0.5-0.67 would confirm the
§22 decomposition (×2 Va-vs-VaFE reference × ~1.12 Ke-vs-Ke'), while
|S41|/plateau ≈ 1 would confirm the two-mode plateau as the rigorous
benchmark.  (Predictions recorded in audit §22 before this run.)

Mesh note: the fixture resolves W and the gap at >= 2 cells per feature
at the default res 0.25; --res lets a refinement point be run for mesh
sensitivity of the ratios.

Requires the openEMS bindings (host /usr/bin/python3.14 + the vendor
bundle is the proven ABI).  Skips cleanly when they are unavailable.

Usage:
    /usr/bin/python3.14 scripts/crosstalk_4port_crosscheck.py \
        --work-dir /tmp/crosstalk-xcheck [--res 0.25] [--s-mm 0.5] [--fig]

Gap-scaling discriminator (--s-mm): at tight gaps (g = S/W <= ~1) the
victim MSLPort probes overlap the aggressor's quasi-static fringing
field — the measured |S31|/|S41| stay flat across the band and nearly
equal (quasi-static pickup), while propagating NEXT/FEXT rise ~linearly
with f (see spectral_flatness in the JSON).  Sweeping S upward separates
the two: fringing pickup decays fast with gap, propagating crosstalk
slowly (~1/g).  Compare band-edge ratios against next_code_rise.
"""
import argparse
import json
import math
import os
import re
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import numpy as np

# --------------------------------------------------------------------------
# Fixture geometry (defaults = the pre-check geometry sized for the mesh):
#   symmetric pair, W 0.5 mm, edge-to-edge gap S 0.5 mm (g = 1.0), on
#   0.8 mm er 4.3 substrate, coupling length 20 mm.  u = W/H = 0.625 and
#   g = 1.0 are inside the H-J validity range; Ke < Km (negative FEXT)
#   holds at g >= 1.0 (audit §22).  L = 20 mm < Lsat (~30-150 mm over the
#   comparison band) — the NEXT linear regime, no saturation kink.
# --------------------------------------------------------------------------
W_MM = 0.5
S_MM = 0.5
H_MM = 0.8          # substrate height (trace plane z)
ER = 4.3
LENGTH_MM = 20.0
X_TRACE_START = 1.0             # trace endpoints (board bounds start at 0)
X_TRACE_END = X_TRACE_START + LENGTH_MM
Y_AGG = 1.5         # aggressor centreline
FREQ_BAND_GHZ = (0.2, 1.0)   # comparison band (excitation centres 0.5 GHz)
PML_CELLS = 8


def _two_mode_plateau(analyzer, length_mm, tr_ns):
    """Rigorous two-mode FEXT plateau (Va = 1): (1/4)|dTD|/TR.

    dTD = td_odd − td_even with the mode delays from the analyzer's own
    H-J mode computation (audit-internal use of its private helpers; the
    plateau definition is §22's, cross-checked there against Simonovich
    eqs. 10/11 and an independent two-mode arrival simulation).
    """
    u = W_MM / H_MM
    g = S_MM / W_MM
    z0_single, er_eff_single = analyzer._single_line(u, ER)
    _, _, er_eff_e, er_eff_o = analyzer._coupled_modes(u, g, ER,
                                                       z0_single, er_eff_single)
    c = 299.792458  # mm/ns
    td_e = length_mm * math.sqrt(er_eff_e) / c
    td_o = length_mm * math.sqrt(er_eff_o) / c
    return 0.25 * abs(td_o - td_e) / tr_ns, td_e, td_o


def build_project(res, max_timesteps, end_criteria):
    from simsuite.si.openems_bridge import OpenEMSConfig, OpenEMSProject
    from simsuite.si.stackup import DielectricLayer, StackupBuild
    from simsuite.si.trace_extractor import TraceNet, TraceSegment

    y_vic = Y_AGG + W_MM + S_MM
    x0, x1 = X_TRACE_START, X_TRACE_END
    cfg = OpenEMSConfig(
        fdtd_resolution=res,
        max_freq_ghz=1.0,          # Gaussian centre 0.5 GHz (validated fixture pattern)
        end_criteria=end_criteria,
        max_timesteps=max_timesteps,
        boundary_pml_cells=PML_CELLS,
        boundary_style='msl',   # §26/§29 validated convention
        dump_fields=False,      # study run: CalcPort needs no field dumps
    )
    project = OpenEMSProject(cfg)
    project.set_stackup(
        StackupBuild(layers=[DielectricLayer(thickness_mm=H_MM, er=ER)]))
    project.set_board_bounds(0, 0, x1 + 1, y_vic + 1.5)
    project.add_ground_plane(3, {3: 0.0})
    agg = TraceNet('AGG', [TraceSegment('AGG', 3, (x0, Y_AGG), (x1, Y_AGG),
                                        W_MM, LENGTH_MM)])
    vic = TraceNet('VIC', [TraceSegment('VIC', 3, (x0, y_vic), (x1, y_vic),
                                        W_MM, LENGTH_MM)])
    project.add_microstrip_trace(agg, {3: H_MM})
    project.add_microstrip_trace(vic, {3: H_MM})
    # Ports: AGG start (1, EXCITED), AGG end (2), VIC start (3), VIC end (4).
    project.add_trace_ports(agg, excite_port_at_start=True)
    project.add_trace_ports(vic, excite_port_at_start=True)
    # add_trace_ports(excite_port_at_start=False) would excite the VIC FAR
    # END — the flag selects WHICH end, not whether.  Silence port 3: the
    # cross-check measures the single excited column (port 1) only.
    project._ports[2].excite = False
    return project


def _edge_plane_transform(script_text, feed_shift):
    """Move the VIC measurement ports (net trace_1 = ports 3/4) to the
    line edge: MeasPlaneShift = feed_shift instead of 0.4*seg_len.

    Deterministic text override on the generated script (the port line is
    emitted as ONE line, openems_bridge.py:593-598); the shipped bridge
    is not modified — this is a study-script measurement choice.
    """
    pattern = re.compile(r'MSLPort\(CSX, \d+, trace_1,[^\n]*')
    matches = pattern.findall(script_text)
    if len(matches) != 2:
        raise RuntimeError(
            f'edge-plane transform expected 2 victim MSLPort lines, '
            f'found {len(matches)}')
    return pattern.sub(
        lambda m: re.sub(r'MeasPlaneShift=[\d.]+',
                         f'MeasPlaneShift={feed_shift:.4f}', m.group(0)),
        script_text)


def _parse_extension_lengths(script_text, trace_x0, trace_x1, tol=1e-6):
    """Parse the port-edge extension boxes from the generated script.

    The extensions are the trace-metal AddBox calls reaching beyond the
    main trace span (openems_bridge.py:599-628).  Returns per metal
    variable {'near_mm': ..., 'far_mm': ...} — near = extension behind
    the start port, far = extension beyond the end port.
    """
    pat = re.compile(
        r'(trace_\d+)\.AddBox\(start=\(([-\d.]+), ([-\d.]+), ([-\d.]+)\), '
        r'stop=\(([-\d.]+), ([-\d.]+), ([-\d.]+)\)')
    out: dict = {}
    for m in pat.finditer(script_text):
        var = m.group(1)
        xs, xe = float(m.group(2)), float(m.group(5))
        lo, hi = min(xs, xe), max(xs, xe)
        if lo < trace_x0 - tol:
            out.setdefault(var, {})['near_mm'] = trace_x0 - lo
        if hi > trace_x1 + tol:
            out.setdefault(var, {})['far_mm'] = hi - trace_x1
    return out


def _run_variant(project, sim_dir, edge_plane, res, timeout):
    """Run the fixture; return (result, generated_script_text).

    ``edge_plane`` wraps project.generate_script so the victim ports'
    MeasPlaneShift is moved to the line edge (see module docstring);
    the wrapper also captures the (possibly transformed) script text so
    the caller can parse the exact fixture geometry.  Everything else
    (child-process ABI, touchstone discovery, truncation warning,
    warning scan) is the shipped run() path.
    """
    os.makedirs(sim_dir, exist_ok=True)
    captured: dict = {}
    orig_gen = project.generate_script
    feed_shift = max(2.0 * res, 0.2)

    def _gen_capturing(sim_path='/tmp/simsuite_openems', excite_only=None):
        text = orig_gen(sim_path, excite_only)
        if edge_plane:
            text = _edge_plane_transform(text, feed_shift)
        captured['text'] = text
        return text

    project.generate_script = _gen_capturing
    try:
        result = project.run(sim_path=sim_dir, timeout=timeout)
    finally:
        project.generate_script = orig_gen
    return result, captured.get('text', '')


def _analyse_variant(freq, s31, s41, args, steps, wall, truncated):
    """Band ratios of one variant against the analytical model."""
    from simsuite.si.crosstalk import CrosstalkAnalyzer

    analyzer = CrosstalkAnalyzer()
    band = (freq >= FREQ_BAND_GHZ[0] * 1e9) & (freq <= FREQ_BAND_GHZ[1] * 1e9)
    rows = []
    for k in np.flatnonzero(band):
        f_hz = float(freq[k])
        r = analyzer.analyze_coupled_microstrip(
            W_MM, S_MM, H_MM, LENGTH_MM, freq_hz=f_hz, er=ER,
            thickness_mm=0.0, aggressor_v=1.0)
        tr_ns = 0.35e9 / f_hz   # the analyzer's default TR derivation
        plateau, _td_e, _td_o = _two_mode_plateau(analyzer, LENGTH_MM, tr_ns)
        rows.append({
            'f_ghz': f_hz / 1e9,
            's31': float(s31[k]), 's41': float(s41[k]),
            'next_code': float(r.next_v), 'fext_code': float(r.fext_v),
            'plateau': float(plateau),
            'ke': r.ke, 'km': r.km, 'kb': r.kb,
            'td_ns': r.td_ns, 'lsat_mm': r.lsat_mm,
        })

    f_ghz = np.array([r['f_ghz'] for r in rows])
    s31 = np.array([r['s31'] for r in rows])
    s41 = np.array([r['s41'] for r in rows])
    next_code = np.array([abs(r['next_code']) for r in rows])
    fext_code = np.array([abs(r['fext_code']) for r in rows])
    plateau = np.array([r['plateau'] for r in rows])

    r_next = s31 / next_code          # |S31| / code NEXT (Va=1)
    r_fext = s41 / fext_code          # |S41| / code FEXT magnitude
    r_fext_tp = s41 / plateau         # |S41| / two-mode plateau

    def _stats(a):
        return {'median': float(np.median(a)),
                'min': float(a.min()), 'max': float(a.max())}

    i5 = int(np.argmin(np.abs(f_ghz - 0.5)))
    summary = {
        'fdtd': {'res_mm': args.res, 'steps': steps, 'wall_s': round(wall, 1),
                 'end_criteria': args.end_criteria, 'truncated': truncated},
        'band_ghz': list(FREQ_BAND_GHZ),
        'spectral_flatness': {
            'note': 'band-edge ratio |.(1.0 GHz)|/|.(0.2 GHz)|.  A '
                    'propagating NEXT/FEXT replica rises ~linearly with f '
                    'in the linear regime (next_code_rise/fext_code_rise '
                    '>> 1); a quasi-static near-field pickup (aggressor '
                    'fringing field overlapping the victim probe path at '
                    'tight gaps) stays ~1 regardless of the model.',
            'abs_s31_rise': float(s31[-1] / max(s31[0], 1e-12)),
            'abs_s41_rise': float(s41[-1] / max(s41[0], 1e-12)),
            'next_code_rise': float(next_code[-1] / max(next_code[0], 1e-12)),
            'fext_code_rise': float(fext_code[-1] / max(fext_code[0], 1e-12)),
        },
        'ratio_abs_s31_over_next_code': _stats(r_next),
        'ratio_abs_s41_over_fext_code': _stats(r_fext),
        'ratio_abs_s41_over_two_mode_plateau': _stats(r_fext_tp),
        'at_0p5_ghz': {
            'abs_s31_db': float(20 * math.log10(max(s31[i5], 1e-12))),
            'abs_s41_db': float(20 * math.log10(max(s41[i5], 1e-12))),
            'next_code_db': float(20 * math.log10(next_code[i5])),
            'fext_code_db': float(20 * math.log10(fext_code[i5])),
            'plateau_db': float(20 * math.log10(plateau[i5])),
        },
    }
    arrays = {'f_ghz': f_ghz, 's31': s31, 's41': s41,
              'next_code': next_code, 'fext_code': fext_code,
              'plateau': plateau, 'r_next': r_next, 'r_fext': r_fext,
              'r_fext_tp': r_fext_tp}
    return summary, rows, arrays


def main(argv=None) -> int:
    global S_MM  # gap-scaling discriminator: --s-mm rebinds the module
    #               constant; build_project/_analyse_variant/figure read it
    #               at call time.
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--work-dir', required=True)
    ap.add_argument('--res', type=float, default=0.25)
    ap.add_argument('--s-mm', type=float, default=S_MM,
                    help='edge-to-edge gap (default 0.5; sweep it to '
                         'separate propagating crosstalk from quasi-static '
                         'fringing pickup — see spectral_flatness)')
    ap.add_argument('--max-timesteps', type=int, default=30000)
    ap.add_argument('--end-criteria', type=float, default=1e-3)
    ap.add_argument('--timeout', type=int, default=540)
    ap.add_argument('--fig', action='store_true',
                    help='render the comparison figure (matplotlib)')
    args = ap.parse_args(argv)
    S_MM = args.s_mm

    from simsuite.app.config import SimSuiteConfig
    if not SimSuiteConfig().openems_available:
        print('openEMS bindings not available — cross-check skipped')
        return 0

    from simsuite.si.touchstone import parse_touchstone

    work = os.path.abspath(args.work_dir)
    os.makedirs(work, exist_ok=True)

    project = build_project(args.res, args.max_timesteps, args.end_criteria)
    n_ports = len(project._ports)
    assert n_ports == 4, f'fixture must be 4-port, got {n_ports}'

    pml_depth = PML_CELLS * args.res

    variants = {}
    gap_tag = f's{args.s_mm:g}'
    for label, edge_plane in (('default', False), ('edge', True)):
        sim_dir = os.path.join(work, f'run_{label}_{gap_tag}_res{args.res:g}')
        print(f'\n===== variant "{label}" -> {sim_dir} =====')
        t0 = time.time()
        try:
            result, script_text = _run_variant(project, sim_dir, edge_plane,
                                               args.res, args.timeout)
        except Exception as exc:  # study script: report, don't crash
            print(f'variant {label} FAILED: {exc}')
            continue
        wall = time.time() - t0
        print(f'FDTD: success={result.success}  ({wall:.1f} s wall)')
        for w in result.warnings:
            print('NOTE:', w)
        if not result.success or result.touchstone_path is None:
            print('STDERR tail:\n', result.stderr[-3000:])
            continue
        from simsuite.si.openems_bridge import _parse_openems_iterations
        steps = _parse_openems_iterations(
            os.path.join(sim_dir, 'openEMS_stats.txt'))
        print(f'steps executed: {steps}  truncation: {result.truncation_warning}')

        # Exact extension geometry parsed from the generated script — the
        # parasitic-coupling bounds (docstring) use these, not estimates.
        ext = _parse_extension_lengths(script_text, X_TRACE_START, X_TRACE_END)
        ext_near = max((v.get('near_mm', 0.0) for v in ext.values()), default=0.0)
        ext_far = max((v.get('far_mm', 0.0) for v in ext.values()), default=0.0)
        ext_near_nonpml = max(0.0, ext_near - pml_depth)
        ext_far_nonpml = max(0.0, ext_far - pml_depth)
        print(f'extensions: near={ext_near:.2f} mm far={ext_far:.2f} mm '
              f'(PML depth {pml_depth:.2f} mm; non-PML coupling '
              f'{ext_near_nonpml:.2f}/{ext_far_nonpml:.2f} mm)')

        # ---- parse the excited column (port 1 = AGG near end) ----------
        ts = parse_touchstone(result.touchstone_path)
        assert ts.n_ports == 4
        s11 = np.abs(ts.s[(0, 0)])
        s21 = np.abs(ts.s[(0, 1)])
        s31 = np.abs(ts.s[(0, 2)])   # NEXT: victim near end
        s41 = np.abs(ts.s[(0, 3)])   # FEXT: victim far end
        freq = ts.freq_hz
        col_energy = s11 ** 2 + s21 ** 2 + s31 ** 2 + s41 ** 2
        print(f'sanity: mean|S21|={s21.mean():.4f}  '
              f'max column energy={col_energy.max():.4f}')

        summary, rows, arrays = _analyse_variant(
            freq, s31, s41, args, steps, wall,
            result.truncation_warning is not None)
        summary['sanity'] = {'mean_abs_s21': float(s21.mean()),
                             'max_col_energy': float(col_energy.max())}
        summary['extension_artifact'] = {
            'near_mm': ext_near, 'far_mm': ext_far,
            'pml_depth_mm': pml_depth,
            'bound_s31_far_extension_frac': ext_far_nonpml / LENGTH_MM,
            'bound_s41_near_extension_frac': 0.5 * ext_near_nonpml / LENGTH_MM,
        }
        variants[label] = {'summary': summary, 'rows': rows, 'arrays': arrays,
                           'touchstone': result.touchstone_path}

        print(f'--- variant "{label}" summary ---')
        print(json.dumps(summary, indent=2))

        out_json = os.path.join(work, f'xcheck_{label}_{gap_tag}_res{args.res:g}.json')
        with open(out_json, 'w') as fh:
            json.dump({'summary': summary, 'rows': rows}, fh, indent=2)
        out_csv = os.path.join(work, f'xcheck_{label}_{gap_tag}_res{args.res:g}.csv')
        with open(out_csv, 'w') as fh:
            fh.write('f_ghz,abs_s31,abs_s41,next_code,fext_code,plateau,'
                     'ratio_s31_next,ratio_s41_fext,ratio_s41_plateau\n')
            for r, rn, rf, rp in zip(rows, arrays['r_next'],
                                     arrays['r_fext'], arrays['r_fext_tp']):
                fh.write(f"{r['f_ghz']:.4f},{r['s31']:.6e},{r['s41']:.6e},"
                         f"{abs(r['next_code']):.6e},{abs(r['fext_code']):.6e},"
                         f"{r['plateau']:.6e},{rn:.4f},{rf:.4f},{rp:.4f}\n")
        print(f'wrote {out_json}\nwrote {out_csv}')

    if not variants:
        print('no variant completed — cross-check inconclusive')
        return 1

    combined = {
        'geometry_mm': {'W': W_MM, 'S': S_MM, 'H': H_MM, 'L': LENGTH_MM,
                        'er': ER, 'u': W_MM / H_MM, 'g': S_MM / W_MM},
        'variants': {k: v['summary'] for k, v in variants.items()},
    }
    if 'default' in variants and 'edge' in variants:
        d, e = variants['default']['arrays'], variants['edge']['arrays']
        i5 = int(np.argmin(np.abs(e['f_ghz'] - 0.5)))
        combined['edge_vs_default'] = {
            'note': 'edge plane sees the full 20 mm mainline; the bridge-'
                    'default interior plane only the segment behind it — '
                    'ratios characterise the shipped 4-port pattern',
            's31_edge_over_default_0p5ghz':
                float(e['s31'][i5] / max(d['s31'][i5], 1e-12)),
            's41_edge_over_default_0p5ghz':
                float(e['s41'][i5] / max(d['s41'][i5], 1e-12)),
            's31_band_median_ratio':
                float(np.median(e['s31'] / np.maximum(d['s31'], 1e-12))),
            's41_band_median_ratio':
                float(np.median(e['s41'] / np.maximum(d['s41'], 1e-12))),
        }
    out = os.path.join(work, f'xcheck_combined_{gap_tag}_res{args.res:g}.json')
    with open(out, 'w') as fh:
        json.dump(combined, fh, indent=2)
    print(f'\nwrote {out}')

    # side-by-side ratio table at 0.5 GHz
    print('\n=== |S31|/NEXT and |S41|/FEXT ratios @0.5 GHz ===')
    print(f"{'variant':<10} {'S31/next':>10} {'S41/fext':>10} {'S41/plateau':>12}")
    for label, v in variants.items():
        a = v['arrays']
        i5 = int(np.argmin(np.abs(a['f_ghz'] - 0.5)))
        print(f'{label:<10} {a["r_next"][i5]:>10.3f} {a["r_fext"][i5]:>10.3f} '
              f'{a["r_fext_tp"][i5]:>12.3f}')

    if args.fig and 'edge' in variants:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        a = variants['edge']['arrays']
        f_ghz = a['f_ghz']
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.0, 7.6), sharex=True)
        ax1.plot(f_ghz, 20 * np.log10(np.maximum(a['s31'], 1e-12)),
                 color='#d62728', lw=1.6, label='FDTD |S31| (edge plane)')
        ax1.plot(f_ghz, 20 * np.log10(np.maximum(a['s41'], 1e-12)),
                 color='#1f77b4', lw=1.6, label='FDTD |S41| (edge plane)')
        if 'default' in variants:
            d = variants['default']['arrays']
            ax1.plot(d['f_ghz'], 20 * np.log10(np.maximum(d['s31'], 1e-12)),
                     color='#d62728', lw=1.0, ls='--', alpha=0.6,
                     label='FDTD |S31| (bridge-default plane)')
            ax1.plot(d['f_ghz'], 20 * np.log10(np.maximum(d['s41'], 1e-12)),
                     color='#1f77b4', lw=1.0, ls='--', alpha=0.6,
                     label='FDTD |S41| (bridge-default plane)')
        ax1.plot(f_ghz, 20 * np.log10(a['next_code']), '--', color='#d62728',
                 lw=1.2, label='code NEXT (Va-referenced)')
        ax1.plot(f_ghz, 20 * np.log10(a['fext_code']), '--', color='#1f77b4',
                 lw=1.2, label='code |FEXT| (Va-referenced)')
        ax1.plot(f_ghz, 20 * np.log10(a['plateau']), ':', color='#2ca02c',
                 lw=1.4, label='two-mode plateau (Va/4)|dTD|/TR')
        ax1.set_ylabel('dB (magnitude)')
        ax1.set_title(f'Coupled microstrip FDTD vs analytical crosstalk — '
                      f'W={W_MM} S={S_MM} H={H_MM} er={ER} L={LENGTH_MM:g} mm, '
                      f'res {args.res} mm, msl boundaries', fontsize=10)
        ax1.grid(alpha=0.3)
        ax1.legend(fontsize=8, loc='lower left')
        ax2.plot(f_ghz, a['r_next'], color='#d62728', lw=1.6,
                 label='|S31| / code NEXT (edge plane)')
        ax2.plot(f_ghz, a['r_fext'], color='#1f77b4', lw=1.6,
                 label='|S41| / code |FEXT| (edge plane)')
        ax2.plot(f_ghz, a['r_fext_tp'], color='#2ca02c', lw=1.6,
                 label='|S41| / two-mode plateau')
        ax2.axhline(1.0, color='k', lw=0.8, ls='--')
        ax2.axhline(2.0, color='gray', lw=0.8, ls=':')
        ax2.axhline(0.5, color='gray', lw=0.8, ls=':')
        ax2.set_ylabel('ratio')
        ax2.set_xlabel('frequency [GHz]')
        ax2.set_yscale('log')
        ax2.set_ylim(0.2, 4.0)
        ax2.grid(alpha=0.3, which='both')
        ax2.legend(fontsize=8)
        fig.tight_layout()
        fig_path = os.path.join(work, f'xcheck_fig_{gap_tag}_res{args.res:g}.png')
        fig.savefig(fig_path, dpi=140)
        plt.close(fig)
        print(f'wrote {fig_path}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
