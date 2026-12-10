#!/usr/bin/env python3
"""Render showcase figures for the README.

Produces the "cooler" simulation figures (as opposed to the validation
figures from ``render_validation_images.py`` / the demo scripts):

- ``fig14_em3d_turntable.gif``   360° turntable of the |E| isosurfaces
- ``fig14_fdtd_wave.gif``        (optional, ``--figs fdtdmovie``) |E|
                                 evolution movie from the FDTD run
- ``fig15_sparam_waterfall.png`` 3-D waterfall of |S11| across bands
- ``fig16_tdr_groupdelay.png``   TDR impedance (two edge rates) + group delay
- ``fig17_crosstalk.png``        NEXT/FEXT vs frequency (H-J + Simonovich)
- ``fig18_pdn_streamlines.png``  IR-drop map + current-flow arrows on the
                                 dominant copper layer of the PDB Vout bus
- ``fig19_eye_diagram.png``      NRZ PRBS convolved with the measured S21
                                 eye, at two bitrates

All plots use real simulation/analysis data — no synthetic traces.
``compute_eye`` is a genuine S21 convolution (seeded NRZ PRBS through
the measured transfer function): the 1 MHz–1 GHz demo sweep caps the
usable bitrate near ~1 Gbps, so fig19 shows 500 Mbps (wide open) beside
2 Gbps (band-limited) — the sweep ceiling is part of the story, not
hidden.

Usage:
    python3 scripts/render_readme_showcase.py [--figs all|gif,gifcand,...]
"""
from __future__ import annotations

import argparse
import contextlib
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

DEFAULT_SIM = Path('/tmp/ss_em314c/run_msl')
DEFAULT_H5 = DEFAULT_SIM / 'Efield.h5'
DEFAULT_S2P = DEFAULT_SIM / 'port.s2p'
DEFAULT_BOARD = Path('/home/andre/dev/source/PDB/PDB.kicad_pcb')

# Geometry context for the microstrip demo run — mirrors the boxes the
# openEMS bridge generates (see scripts/demo_microstrip_3d.py):
#   (name, (xmin, xmax, ymin, ymax, zmin, zmax), color, opacity, wireframe)
_MSL_CONTEXT_BOXES = (
    ('substrate', (-7, 13, -7, 11, 0.0, 0.8), (0.55, 0.72, 0.92), 0.12, False),
    ('ground', (-5, 11, -5, 9, -0.015, 0.015), (0.35, 0.35, 0.40), 1.0, False),
    ('trace_ext_left', (-7, 1, 1.6, 2.4, 0.785, 0.815),
     (0.55, 0.38, 0.14), 1.0, False),
    ('trace', (1, 5, 1.6, 2.4, 0.785, 0.815), (0.85, 0.55, 0.20), 1.0, False),
    ('trace_ext_right', (5, 13, 1.6, 2.4, 0.785, 0.815),
     (0.55, 0.38, 0.14), 1.0, False),
    ('port1_meas', (2.585, 2.615, 1.6, 2.4, 0.0, 0.8),
     (0.85, 0.20, 0.20), 0.85, False),
    ('port2_meas', (3.385, 3.415, 1.6, 2.4, 0.0, 0.8),
     (0.85, 0.20, 0.20), 0.85, False),
    ('port1_feed', (1.385, 1.415, 1.6, 2.4, 0.0, 0.8),
     (0.95, 0.65, 0.10), 0.6, False),
    ('port2_feed', (4.585, 4.615, 1.6, 2.4, 0.0, 0.8),
     (0.95, 0.65, 0.10), 0.6, False),
)

# Showcase style: clean white panels, consistent accents, subtle grids.
C_ACCENT = '#2E86DE'   # blue — primary traces
C_WARM = '#E8590C'     # orange — secondary traces
C_GREEN = '#2F9E44'    # green — pass/band markers
C_RED = '#E03131'      # red — NEXT / warnings
C_GRID = dict(alpha=0.25, lw=0.6)


def _style_ax(ax, title: str = '') -> None:
    """Apply the shared showcase look to an axes."""
    ax.grid(True, **C_GRID)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    if title:
        ax.set_title(title, fontsize=11, pad=8)


def _savefig(fig, path: Path, dpi: int = 150) -> Path:
    fig.savefig(path, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'[showcase] wrote {path} ({path.stat().st_size / 1024:.0f} kB)')
    return path


# ---------------------------------------------------------------------------
#  fig14 — FDTD field-evolution GIF
# ---------------------------------------------------------------------------
def _load_e_frames(h5_path: Path, stride: int) -> tuple[list, list]:
    """Return (steps, |E| magnitudes) for every ``stride``-th snapshot."""
    import h5py

    steps, times, mags = [], [], []
    with h5py.File(h5_path, 'r') as f:
        td = f['FieldData/TD']
        keys = sorted(td.keys())
        for k in range(0, len(keys), stride):
            step = int(keys[k])
            comp = td[keys[k]][:]           # (3, nx, ny, nz)
            mags.append(np.sqrt((comp.astype(np.float32) ** 2).sum(axis=0)))
            steps.append(step)
            attrs = td[keys[k]].attrs
            times.append(float(attrs['time'][0]) * 1e9
                         if 'time' in attrs else None)
    return steps, times, mags


def _slice_energy_profile(mag: np.ndarray) -> dict:
    """Per-axis energy profiles so the best cut planes can be picked."""
    return {
        'z_best': int(np.argmax(mag.sum(axis=(0, 1)))),
        'y_best': int(np.argmax(mag.sum(axis=(0, 2)))),
    }


def fig_gif_candidates(h5_path: Path, outdir: Path, stride: int = 12) -> list:
    """Render candidate cut-plane stills so the GIF plane can be chosen."""
    steps, _times, mags = _load_e_frames(h5_path, stride)
    mid = len(mags) // 2
    prof = _slice_energy_profile(mags[mid])
    made = []
    _nx, ny, nz = mags[mid].shape
    cands = {
        'a_horiz_zbest': mags[mid][:, :, prof['z_best']],
        'b_vert_ybest': mags[mid][:, prof['y_best'], :],
        'c_vert_ymid': mags[mid][:, ny // 2, :],
        'd_horiz_ztop': mags[mid][:, :, max(nz - 2, 0)],
    }
    vmax = max(float(m.max()) for m in
               (cands['a_horiz_zbest'], cands['b_vert_ybest'],
                cands['c_vert_ymid'], cands['d_horiz_ztop']))
    for name, sl in cands.items():
        fig, ax = plt.subplots(figsize=(6.4, 5.2))
        im = ax.imshow(sl.T, origin='lower', cmap='inferno',
                       vmin=0, vmax=vmax, aspect='auto')
        ax.set_title(f'candidate {name}  (step {steps[mid]})', fontsize=10)
        ax.set_xlabel('x [cells]')
        fig.colorbar(im, ax=ax, label='|E| [V/m]', shrink=0.85)
        _style_ax(ax)
        made.append(_savefig(fig, outdir / f'fig14_cand_{name}.png', dpi=110))
    return made


def fig_fdtd_gif(h5_path: Path, outdir: Path, stride: int = 3,
                 fps: int = 12, plane: str = 'auto', dpi: int = 90) -> Path:
    """Animated |E| cut-plane movie of the microstrip FDTD run."""
    steps, times, mags = _load_e_frames(h5_path, stride)

    # Locate the plane.  With explicit plane names: 'horiz' (x-y at the
    # energy-peak z) or 'vert' (x-z at the energy-peak y).
    prof = _slice_energy_profile(mags[len(mags) // 2])
    if plane == 'vert':
        idx = prof['y_best']
        frames = [m[:, idx, :] for m in mags]
        xlabel, ylabel = 'x [cells]', 'z [cells]'
        extent_t = 'vertical cut (x–z) at peak-|E| y'
    else:
        idx = prof['z_best']
        frames = [m[:, :, idx] for m in mags]
        xlabel, ylabel = 'x [cells]', 'y [cells]'
        extent_t = 'horizontal cut (x–y) at peak-|E| z'

    vmax = float(np.percentile(
        np.stack([m.max() for m in frames]), 99.5))

    fig, ax = plt.subplots(figsize=(7.2, 5.0), facecolor='black')
    ax.set_facecolor('black')
    im = ax.imshow(frames[0].T, origin='lower', cmap='inferno',
                   vmin=0, vmax=vmax, aspect='auto', animated=True)
    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label('|E| [V/m]', color='white')
    cbar.outline.set_edgecolor('white')
    cbar.ax.tick_params(colors='white')
    cbar.ax.yaxis.label.set_color('white')
    title = ax.set_title('', color='white', fontsize=11)
    sub = ax.set_xlabel('', color='white')
    ax.set_ylabel('', color='white')
    ax.tick_params(colors='white')
    for s in ax.spines.values():
        s.set_color('white')
    tlabel = fig.text(0.99, 0.01, '', ha='right', va='bottom',
                      color='white', fontsize=9)

    def update(i: int):
        im.set_data(frames[i].T)
        step = steps[i]
        t_ns = times[i]
        if t_ns is not None:
            tlabel.set_text(f'step {step}   t = {t_ns:.3f} ns')
        else:
            tlabel.set_text(f'step {step}')
        title.set_text(f'Microstrip FDTD — |E| field evolution '
                       f'({extent_t})')
        sub.set_label(xlabel)
        ax.set_ylabel(ylabel)
        return im, title, sub, tlabel

    anim = FuncAnimation(fig, update, frames=len(frames),
                         blit=False, interval=1000 / fps)
    out = outdir / 'fig14_fdtd_wave.gif'
    anim.save(out, writer=PillowWriter(fps=fps))
    plt.close(fig)
    print(f'[showcase] wrote {out} ({out.stat().st_size / 1024:.0f} kB, '
          f'{len(frames)} frames)')
    return out


# ---------------------------------------------------------------------------
#  fig14 — 360° turntable GIF of the |E| isosurfaces
# ---------------------------------------------------------------------------
def fig_turntable_gif(sim_dir: Path, outdir: Path, n_frames: int = 30,
                      fps: int = 12, size: tuple[int, int] = (800, 600),
                      center_az: float = 17.5, sweep_az: float = 42.5,
                      elevation: float = 30.0) -> Path:
    """Animated sweep of the peak-snapshot |E| isosurfaces.

    The camera oscillates sinusoidally across the frontal azimuth window
    (``center_az ± sweep_az``) instead of a full 360° turntable: the
    opaque ground-plane context box occludes the isosurfaces from the
    back, and near az ≈ 95° the line goes edge-on (measured over an
    azimuth/elevation test grid).  Uses the same context boxes, levels
    and boundary mask as ``fig5_em3d_efield_iso.png`` so the movie and
    the still show the identical scene.  VTK renders '|' literally as
    nothing, so the title avoids pipe characters."""
    import shutil

    from PIL import Image

    from simsuite.em.field_visualizer_3d import ContextBox, load_peak_snapshot, render_isosurfaces

    e_fd, _peak = load_peak_snapshot(sim_dir / 'Efield.h5', stride=4)
    e_max = float(e_fd.magnitude.max())
    t_ns = e_fd.time_s * 1e9
    context = [ContextBox(name, bounds, color=color, opacity=opacity,
                          wireframe=wire)
               for name, bounds, color, opacity, wire in _MSL_CONTEXT_BOXES]

    tmp = outdir / '_turntable_tmp'
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    for i in range(n_frames):
        # sinusoidal ping-pong sweep: loops seamlessly, stays frontal
        az = center_az + sweep_az * np.sin(2 * np.pi * i / n_frames)
        render_isosurfaces(
            e_fd, tmp / f'f{i:03d}.png', context=context, zoom=1.15,
            boundary_mask_cells=2, levels=(0.10 * e_max, 0.28 * e_max),
            size=size, camera_azimuth=az, camera_elevation=elevation,
            title=f'Microstrip E-field isosurfaces — sweep '
                  f'(t = {t_ns:.2f} ns)',
            unit='V/m')
        print(f'[showcase] sweep frame {i + 1}/{n_frames} (az {az:.0f}°)',
              flush=True)

    imgs = [Image.open(fp).convert('RGB')
            for fp in sorted(tmp.glob('f*.png'))]
    pal = [im.convert('P', palette=Image.ADAPTIVE, colors=128) for im in imgs]
    out = outdir / 'fig14_em3d_turntable.gif'
    pal[0].save(out, save_all=True, append_images=pal[1:],
                duration=int(1000 / fps), loop=0)
    shutil.rmtree(tmp)
    print(f'[showcase] wrote {out} ({out.stat().st_size / 1024:.0f} kB, '
          f'{len(pal)} frames)')
    return out


# ---------------------------------------------------------------------------
#  fig15 — S-parameter 3-D waterfall
# ---------------------------------------------------------------------------
def fig_sparam_waterfall(s2p_path: Path, outdir: Path) -> Path:
    from simsuite.si.s_param import SParamAnalyzer

    an = SParamAnalyzer()
    an.load_touchstone(str(s2p_path))
    f_ghz = an.freqs_ghz
    s11_db = an.s_db(0, 0)

    n_bands = 10
    bounds = np.linspace(0, len(f_ghz), n_bands + 1).astype(int)
    z_off = 3.2  # dB of vertical separation per band
    fig = plt.figure(figsize=(9.5, 6.0))
    ax = fig.add_subplot(projection='3d')
    cmap = plt.get_cmap('plasma')
    norm = plt.Normalize(0, n_bands - 1)
    for b in range(n_bands):
        i0, i1 = bounds[b], bounds[b + 1]
        xs = f_ghz[i0:i1]
        zs = s11_db[i0:i1] + b * z_off
        ys = np.full_like(xs, b * z_off)
        ax.plot(xs, ys, zs, color=cmap(norm(b)), lw=2.2)
    ax.set_xlabel('frequency [GHz]', labelpad=8)
    ax.set_zlabel('|S11| [dB]', labelpad=12)
    ax.set_title('Return loss — 3-D waterfall (MSL through-line, '
                 f'{f_ghz[-1]:.1f} GHz sweep)', fontsize=12, pad=14)
    ax.view_init(elev=22, azim=-58)
    ax.tick_params(labelsize=8)
    tick_bands = (0, 3, 6, 9)
    ax.set_yticks([b * z_off for b in tick_bands])
    ax.set_yticklabels([str(b) for b in tick_bands], fontsize=8)
    for name in ('w_xaxis', 'w_yaxis', 'w_zaxis'):
        with contextlib.suppress(AttributeError):
            getattr(ax, name).pane.set_alpha(0.06)
    # annotation: fringing level
    ax.text2D(0.02, 0.92, f'port fringing ≈ {np.median(s11_db):.1f} dB',
              transform=ax.transAxes, fontsize=9, color='0.25')
    return _savefig(fig, outdir / 'fig15_sparam_waterfall.png')


# ---------------------------------------------------------------------------
#  fig16 — TDR impedance + group delay
# ---------------------------------------------------------------------------
def fig_tdr_groupdelay(s2p_path: Path, outdir: Path) -> Path:
    from simsuite.si.s_param import SParamAnalyzer

    an = SParamAnalyzer()
    an.load_touchstone(str(s2p_path))

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))

    # -- left: TDR impedance for two edge rates ---------------------------
    ax = axes[0]
    results = {}
    for t_rise, style, color, label in (
            (0.05, '-', C_ACCENT, '50 ps edge'),
            (0.15, '--', C_WARM, '150 ps edge')):
        r = an.compute_tdr(t_rise_ns=t_rise, z_ref=50.0)
        if r is not None:
            results[t_rise] = r
            ax.plot(r.time_ns, r.impedance_ohms, style, color=color,
                    lw=1.8, label=label)
    ax.axhspan(45, 55, color=C_GREEN, alpha=0.12, zorder=0)
    ax.axhline(50, color=C_GREEN, lw=0.8, alpha=0.5)
    ax.text(0.985, 0.06, '50 Ω ±10 %', transform=ax.transAxes,
            ha='right', fontsize=8.5, color=C_GREEN)
    if results:
        r0 = results[min(results)]
        plateau = np.nanmedian(r0.impedance_ohms[:max(1, len(r0.impedance_ohms) // 8)])
        ax.annotate(f'initial plateau ≈ {plateau:.1f} Ω',
                    xy=(r0.time_ns[len(r0.time_ns) // 4], plateau),
                    xytext=(0.30, 0.60), textcoords='axes fraction',
                    fontsize=9, color='0.25',
                    arrowprops=dict(arrowstyle='->', color='0.4', lw=0.8))
    ax.set_ylabel('impedance [Ω]')
    ax.set_xlabel('time [ns]')
    ax.legend(fontsize=9, frameon=False, loc='lower left')
    _style_ax(ax, 'TDR impedance from S11 (band-limited IFFT)')

    # -- right: group delay from S21 phase ---------------------------------
    ax = axes[1]
    f_hz = an.freqs_hz
    phase_deg = an.s_phase(0, 1)
    phase = np.unwrap(np.deg2rad(phase_deg))
    omega = 2 * np.pi * f_hz
    # group delay  τg = −dφ/dω  (central differences on the sweep grid)
    tau = -np.gradient(phase, omega) * 1e12  # ps
    valid = np.isfinite(tau) & (f_hz > 0)
    ax.plot(f_hz[valid] / 1e9, tau[valid], color=C_ACCENT, lw=1.8)
    tau_med = float(np.median(tau[valid]))
    ax.margins(x=0.02, y=0.18)
    ax.axhline(tau_med, color='0.5', lw=0.8, ls=':')
    ax.text(0.985, 0.9, f'median τ_g ≈ {tau_med:.1f} ps',
            transform=ax.transAxes, ha='right', fontsize=9, color='0.25')
    ax.set_xlabel('frequency [GHz]')
    ax.set_ylabel('group delay [ps]')
    _style_ax(ax, 'Group delay from S21 phase')

    fig.suptitle('MSL through-line — time and frequency domain',
                 fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _savefig(fig, outdir / 'fig16_tdr_groupdelay.png')


# ---------------------------------------------------------------------------
#  fig17 — crosstalk NEXT/FEXT vs frequency (H-J + Simonovich model)
# ---------------------------------------------------------------------------
def fig_crosstalk(outdir: Path) -> Path:
    from simsuite.si.crosstalk import CrosstalkAnalyzer

    # FR-4-ish coupled microstrip pair matching the demo stackup.
    geo = dict(width_mm=0.25, spacing_mm=0.35, height_mm=0.8,
               length_mm=25.0)
    freqs = np.logspace(np.log10(0.1e9), np.log10(10e9), 80)
    an = CrosstalkAnalyzer()
    next_db, fext_db = [], []
    for f in freqs:
        r = an.analyze_coupled_microstrip(freq_hz=float(f), **geo)
        next_db.append(r.next_db)
        fext_db.append(r.fext_db)
    next_db = np.array(next_db)
    fext_db = np.array(fext_db)

    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    ax.semilogx(freqs / 1e9, next_db, color=C_RED, lw=2.0,
                label='NEXT (near end)')
    ax.semilogx(freqs / 1e9, fext_db, color=C_ACCENT, lw=2.0,
                label='FEXT (far end)')
    # crossing point
    above = np.where(fext_db > next_db)[0]
    if above.size:
        i = above[0]
        ax.plot(freqs[i] / 1e9, fext_db[i], 'o', color='k', ms=5, zorder=5)
        ax.annotate(f'FEXT dominates above\n≈ {freqs[i] / 1e9:.1f} GHz',
                    xy=(freqs[i] / 1e9, fext_db[i]),
                    xytext=(freqs[i] / 1e9 * 0.25, fext_db[i] - 4),
                    fontsize=9, color='0.25',
                    arrowprops=dict(arrowstyle='->', color='0.4', lw=0.8))
    ax.set_xlabel('frequency [GHz]  (assumed edge TR ≈ 0.35/f, Va = 1 V step)')
    ax.set_ylabel('coupling [dB]')
    ax.legend(fontsize=9.5, frameon=False)
    ax.set_ylim(bottom=min(next_db.min(), fext_db.min()) - 3,
                top=max(next_db.max(), fext_db.max()) + 3)
    _style_ax(ax, 'Coupled-microstrip crosstalk (H-J impedances, '
                  'Simonovich NEXT/FEXT)')
    ax.text(0.02, 0.92,
            f"W = {geo['width_mm']} mm · S = {geo['spacing_mm']} mm · "
            f"H = {geo['height_mm']} mm · L = {geo['length_mm']} mm (FR-4)\n"
            "NEXT rises with edge rate, then saturates at Lsat; "
            "FEXT grows ∝ length/TR",
            transform=ax.transAxes, fontsize=8.5, color='0.35', va='top')
    return _savefig(fig, outdir / 'fig17_crosstalk.png')


# ---------------------------------------------------------------------------
#  fig18 — PDB current-flow streamlines on the Vout bus
# ---------------------------------------------------------------------------
def fig_pdn_streamlines(board_path: Path, outdir: Path,
                        cell: float = 0.5) -> Path:
    sys.path.insert(0, str(REPO / 'scripts'))
    import demo_pdb_power_delivery as demo

    board = demo.pcbnew.LoadBoard(str(board_path))
    bridge = demo.PcbNewBridge(board, board_path)
    extractor = demo.NetExtractor(bridge)
    rail = next(r for r in demo.RAILS if r['net'] == 'Vout')
    v_nom = rail['v_nom']

    sources_xy = [demo.resolve_pad(bridge, r, p) for r, p in rail['sources']]
    loads_xy = [(x, y, a) for (r, p, a) in rail['loads']
                for (x, y) in [demo.resolve_pad(bridge, r, p)]]

    solver = demo.PISolver(bridge, extractor, cell_size_mm=cell,
                           rasterize='overlap')
    print(f'[showcase] solving Vout ({v_nom} V, {len(loads_xy)} loads)…')
    results = solver.solve(
        'Vout',
        voltage_sources=[(x, y, v_nom) for x, y in sources_xy],
        current_loads=loads_xy,
        voltage=v_nom,
    )
    mesh = solver.mesh
    layer_names = [l.name for l in bridge.copper_layers]
    lid = demo._dominant_layer(results)
    lname = layer_names[lid] if lid < len(layer_names) else f'layer {lid}'
    vg = np.asarray(results.voltage_grid[lid], dtype=float)
    print(f'[showcase] dominant layer: {lname} '
          f'({int(np.isfinite(vg).sum())} cells, '
          f'I_total={results.i_total:.2f} A)')

    # Sheet current density direction from the potential gradient:
    # J = −σ ∇V.  σ is uniform within a layer, so the gradient gives the
    # flow direction; magnitude is rescaled for display only.
    jy, jx = np.gradient(vg, mesh.dy_mm, mesh.dx_mm)  # note: rows=y
    jx, jy = -jx, -jy
    mag = np.hypot(jx, jy)
    copper = np.isfinite(vg)

    drop = (v_nom - vg) * 1e3  # mV
    extent = [mesh.x0, mesh.x0 + mesh.nx * mesh.dx_mm,
              mesh.y0, mesh.y0 + mesh.ny * mesh.dy_mm]

    fig, ax = plt.subplots(figsize=(10.5, 6.8))
    im = ax.imshow(drop.T, origin='lower', extent=extent, aspect='equal',
                   cmap='inferno',
                   vmin=0, vmax=np.nanpercentile(drop, 99.9))
    cbar = fig.colorbar(im, ax=ax, shrink=0.9)
    cbar.set_label('IR drop [mV]')

    # copper outline
    xs1d = mesh.x0 + (np.arange(mesh.nx) + 0.5) * mesh.dx_mm
    ys1d = mesh.y0 + (np.arange(mesh.ny) + 0.5) * mesh.dy_mm
    ax.contour(xs1d, ys1d, copper.astype(float).T, levels=[0.5],
               colors='black', linewidths=0.9)

    # flow arrows: length ∝ sqrt(|J|), subsampled for clarity
    step = max(3, int(1.6 / mesh.dx_mm))
    sl = (slice(None, None, step), slice(None, None, step))
    X = xs1d[::step]
    Y = ys1d[::step]
    u = jx[sl].T
    v = jy[sl].T
    m = mag[sl].T
    ok = copper[sl].T & np.isfinite(m) & (m > 0)
    m_safe = np.where(ok, m, 1.0)
    scale = (2.5 * np.sqrt(m_safe / np.nanmax(m[ok]))
             if ok.any() else np.zeros_like(m))
    uu = np.where(ok, u / m_safe * scale, np.nan)
    vv = np.where(ok, v / m_safe * scale, np.nan)
    ax.quiver(X[None, :] + 0 * Y[:, None], Y[:, None] + 0 * X[None, :],
              uu, vv, color='#7DF9FF', edgecolors='black', linewidths=0.5,
              angles='xy', scale_units='xy', scale=1, alpha=0.95)

    demo._mark_bc(ax, sources_xy, loads_xy)
    ax.set_xlabel('x [mm]')
    ax.set_ylabel('y [mm]')
    ax.set_title(f'Vout bus current flow — {lname} dominant layer '
                 f'({v_nom:.0f} V, {sum(load[2] for load in loads_xy):.2f} A)',
                 fontsize=12)
    ax.text(0.5, 0.005,
            'arrow direction = J = −σ∇V · length ∝ √|J| · '
            '★ source · ● loads',
            transform=fig.transFigure, ha='center', fontsize=9,
            color='0.3')
    fig.tight_layout(rect=(0, 0.035, 1, 0.96))
    return _savefig(fig, outdir / 'fig18_pdn_streamlines.png')


# ---------------------------------------------------------------------------
#  fig19 — eye diagram: NRZ PRBS convolved with the measured S21
# ---------------------------------------------------------------------------
def fig_eye(s2p_path: Path, outdir: Path, n_bits: int = 500,
            seed: int = 42) -> Path:
    """Two bitrates on the same channel: open eye vs band-limited eye.

    The 1 MHz–1 GHz VNA sweep implies ~1 ns impulse granularity, so a
    multi-Gbps NRZ eye cannot open — the figure reports that honestly.
    Metrics are measured from the overlay by ``compute_eye``, never
    assumed; ``seed`` is fixed so the figure is reproducible.
    """
    from simsuite.si.s_param import SParamAnalyzer

    an = SParamAnalyzer()
    an.load_touchstone(str(s2p_path))

    panels = (
        (0.5, C_ACCENT, '500 Mbps NRZ — wide open'),
        (2.0, C_WARM, '2 Gbps NRZ — limited by the 1 GHz sweep'),
    )
    eyes = []
    for br, _color, _ptitle in panels:
        eye = an.compute_eye(bitrate_gbps=br, n_bits=n_bits,
                             amplitude_v=1.0, samples_per_ui=128,
                             seed=seed)
        if eye is None:
            raise RuntimeError(f'compute_eye failed at {br} Gbps')
        eyes.append(eye)

    # Shared symmetric limits so the two panels stay comparable.
    vmax = max(float(np.nanmax(np.abs(e.voltage))) for e in eyes)
    ylim = 1.12 * vmax

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for ax, (br, color, ptitle), eye in zip(axes, panels, eyes,
                                            strict=True):
        ui_ns = 1.0 / br
        ax.plot(eye.time_ns, eye.voltage, color=color, lw=0.4, alpha=0.30)
        ax.axhline(0.0, color='0.6', lw=0.7, ls=':')
        ax.set_xlim(0.0, ui_ns)
        ax.set_ylim(-ylim, ylim)
        ax.text(0.985, 0.05,
                f'H(P5–P95) {eye.eye_height_v:.2f} V · '
                f'H(3σ) {eye.eye_height_3sigma_v:.2f} V · '
                f'H@{eye.ber:.0e} {eye.eye_height_ber_v:.2f} V\n'
                f'W(50%) {eye.eye_width_ns * 1e3:.0f} ps '
                f'({eye.eye_width_ns / ui_ns * 100:.0f} % UI) · '
                f'crossing jitter {eye.jitter_rms_ps:.1f} ps RMS',
                transform=ax.transAxes, ha='right', fontsize=8.5,
                color='0.3',
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='none',
                          pad=1.5))
        ax.set_xlabel('time within UI [ns]')
        ax.set_ylabel('voltage [V]')
        _style_ax(ax, ptitle)

    fig.suptitle('Eye diagram — seeded NRZ PRBS convolved with the measured '
                 'S21 (4 mm microstrip, 1 MHz–1 GHz sweep)', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return _savefig(fig, outdir / 'fig19_eye_diagram.png')


# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--figs', default='all',
                    help='comma list: gif,gifcand,fdtdmovie,waterfall,tdr,'
                         'crosstalk,pdn,eye,all')
    ap.add_argument('--outdir', type=Path, default=REPO / 'validation_images')
    ap.add_argument('--sim-dir', type=Path, default=DEFAULT_SIM)
    ap.add_argument('--h5', type=Path, default=DEFAULT_H5)
    ap.add_argument('--s2p', type=Path, default=DEFAULT_S2P)
    ap.add_argument('--board', type=Path, default=DEFAULT_BOARD)
    ap.add_argument('--gif-stride', type=int, default=3)
    ap.add_argument('--gif-plane', default='auto', choices=['auto', 'vert'])
    args = ap.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    want = set(args.figs.split(','))
    all_figs = {'gif', 'gifcand', 'fdtdmovie', 'waterfall', 'tdr',
                'crosstalk', 'pdn', 'eye'}
    if 'all' in want:
        want = all_figs - {'gifcand', 'fdtdmovie'}

    if 'gifcand' in want:
        fig_gif_candidates(args.h5, args.outdir)
    if 'gif' in want:
        fig_turntable_gif(args.sim_dir, args.outdir)
    if 'fdtdmovie' in want:
        fig_fdtd_gif(args.h5, args.outdir, stride=args.gif_stride,
                     plane=args.gif_plane)
    if 'waterfall' in want:
        fig_sparam_waterfall(args.s2p, args.outdir)
    if 'tdr' in want:
        fig_tdr_groupdelay(args.s2p, args.outdir)
    if 'crosstalk' in want:
        fig_crosstalk(args.outdir)
    if 'pdn' in want:
        fig_pdn_streamlines(args.board, args.outdir)
    if 'eye' in want:
        fig_eye(args.s2p, args.outdir)
    return 0


if __name__ == '__main__':
    sys.exit(main())
