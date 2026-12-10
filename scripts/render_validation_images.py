#!/usr/bin/env python3
"""Render validation images for the SimSuite PI/thermal solvers.

Generates four figures that pair simulation output with analytical
expectations:

  1. 1D bar IR drop      — V/J/P heatmaps + centerline profile vs. analytic
  2. 2D pour fields      — V, |J| (log), P density (log), source/ground marks
  3. Coupled thermal bar — T vs V heatmaps, Picard history, current reduction
  4. Multi-layer thermal — per-layer mean temps (inner hotter), layer-0 map

Run from the repo root:
    .venv/bin/python scripts/render_validation_images.py [output_dir]

Outputs PNGs (150 dpi) plus a printed numeric validation summary.
"""
import os
import sys

import numpy as np

sys.path.insert(0, '.')

import matplotlib

matplotlib.use('Agg')
import matplotlib.colors
import matplotlib.pyplot as plt
from shapely.geometry import box

from simsuite.core.board import LayerInfo
from simsuite.pi.net_extractor import NetCopperLayer, NetExtraction
from simsuite.pi.solver import PISolver
from simsuite.pi.thermal import PIThermalSolver

COPPER_SIGMA = 5.8e7
COPPER_T = 35e-6


# ─────────────────────────────────────────────────────────────────────────────
#  Fixtures (same mock pattern as tests/ and scripts/verify_solver.py)
# ─────────────────────────────────────────────────────────────────────────────

class MockBoard:
    def __init__(self, bounds=(0, 0, 10, 10), n_layers=1):
        self._layers = [LayerInfo(f"L{i}", i, 0.035, True) for i in range(n_layers)]
        self._bounds = bounds

    @property
    def stackup(self):
        return self._layers

    @property
    def copper_layers(self):
        return self._layers

    def board_bounds_mm(self):
        return self._bounds


def _extraction(poly, net_name, thickness=0.035, lid=3, vias=None, pads=None):
    pads = pads or []
    return NetExtraction(
        net_name=net_name,
        layers=[NetCopperLayer(layer_id=lid, name="F.Cu",
                               thickness_mm=thickness, copper_polygon=poly)],
        pad_positions_mm=pads,
        n_pads=len(pads),
        vias=vias or [],
    )


class FakeExtractor:
    def __init__(self, ext):
        self._ext = ext

    def extract(self, name):
        return self._ext

    def find_copper_for_pad(self, net, x, y):
        return self._ext.layers[0].layer_id


# ─────────────────────────────────────────────────────────────────────────────
#  Plot helpers
# ─────────────────────────────────────────────────────────────────────────────

def _imshow(ax, grid, mesh, title, cmap='viridis', log=False, label=''):
    """Display an (nx, ny) grid in board coordinates (x right, y up)."""
    g = np.asarray(grid, dtype=float).T  # rows -> y, cols -> x
    extent = [mesh.x0, mesh.x0 + mesh.nx * mesh.dx_mm,
              mesh.y0, mesh.y0 + mesh.ny * mesh.dy_mm]
    if log:
        g = np.where(g > 0, g, np.nan)
        im = ax.imshow(g, origin='lower', extent=extent, aspect='equal',
                       cmap=cmap, norm=matplotlib.colors.LogNorm())
    else:
        im = ax.imshow(g, origin='lower', extent=extent, aspect='equal', cmap=cmap)
    cb = plt.colorbar(im, ax=ax)
    if label:
        cb.set_label(label)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel('x [mm]')
    ax.set_ylabel('y [mm]')
    return im


def _mark(ax, pts, style='^', color='lime'):
    for (x, y, lab) in pts:
        ax.plot(x, y, style, color=color, markersize=9, markeredgecolor='k')
        ax.annotate(lab, (x, y), textcoords='offset points', xytext=(6, 6),
                    color='k', fontsize=9, fontweight='bold')


def _summary(name, lines):
    print(f"\n  [{name}]")
    for ln in lines:
        print(f"    {ln}")


# ─────────────────────────────────────────────────────────────────────────────
#  Figure 1: 1D bar IR drop vs analytical
# ─────────────────────────────────────────────────────────────────────────────

def fig1_bar(outdir):
    poly = box(0, 0, 10, 2)
    ext = _extraction(poly, "BAR", pads=[(0.5, 1, "SRC"), (9.5, 1, "GND")])
    board = MockBoard((0, 0, 10, 2))
    solver = PISolver(board, FakeExtractor(ext), cell_size_mm=0.2)
    r = solver.solve("BAR", voltage_sources=[(0.5, 1, 1.0)], ground_nodes=[(9.5, 1)])
    mesh = solver.mesh

    # Analytic references:
    #  - nominal 1-D formula over the full 10 mm length
    #  - effective-geometry formula from the actual copper extent on the
    #    mesh (boundary-inclusive mask since the masking.py fix, so the
    #    extent matches the drawn pour, ~10 mm)
    I_nom = 1.0 / (10e-3 / (COPPER_SIGMA * COPPER_T * 2e-3))
    I_span = 1.0 / (9e-3 / (COPPER_SIGMA * COPPER_T * 2e-3))  # contacts at 0.5/9.5
    grid = mesh.get_grid(3)
    rows, cols = np.where(grid > 0)
    ext_x = (rows.max() - rows.min() + 1) * mesh.dx_mm * 1e-3
    ext_y = (cols.max() - cols.min() + 1) * mesh.dy_mm * 1e-3
    L_eff, W_eff = max(ext_x, ext_y), min(ext_x, ext_y)
    I_eff = 1.0 / (L_eff / (COPPER_SIGMA * COPPER_T * W_eff))

    # KCL / energy checks
    dx, dy = mesh.dx_mm * 1e-3, mesh.dy_mm * 1e-3
    p_total = float(np.nansum(r.power_dissipation[3]) * dx * dy)
    v_i = abs(1.0 * r.source_currents[0])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    _imshow(axes[0], r.voltage_grid[3], mesh, 'Voltage [V]', cmap='viridis', label='V [V]')
    _mark(axes[0], [(0.5, 1, 'SRC 1V'), (9.5, 1, 'GND')])
    _imshow(axes[1], r.current_density[3], mesh, 'Sheet current density |J| [A/m]',
            cmap='inferno', log=True, label='|J| [A/m]')
    _mark(axes[1], [(0.5, 1, 'SRC'), (9.5, 1, 'GND')])
    _imshow(axes[2], r.power_dissipation[3], mesh, 'Power density [W/m²]',
            cmap='hot', log=True, label='P [W/m²]')

    # Centerline profile vs analytic (separate figure for legibility)
    fig2, ax = plt.subplots(figsize=(7, 4.2))
    jj = int((1.0 - mesh.y0) / mesh.dy_mm)
    xs = mesh.x0 + np.arange(mesh.nx) * mesh.dx_mm
    prof = r.voltage_grid[3][:, jj]
    xa = np.linspace(0.5, 9.5, 100)
    ax.plot(xs, prof, 'b.-', lw=1, ms=3, label='Simulated V(x) @ y=1mm')
    ax.plot(xa, (9.5 - xa) / 9.0, 'r--', lw=1.5,
            label='Analytic 1-D over contact span (9 mm)')
    ax.set_xlabel('x [mm]')
    ax.set_ylabel('V [V]')
    ax.set_title('1D bar centerline: simulation vs analytic', fontsize=11)
    # metrics line as a small suptitle: the long 2-line title overflowed the
    # 7" figure and clipped at both edges (README figure review)
    fig2.suptitle(f'I_sim={r.i_total:.1f} A | nominal analytic={I_nom:.1f} A '
                  f'({r.i_total / I_nom:.3f}) | eff-geometry analytic='
                  f'{I_eff:.1f} A ({r.i_total / I_eff:.3f})',
                  fontsize=7.5, y=0.995)
    ax.legend()
    ax.grid(alpha=0.3)

    fig.suptitle('Scenario 1 — 10×2 mm copper bar, 1 oz Cu, 1 V, cell 0.2 mm | '
                 f'I={r.i_total:.1f} A, KCL={r.kcl_error:.1e} A, '
                 f'ΣP·A/V·I={p_total / v_i:.6f}', fontsize=11)
    fig.tight_layout()
    f1 = os.path.join(outdir, 'fig1_bar_irdrop.png')
    fig.savefig(f1, dpi=150)
    plt.close(fig)
    fig2.tight_layout(rect=(0, 0, 1, 0.92))
    f2 = os.path.join(outdir, 'fig1_bar_profile.png')
    fig2.savefig(f2, dpi=150, bbox_inches='tight')
    plt.close(fig2)

    _summary('1D bar', [
        f'I_supply      = {r.i_total:.2f} A',
        f'  vs nominal 1-D analytic (L=10 mm): {I_nom:.1f} A '
        f'-> ratio {r.i_total / I_nom:.4f}',
        f'  vs 1-D analytic over contact span (L=9 mm): {I_span:.1f} A '
        f'-> ratio {r.i_total / I_span:.4f}',
        f'  vs eff-geometry analytic (L_eff={L_eff * 1e3:.1f} mm, verify_solver '
        f'convention): {I_eff:.1f} A -> ratio {r.i_total / I_eff:.4f}',
        '  (deficit vs ideal 1-D = contact/spreading resistance at point '
        'terminals — expected)',
        f'KCL residual  = {r.kcl_error:.2e} A',
        f'V range       = [{r.v_min:.6f}, {r.v_max:.6f}] V (imposed exact)',
        f'Energy: ΣP·A  = {p_total:.1f} W  vs  V·I = {v_i:.1f} W  '
        f'(rel err {abs(p_total - v_i) / v_i:.2e})',
    ])
    return [f1, f2]


# ─────────────────────────────────────────────────────────────────────────────
#  Figure 2: 2D pour fields
# ─────────────────────────────────────────────────────────────────────────────

def fig2_pour(outdir):
    poly = box(0, 0, 10, 10)
    ext = _extraction(poly, "PLANE", pads=[(5, 5, "SRC"), (9, 9, "GND")])
    board = MockBoard((0, 0, 10, 10))
    # cell 0.5 matches verify_solver.py's 2D plane test (I ≈ 1319 A there)
    solver = PISolver(board, FakeExtractor(ext), cell_size_mm=0.5)
    r = solver.solve("PLANE", voltage_sources=[(5, 5, 1.0)], ground_nodes=[(9, 9)])
    mesh = solver.mesh

    dx, dy = mesh.dx_mm * 1e-3, mesh.dy_mm * 1e-3
    p_total = float(np.nansum(r.power_dissipation[3]) * dx * dy)
    v_i = abs(1.0 * r.source_currents[0])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    _imshow(axes[0], r.voltage_grid[3], mesh, 'Voltage [V]', cmap='viridis', label='V [V]')
    _mark(axes[0], [(5, 5, 'SRC 1V'), (9, 9, 'GND')])
    _imshow(axes[1], r.current_density[3], mesh, 'Sheet |J| [A/m] (log)',
            cmap='inferno', log=True, label='|J| [A/m]')
    _mark(axes[1], [(5, 5, 'SRC'), (9, 9, 'GND')])
    _imshow(axes[2], r.power_dissipation[3], mesh, 'Power density [W/m²] (log)',
            cmap='hot', log=True, label='P [W/m²]')
    fig.suptitle('Scenario 2 — 10×10 mm pour, 1 oz Cu, 1 V src@center, gnd@corner, '
                 f'cell 0.5 mm | I={r.i_total:.1f} A, KCL={r.kcl_error:.1e} A, '
                 f'ΣP·A/V·I={p_total / v_i:.4f}', fontsize=11)
    fig.tight_layout()
    f = os.path.join(outdir, 'fig2_pour_fields.png')
    fig.savefig(f, dpi=150)
    plt.close(fig)

    _summary('2D pour', [
        f'I_supply      = {r.i_total:.2f} A',
        f'KCL residual  = {r.kcl_error:.2e} A',
        f'Energy: ΣP·A  = {p_total:.1f} W  vs  V·I = {v_i:.1f} W  '
        f'(rel err {abs(p_total - v_i) / v_i:.2e})',
    ])
    return [f]


# ─────────────────────────────────────────────────────────────────────────────
#  Figure 3: coupled electro-thermal bar
# ─────────────────────────────────────────────────────────────────────────────

def fig3_thermal_bar(outdir):
    poly = box(0, 0, 10, 2)
    ext = _extraction(poly, "BAR_T", pads=[(0.5, 1, "SRC"), (9.5, 1, "GND")])
    board = MockBoard((0, 0, 10, 2))
    volts = 0.005  # 5 mV — sane thermal regime (~2 A, ~10 mW, ΔT ≈ 25 °C)

    iso = PISolver(board, FakeExtractor(ext), cell_size_mm=0.2)
    iso_r = iso.solve("BAR_T", voltage_sources=[(0.5, 1, volts)], ground_nodes=[(9.5, 1)])

    ts = PIThermalSolver(board, FakeExtractor(ext), ambient_c=25.0, h_convection=10.0)
    tr = ts.solve_coupled("BAR_T", voltage_sources=[(0.5, 1, volts)],
                          ground_nodes=[(9.5, 1)], cell_size_mm=0.2,
                          max_iter=10, tol_c=0.1)
    mesh = iso.mesh
    tg = tr.temperature_grid[3]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    _imshow(axes[0], tg, mesh, f'Temperature [°C]  (T_max={tr.t_max:.1f})',
            cmap='inferno', label='T [°C]')
    _mark(axes[0], [(0.5, 1, 'SRC'), (9.5, 1, 'GND')])
    _imshow(axes[1], tr.pi_results.voltage_grid[3], mesh, 'Voltage [mV]',
            cmap='viridis', label='V [mV]')
    ax2 = axes[2]
    hist = [d for d in tr.convergence_history if d != float('inf')]
    ax2.semilogy(range(1, len(hist) + 1), hist, 'o-')
    ax2.axhline(0.1, color='r', ls='--', lw=1, label='tol = 0.1 °C')
    ax2.set_xlabel('Picard iteration')
    ax2.set_ylabel('max |ΔT| [°C]')
    ax2.set_title('Thermal convergence')
    ax2.legend()
    ax2.grid(alpha=0.3, which='both')

    red = (iso_r.i_total - tr.pi_results.i_total) / iso_r.i_total
    fig.suptitle(f'Scenario 3 — electro-thermal bar, 5 mV, h=10 W/m²K | '
                 f'I: {iso_r.i_total:.2f} → {tr.pi_results.i_total:.2f} A '
                 f'({red:.1%} reduction), ΔT_max={tr.delta_t_max:.1f} °C, '
                 f'converged={tr.converged} in {tr.n_iterations} iters', fontsize=11)
    fig.tight_layout()
    f = os.path.join(outdir, 'fig3_thermal_bar.png')
    fig.savefig(f, dpi=150)
    plt.close(fig)

    _summary('Thermal bar', [
        f'I iso/coupled  = {iso_r.i_total:.3f} / {tr.pi_results.i_total:.3f} A '
        f'({red:.2%} reduction)',
        f'T_max          = {tr.t_max:.2f} °C (rise {tr.delta_t_max:.2f} °C, '
        f'clamp would be 525)',
        f'Picard         = {tr.n_iterations} iterations, hist={[f"{h:.3f}" for h in hist]}',
    ])
    return [f]


# ─────────────────────────────────────────────────────────────────────────────
#  Figure 4: multi-layer thermal coupling
# ─────────────────────────────────────────────────────────────────────────────

def _ml_stackup(n_layers, spacing_mm=0.2):
    """Interleaved copper/dielectric stackup — same pattern as
    tests/test_thermal_coupling.py::_make_stackup."""
    stack = []
    for i in range(n_layers):
        stack.append(LayerInfo(name=f"L{i}", id=i, thickness_mm=0.035,
                               is_copper=True))
        if i < n_layers - 1:
            stack.append(LayerInfo(name=f"dielectric_{i}", id=100 + i,
                                   thickness_mm=spacing_mm, is_copper=False))
    return stack


class MockBoardML:
    """Multi-layer mock matching tests/test_thermal_coupling.py's pattern:
    copper_layers is FILTERED to is_copper, plus the empty board props."""

    def __init__(self, n_layers=6, spacing_mm=0.2, bounds=(0, 0, 50, 50)):
        self._stackup = _ml_stackup(n_layers, spacing_mm)
        self._bounds = bounds

    @property
    def stackup(self):
        return self._stackup

    @property
    def copper_layers(self):
        return [l for l in self._stackup if l.is_copper]

    @property
    def tracks(self):
        return []

    @property
    def vias(self):
        return []

    @property
    def zones(self):
        return []

    @property
    def nets(self):
        return []

    def board_bounds_mm(self):
        return self._bounds


def fig4_multilayer(outdir):
    n_layers = 6
    board = MockBoardML(n_layers)
    layers = [NetCopperLayer(layer_id=i, name=f"L{i}", thickness_mm=0.035,
                             copper_polygon=box(0, 0, 50, 50))
              for i in range(n_layers)]
    ext = NetExtraction(
        net_name="ML", layers=layers,
        pad_positions_mm=[(20, 20, "1"), (30, 30, "2")], n_pads=2,
        # Through-hole vias AT the pads (real component pattern: current
        # enters L0 and shares with inner layers) plus one centre via.
        # A single lone via is a DC dead end — a subtree attached at one
        # node carries no steady-state current — so pad vias are what make
        # the multi-layer power sharing physical.
        vias=[{'x_mm': 20, 'y_mm': 20, 'diameter_mm': 0.6,
               'layers': list(range(n_layers))},
              {'x_mm': 30, 'y_mm': 30, 'diameter_mm': 0.6,
               'layers': list(range(n_layers))},
              {'x_mm': 25, 'y_mm': 25, 'diameter_mm': 0.6,
               'layers': list(range(n_layers))}],
    )
    volts = 0.02  # 20 mV — realistic power-plane IR-drop scale; pad vias
    # parallel the 6 layers so I is large, keeping ΔT in a sane demo range
    # (T_max ≈ 50 °C, no clamp) per the 20 mV probe run.

    ts = PIThermalSolver(board, FakeExtractor(ext), ambient_c=25.0, h_convection=10.0)
    tr = ts.solve_coupled("ML", voltage_sources=[(20, 20, volts)],
                          ground_nodes=[(30, 30)], cell_size_mm=5.0,
                          max_iter=8, tol_c=0.1)
    mesh = tr._solver.mesh
    pir = tr.pi_results
    assert pir is not None, "coupled solve must carry PI results"

    means, mins, maxs = [], [], []
    for l in range(n_layers):
        v = tr.temperature_grid[l][~np.isnan(tr.temperature_grid[l])]
        means.append(float(v.mean()))
        mins.append(float(v.min()))
        maxs.append(float(v.max()))
    inner_outer = (means[2] + means[3]) / 2 - (means[0] + means[5]) / 2
    asym = means[0] - means[5]  # ~0 if the stackup BCs are top/bottom symmetric

    # Per-layer dissipated power and the full energy budget. Note: both BCs
    # resolve onto the FIRST layer containing the point (layer 0 — the
    # extraction carries no pad-layer info), so L0 dominates the heating and
    # the centre via shares current with the inner layers. Sheet power
    # ΣP undercounts V·I by the power dissipated in the via links themselves
    # (g·ΔV² in the barrels), which the thermal model does not attribute to
    # any cell — a documented modelling limitation, not a solver error.
    dx_ml, dy_ml = mesh.dx_mm * 1e-3, mesh.dy_mm * 1e-3
    p_layer = [float(np.nansum(pir.power_dissipation[l]) * dx_ml * dy_ml)
               for l in range(n_layers)]
    p_sheet = sum(p_layer)
    v_i_ml = abs(volts * pir.i_total)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    ax0 = axes[0]
    ax0.plot(range(n_layers), means, 'o-', color='crimson', label='mean')
    ax0.plot(range(n_layers), mins, 'o--', color='steelblue', ms=4, label='min')
    ax0.plot(range(n_layers), maxs, 's--', color='darkorange', ms=4, label='max')
    ax0.set_xticks(range(n_layers))
    ax0.set_xlabel('layer index (0 = top, 5 = bottom)')
    ax0.set_ylabel('T [°C]')
    ax0.set_title('Per-layer temperature statistics\n(convection only from the '
                  'two outer surfaces)')
    ax0.grid(alpha=0.3)
    ax0.legend(fontsize=9)
    ax0.annotate(f'inner−outer = {inner_outer:+.2f} °C\nT(0)−T(5) = {asym:+.2f} °C',
                 xy=(0.98, 0.05), xycoords='axes fraction', ha='right', fontsize=10)
    pw_txt = 'per-layer P [mW]: ' + ', '.join(f'L{l}:{p * 1e3:.0f}'
                                              for l, p in enumerate(p_layer))
    ax0.text(0.02, 0.95, pw_txt, transform=ax0.transAxes, va='top', fontsize=8.5,
             bbox=dict(boxstyle='round', fc='w', alpha=0.7))

    _imshow(axes[1], tr.temperature_grid[0], mesh,
            f'Temperature, layer 0 [°C]  (T_max={tr.t_max:.1f} °C)',
            cmap='inferno', label='T [°C]')
    _mark(axes[1], [(20, 20, 'SRC'), (30, 30, 'GND'), (25, 25, 'via')],
          style='o', color='cyan')

    fig.suptitle(f'Scenario 4 — 6-layer 50×50 mm coupled thermal, {volts * 1e3:.0f} mV, h=10 | '
                 f'I={pir.i_total:.1f} A, converged={tr.converged} '
                 f'in {tr.n_iterations} iters', fontsize=11)
    fig.tight_layout()
    f = os.path.join(outdir, 'fig4_multilayer_thermal.png')
    fig.savefig(f, dpi=150)
    plt.close(fig)

    _summary('Multi-layer thermal', [
        f'Layer T(mean)  = {[f"{m:.1f}" for m in means]} °C',
        f'Layer T(min)   = {[f"{m:.1f}" for m in mins]} °C',
        f'Layer T(max)   = {[f"{m:.1f}" for m in maxs]} °C',
        f'Layer P        = {[f"{p * 1e3:.0f}" for p in p_layer]} mW '
        f'(Σ sheet {p_sheet:.2f} W)',
        f'Energy         = V·I {v_i_ml:.2f} W vs ΣP_sheet {p_sheet:.2f} W '
        f'(gap {v_i_ml - p_sheet:.2f} W = via-barrel dissipation, not in '
        f'sheet power — documented limitation)',
        f'Inner-outer    = {inner_outer:+.2f} °C (≈0 expected: L0-dominated '
        f'heating gives a quasi-linear through-thickness profile)',
        f'T(0)-T(5)      = {asym:+.2f} °C (>0: heat exits mainly via the top '
        f'surface, L0 is driven)',
        f'T_max          = {tr.t_max:.2f} °C, I = {tr.pi_results.i_total:.2f} A, '
        f'converged={tr.converged} in {tr.n_iterations} iters',
    ])
    return [f]


# ─────────────────────────────────────────────────────────────────────────────

def main():
    outdir = sys.argv[1] if len(sys.argv) > 1 else 'validation_images'
    os.makedirs(outdir, exist_ok=True)
    print("=" * 65)
    print("  SIMSUITE VALIDATION IMAGE RENDER")
    print("=" * 65)
    made = []
    made += fig1_bar(outdir)
    made += fig2_pour(outdir)
    made += fig3_thermal_bar(outdir)
    made += fig4_multilayer(outdir)
    print(f"\n  Wrote {len(made)} figures to {os.path.abspath(outdir)}")
    for m in made:
        print(f"    {m}")


if __name__ == '__main__':
    main()
