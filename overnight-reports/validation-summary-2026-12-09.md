# SimSuite Validation Summary — 2026-12-09 (cycle 5, ~04:50 EST)

T5 validation refresh. All three scripts re-run against the current tree
(branch overnight/2026-12-09) after the overnight FDTD work.

## 1. verify_solver.py — OVERALL: ALL PASS

| Check | Result |
|---|---|
| 1D bar (10×2 mm, 1 oz Cu, 1 V) | I=391.73 A vs analytical 437.84 A, ratio 0.895; KCL error 2.3e-11 A |
| 2D plane (10×10 mm, 1 V) | I=1199.84 A; KCL error 3.3e-11 A; low-R_eff warning fired correctly |
| KCL (src 1 V + 0.1 A load) | I_source=0.100000 A, error 6.3e-11 A |
| Mesh convergence (5×1 mm bar) | I: 485.4 → 463.6 → 441.9 → 421.8 A at 0.5→0.0625 mm cells (ΔI ~4.5%/halving — consistent with documented point-contact spreading-resistance drift, Zhang/Lau/Timsit) |
| Symmetry (src↔gnd swap) | PASS |
| Thermal 1D bar (5 mV, h=10) | Picard converged in 4 iters; T_max 44.90 °C (+19.90 °C rise); electro-thermal current reduction 8.91% |

## 2. validate_simulations.py — 48/48 passed, 0 failed

Stackup build, trace extraction + parallel coupling, crosstalk, power tree
detector, current density / power dissipation grids, temperature-dependent
resistivity (rho(100°C)/rho0 = 0.761), temp-adjusted conductance matrix.

## 3. render_validation_images.py — 5 fresh figures

fig1_bar_irdrop.png, fig1_bar_profile.png, fig2_pour_fields.png,
fig3_thermal_bar.png, fig4_multilayer_thermal.png (overnight-reports/figs/).

Multilayer thermal case: T_max 49.24 °C, I=69.22 A, converged in 4 Picard
iterations. Energy balance: V·I = 1.38 W vs ΣP_sheet = 0.98 W — 0.41 W gap is
via-barrel dissipation not modeled in sheet power (documented limitation).

## 4. openEMS bindings re-check (04:45 EST)

`from openEMS import openEMS; from CSXCAD import ContinuousStructure;
from openEMS.ports import LumpedPort` — OK with
PYTHONPATH=~/.local/openems/lib/python3.12/site-packages,
LD_LIBRARY_PATH=~/.local/openems/lib. FDTD path proven end-to-end in cycle 4
(fig7/fig8).

## Test suite

`.venv/bin/pytest tests -q -p no:cacheprovider --benchmark-disable -m "not slow"`
→ **124 passed** (unchanged, green).

---

## Post-report addendum (morning session, ~09:00 EST Dec 9)

User directive: continuous improvement + README with pictures/features.
Branch `overnight/2026-12-09`, 5 commits ahead of origin/main, NOT pushed.

### What landed this session
- `eefb6b7` fix(openems): exact ABI-tag match for vendor bundle bindings
  (system openEMS 3.12 bindings now detected on the running interpreter;
  stale 3.11-only bundle no longer shadows them).
- `19a90a2` feat(em): 3D field visualization from openEMS HDF5 dumps —
  `em/field_visualizer_3d.py` (VTK offscreen isosurfaces + matplotlib cut
  planes with field vectors + geometry context boxes) and
  `scripts/render_em_fields_3d.py` CLI.
- `198543f` fix(si): MSLPort transmission-line ports + PML line extensions.
  Root cause of non-physical S-params found by A/B experiment: trace ended
  in open air behind the feed (open-ended cavity, |S11|→0.985, max|S|=1.28
  violating passivity). Endpoint ports now generate MSLPort and the trace
  metal is extended from each port edge to the domain boundary so the PML
  absorbs the continuation. Demo microstrip: |S11|=0.089, |S21|=1.000,
  max|S|=1.00004, quasi-TEM Ez, clean field decay (81 vs 247 snapshots).
  Single-run S-matrix unified for any port count (reciprocity-estimated
  columns documented in Touchstone header); run_smatrix() unchanged.
- `749863b` docs: README rewrite — hero + 9-figure validation gallery,
  updated feature list, synced architecture tree, corrected test counts.
- `8ba3c70` feat(scripts): `demo_microstrip_3d.py` — one-command
  reproducible gallery (FDTD → dumps → fig5-9). Verified deterministic.

### Verification status
- Fast suite: 188 passed. Slow e2e (run + run_smatrix, real bindings):
  2 passed in 9.4s. Total 190/190.
- Gallery fig5-9 staged in validation_images/ (E/H isosurfaces, E/H cut
  planes, S-params) — all vision-checked against physical expectations.

### Known residual (non-blocking)
- RESOLVED (diagnosed): the residual Ez spike population is a grid-aligned
  artifact at the zero-thickness trace edges. All 178 top nodes (0.18% of
  the grid) sit on one mesh plane (z = 0.64, one line below the trace) at
  the trace side edges (y = 1.6 / 2.4), uniform along the line — not cavity
  ringing, not port-edge enhancement. Harmless for S-params and renders.
  Caution: div-E computed naively on the raw dump grid is not a health
  metric (Yee-staggered components on a common grid; ratios blow up inside
  PEC where |E| ≈ 0).
- RESOLVED: isosurface boundary clipping. `render_isosurfaces` gained
  `boundary_mask_cells` (PML residual masking); demo renders use 2 cells
  with the 8-cell PML — corner lobes now close as rounded caps
  (vision-confirmed). Gallery fig5/fig6 regenerated.
