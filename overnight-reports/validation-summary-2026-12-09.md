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
