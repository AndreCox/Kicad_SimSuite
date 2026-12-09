"""
Comprehensive simulation validation suite.
Tests mathematical correctness of all PI/SI/EM modules.
"""
import sys
import numpy as np
from shapely.geometry import box, Polygon

sys.path.insert(0, '.')  # allow running from repo root (matches verify_solver.py)

from simsuite.pi.mesher import PIMesher
from simsuite.pi.solver import PISolver, COPPER_CONDUCTIVITY_SM, COPPER_TEMP_COEFF, COPPER_REF_TEMP
from simsuite.pi.net_extractor import NetExtraction, NetCopperLayer
from simsuite.pi.thermal import PIThermalSolver
from simsuite.si.stackup import build_stackup, DielectricLayer
from simsuite.si.trace_extractor import TraceSegment, _check_parallel_coupling
from simsuite.si.crosstalk import CrosstalkAnalyzer
from simsuite.core.board import BoardData, LayerInfo
from simsuite.pi.power_tree import PowerTreeDetector

# ─── Helpers ───────────────────────────────────────────────────────────────────

class MockBoard:
    def __init__(self):
        self._layers = [LayerInfo("F.Cu", 3, 0.035, True)]
    @property
    def copper_layers(self):
        return self._layers
    def board_bounds_mm(self):
        return (0, 0, 10, 10)
    def get_zone_polygons_for_net(self, name, lid):
        return []
    def get_pads_for_net(self, name):
        return []
    def get_tracks_for_net(self, name):
        return []
    def get_zones_for_net(self, name):
        return []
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


def make_extraction(poly, net_name="TEST", thickness_mm=0.035, pads=None):
    layer = NetCopperLayer(layer_id=3, name="F.Cu", thickness_mm=thickness_mm, copper_polygon=poly)
    if pads is None:
        if poly.is_empty:
            pads = [(0, 0, "P1"), (1, 1, "P2")]
        else:
            cx, cy = poly.centroid.x, poly.centroid.y
            pads = [(cx - 1, cy, "P1"), (cx + 1, cy, "P2")]
    return NetExtraction(net_name=net_name, layers=[layer], pad_positions_mm=pads, n_pads=len(pads))


def make_fake_extractor(extraction):
    class FakeExtractor:
        def extract(self, name):
            return extraction
        def find_copper_for_pad(self, net_name, px_mm, py_mm):
            return extraction.layers[0].layer_id if extraction.layers else None
    return FakeExtractor()


passed = 0
failed = 0

def check(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
        print(f"  OK  {name}")
    else:
        failed += 1
        print(f"  FAIL {name}: {detail}")


class FakeStackupBoard:
    def __init__(self, layers):
        self._layers = layers
    @property
    def stackup(self):
        return self._layers


# ══════════════════════════════════════════════════════════════════════════════
# 1. MESHER VALIDATION
# ══════════════════════════════════════════════════════════════════════════════

print("\n=== 1. MESHER VALIDATION ===")

# 1a. Point-in-polygon: square
print("\n  1a. Point-in-polygon (square):")
square = box(0, 0, 10, 10)
ext = make_extraction(square)
mesher = PIMesher(ext, cell_size_mm=1.0)
mesher.mesh()
grid = mesher.get_grid(3)
n_inside = np.count_nonzero(grid > 0)
actual_area = n_inside * mesher.dx_mm * mesher.dy_mm
# Boundary-inclusive mask (simsuite/pi/masking.py): nodes ON the polygon
# edge are copper, so a 10x10 mm rect on a 1 mm grid carries
# (10/1+1)^2 = 121 nodes -> node-count area 121 mm^2, not 100. (Each edge
# node physically represents ~half a cell; the half-weighted area
# interior + boundary/2 lands within one cell of the true 100 mm^2.)
expected_nodes = (10 / 1.0 + 1) ** 2
expected_area = expected_nodes * mesher.dx_mm * mesher.dy_mm  # 121 mm^2
check(f"Grid shape ({mesher.nx}x{mesher.ny})", grid.shape == (mesher.nx, mesher.ny))
check(f"Node-count area {expected_area:.1f} mm2 (got {actual_area:.1f})",
      abs(actual_area - expected_area) < 0.5,
      f"expected {expected_area:.1f} (closed-region convention), got {actual_area:.1f}")
# Half-weighted area must still recover the true polygon area:
import shapely as _shp
_xs, _ys = np.meshgrid(
    mesher.x0 + np.arange(mesher.nx) * mesher.dx_mm,
    mesher.y0 + np.arange(mesher.ny) * mesher.dy_mm, indexing='ij')
_pts = np.column_stack([_xs.ravel(), _ys.ravel()])
_nodes_xy = _shp.points(_pts[:, 0], _pts[:, 1])
_on_bnd = np.asarray(_shp.distance(square.boundary, _nodes_xy)) < 1e-9
_mask_flat = (grid > 0).ravel()
n_boundary = int(np.count_nonzero(_mask_flat & _on_bnd))
n_interior = int(np.count_nonzero(_mask_flat)) - n_boundary
weighted_area = (n_interior + 0.5 * n_boundary) * mesher.dx_mm * mesher.dy_mm
check(f"Half-weighted area ~ 100.0 mm2 (got {weighted_area:.1f})",
      abs(weighted_area - 100.0) <= mesher.dx_mm * mesher.dy_mm,
      f"interior={n_interior}, boundary={n_boundary}")

# 1b. Multi-polygon
print("\n  1b. Multi-polygon (two rectangles):")
from shapely.ops import unary_union
poly1 = box(0, 0, 5, 5)
poly2 = box(7, 0, 12, 5)
multi = unary_union([poly1, poly2])
ext2 = make_extraction(multi)
mesher2 = PIMesher(ext2, cell_size_mm=0.5)
mesher2.mesh()
grid2 = mesher2.get_grid(3)
n_inside2 = np.count_nonzero(grid2 > 0)
actual_area2 = n_inside2 * mesher2.dx_mm * mesher2.dy_mm
# Same closed-region convention: each 5x5 rect on a 0.5 mm grid carries
# (5/0.5+1)^2 = 121 nodes -> 30.25 mm^2 node-count area each.
expected_area2 = 2 * (5 / 0.5 + 1) ** 2 * mesher2.dx_mm * mesher2.dy_mm  # 60.5
check(f"Multi-poly node-count area ~ {expected_area2:.1f} mm2 (got {actual_area2:.1f})",
      abs(actual_area2 - expected_area2) < 0.5,
      f"expected {expected_area2:.1f} (closed-region convention), got {actual_area2:.1f}")

# 1c. Empty polygon
print("\n  1c. Empty polygon:")
empty = Polygon()
layer_empty = NetCopperLayer(layer_id=3, name="F.Cu", thickness_mm=0.035, copper_polygon=empty)
ext3 = NetExtraction(net_name="empty", layers=[layer_empty], pad_positions_mm=[(0,0,"P1")], n_pads=1)
mesher3 = PIMesher(ext3, cell_size_mm=1.0)
mesher3.mesh()
grid3 = mesher3.get_grid(3)
check("Empty polygon -> all zeros", np.count_nonzero(grid3) == 0)

# 1d. Conductance matrix properties
print("\n  1d. Conductance matrix properties:")
square = box(0, 0, 10, 10)
ext4 = make_extraction(square)
mesher4 = PIMesher(ext4, cell_size_mm=1.0)
mesher4.mesh()
G, n_active, node_map = mesher4.build_conductance_matrix(source_layer=3)
diff = (G - G.T).power(1).sum()
check(f"G symmetric (diff={diff:.2e})", abs(diff) < 1e-10, f"diff={diff}")
diag = G.diagonal()
check("Diagonal entries > 0", np.all(diag > 0), f"min diag = {diag.min()}")
row_sums = np.abs(G.sum(axis=1)).max()
check(f"Row sums ~ 0 (max={row_sums:.2e})", row_sums < 1e-10, f"max row sum = {row_sums}")
check(f"n_active > 0 (got {n_active})", n_active > 0)

# ══════════════════════════════════════════════════════════════════════════════
# 2. PI SOLVER - 1D BAR (analytical comparison)
# ══════════════════════════════════════════════════════════════════════════════

print("\n=== 2. PI SOLVER - 1D BAR ===")

L_mm, W_mm, t_mm = 10.0, 2.0, 0.035
sigma = COPPER_CONDUCTIVITY_SM
t_m, W_m, L_m = t_mm * 1e-3, W_mm * 1e-3, L_mm * 1e-3
R_analytical = L_m / (sigma * t_m * W_m)
I_analytical = 1.0 / R_analytical
print(f"  Analytical: R={R_analytical:.4f} ohm, I={I_analytical:.2f} A")

bar = box(0, 0, L_mm, W_mm)
ext_bar = make_extraction(bar, net_name="BAR", thickness_mm=t_mm,
                          pads=[(0.5, W_mm/2, "SRC"), (L_mm-0.5, W_mm/2, "GND")])
fe_bar = make_fake_extractor(ext_bar)
board = MockBoard()

solver = PISolver(board, fe_bar, cell_size_mm=0.2)
results = solver.solve("BAR", voltage_sources=[(0.5, W_mm/2, 1.0)],
                       ground_nodes=[(L_mm-0.5, W_mm/2)])

I_ratio = results.i_total / I_analytical
check(f"I_total ~ analytical ({I_analytical:.2f}A), got {results.i_total:.2f}A, ratio={I_ratio:.3f}",
      0.80 < I_ratio < 1.20, f"ratio={I_ratio:.3f}")
check(f"V_max ~ 1.0V (got {results.v_max:.4f})", abs(results.v_max - 1.0) < 0.05)
check(f"V_min ~ 0.0V (got {results.v_min:.4f})", abs(results.v_min) < 0.05)
check(f"Converged: {results.converged}", results.converged)
check(f"KCL error < 1e-6 (got {results.kcl_error:.2e})", results.kcl_error < 1e-6)
check(f"IR drop > 0 (got {results.ir_drop_max:.4f}V)", results.ir_drop_max > 0)

# ══════════════════════════════════════════════════════════════════════════════
# 3. PI SOLVER - SYMMETRY
# ══════════════════════════════════════════════════════════════════════════════

print("\n=== 3. PI SOLVER - SYMMETRY ===")

r1 = PISolver(board, fe_bar, cell_size_mm=0.5).solve(
    "BAR", voltage_sources=[(0.5, 1.0, 1.0)], ground_nodes=[(9.5, 1.0)])
r2 = PISolver(board, fe_bar, cell_size_mm=0.5).solve(
    "BAR", voltage_sources=[(9.5, 1.0, 1.0)], ground_nodes=[(0.5, 1.0)])

sym_diff = abs(r1.i_total - r2.i_total) / max(r1.i_total, r2.i_total)
check(f"Symmetry: I_AB={r1.i_total:.4f}A, I_BA={r2.i_total:.4f}A, diff={sym_diff:.4%}",
      sym_diff < 0.01, f"diff={sym_diff:.4%}")

# ══════════════════════════════════════════════════════════════════════════════
# 4. PI SOLVER - MESH CONVERGENCE
# ══════════════════════════════════════════════════════════════════════════════

print("\n=== 4. PI SOLVER - MESH CONVERGENCE ===")

sizes = [0.5, 0.25, 0.125]
currents = []
for cs in sizes:
    s = PISolver(board, fe_bar, cell_size_mm=cs)
    r = s.solve("BAR", voltage_sources=[(0.5, 1.0, 1.0)], ground_nodes=[(9.5, 1.0)])
    currents.append(r.i_total)
    print(f"    cell={cs:.2f}mm -> I={r.i_total:.4f}A, nodes={r.n_nodes}")

if len(currents) >= 2:
    # Cells must snap the pads consistently: at cell=1.0 the pads (0.5, 9.5)
    # floor-snap to the EDGE nodes (x=0, 10), changing the contact geometry
    # between resolutions -- deltas would compare different fixtures.
    # 0.5/0.25/0.125 all snap pads to x=0.5/9.5 (9 mm span).
    rel = [abs(currents[i + 1] - currents[i]) / currents[i]
           for i in range(len(currents) - 1)]
    # Residual drift is the LOGARITHMIC point-contact spreading resistance
    # ~(rho_s/2pi)*ln(dx) (Zhang/Lau/Timsit, IEEE TED 2012): stable ~4%/
    # halving deltas are the theoretical signature, not non-convergence.
    check(f"Convergence: rel dI stable across halvings "
          f"{[f'{x * 100:.2f}%' for x in rel]}",
          all(x < 0.05 for x in rel) and abs(rel[0] - rel[-1]) / rel[0] < 0.25,
          f"I={[f'{x:.2f}' for x in currents]}")

# ══════════════════════════════════════════════════════════════════════════════
# 5. PI SOLVER - KCL WITH MIXED BCs
# ══════════════════════════════════════════════════════════════════════════════

print("\n=== 5. PI SOLVER - KCL WITH MIXED BCs ===")

plane = box(0, 0, 5, 5)
ext_plane = make_extraction(plane, net_name="KCL",
                            pads=[(1, 1, "SRC"), (4, 4, "LOAD")])
fe_plane = make_fake_extractor(ext_plane)

solver_kcl = PISolver(board, fe_plane, cell_size_mm=0.25)
r_kcl = solver_kcl.solve("KCL", voltage_sources=[(1, 1, 1.0)],
                         current_loads=[(4, 4, 0.1)])
check(f"KCL error small (got {r_kcl.kcl_error:.2e})",
      r_kcl.kcl_error < 1e-3 or r_kcl.kcl_error / max(r_kcl.i_total, 1e-12) < 0.01,
      f"kcl_error={r_kcl.kcl_error:.2e}")
check(f"Source current ~ 0.1A (got {sum(r_kcl.source_currents):.4f}A)",
      any(abs(s - 0.1) / 0.1 < 0.5 for s in r_kcl.source_currents),
      f"source_currents={r_kcl.source_currents}")

# ══════════════════════════════════════════════════════════════════════════════
# 6. THERMAL COUPLING
# ══════════════════════════════════════════════════════════════════════════════

print("\n=== 6. THERMAL COUPLING ===")

bar_therm = box(0, 0, 10, 2)
ext_therm = make_extraction(bar_therm, net_name="THERM", thickness_mm=0.035,
                            pads=[(0.5, 1, "SRC"), (9.5, 1, "GND")])
fe_therm = make_fake_extractor(ext_therm)

# 5 mV keeps the bar in a sane thermal regime (~2 A, ~10 mW, dT ~ 25 C).
# At 1 V the bar would carry ~400 A -> ~400 W -> T_max pins at the solver's
# 500 C clamp and the coupled-vs-isothermal comparison is vacuous.
iso = PISolver(board, fe_therm, cell_size_mm=0.5)
iso_res = iso.solve("THERM", voltage_sources=[(0.5, 1, 0.005)], ground_nodes=[(9.5, 1)])

tsolver = PIThermalSolver(board, fe_therm, ambient_c=25.0, h_convection=10.0)
therm_res = tsolver.solve_coupled("THERM", voltage_sources=[(0.5, 1, 0.005)],
                                   ground_nodes=[(9.5, 1)],
                                   cell_size_mm=0.5, max_iter=10, tol_c=0.1)

check(f"Thermal converged: {therm_res.converged}", therm_res.converged)
check(f"T_max > T_ambient (got {therm_res.t_max:.1f}C > 25C)",
      therm_res.t_max > 25.0, f"T_max={therm_res.t_max:.1f}")
check(f"Coupled I < Isothermal I ({therm_res.pi_results.i_total:.2f}A < {iso_res.i_total:.2f}A)",
      therm_res.pi_results.i_total < iso_res.i_total,
      f"coupled={therm_res.pi_results.i_total:.2f}, iso={iso_res.i_total:.2f}")
check(f"dT_max > 0 (got {therm_res.delta_t_max:.2f}C)", therm_res.delta_t_max > 0)

# ══════════════════════════════════════════════════════════════════════════════
# 7. SI - TRACE EXTRACTION & COUPLING
# ══════════════════════════════════════════════════════════════════════════════

print("\n=== 7. SI - TRACE EXTRACTION & COUPLING ===")

a = TraceSegment('A', 3, (0, 0), (10, 0), 0.3, 10.0)
b = TraceSegment('B', 3, (0, 0.5), (10, 0.5), 0.3, 10.0)
length, spacing, _ = _check_parallel_coupling(a, b, max_spacing_mm=3.0)
check(f"Parallel: length={length:.1f}mm, spacing={spacing:.2f}mm",
      length > 0 and abs(spacing - 0.5) < 0.01,
      f"length={length}, spacing={spacing}")

c = TraceSegment('C', 3, (20, 0), (30, 0), 0.3, 10.0)
length2, spacing2, _ = _check_parallel_coupling(a, c, max_spacing_mm=3.0)
check(f"No coupling (far): length={length2}", length2 == 0, f"length={length2}")

d_perp = TraceSegment('D', 3, (5, -5), (5, 5), 0.3, 10.0)
length3, spacing3, _ = _check_parallel_coupling(a, d_perp, max_spacing_mm=3.0)
check(f"Perpendicular: length={length3}", length3 == 0, f"length={length3}")

# ══════════════════════════════════════════════════════════════════════════════
# 8. SI - CROSSTALK ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

print("\n=== 8. SI - CROSSTALK ANALYSIS ===")

ca = CrosstalkAnalyzer()
result = ca.analyze_coupled_microstrip(width_mm=0.3, spacing_mm=0.3,
                                        height_mm=0.8, length_mm=100, freq_hz=1e9)
check(f"NEXT < 0 dB (got {result.next_db:.1f}dB)", result.next_db < 0)
check(f"FEXT < 0 dB (got {result.fext_db:.1f}dB)", result.fext_db < 0)
check(f"Z0 > 0 (got {result.z0_single_ohms:.1f}ohm)", result.z0_single_ohms > 0)
check(f"Z0_diff > 0 (got {result.z0_diff_ohms:.1f}ohm)", result.z0_diff_ohms > 0)

result_wide = ca.analyze_coupled_microstrip(width_mm=0.3, spacing_mm=5.0,
                                             height_mm=0.8, length_mm=100)
check(f"Wide spacing: NEXT < -30dB (got {result_wide.next_db:.1f}dB)",
      result_wide.next_db < -30)

# ══════════════════════════════════════════════════════════════════════════════
# 9. SI - STACKUP BUILDER
# ══════════════════════════════════════════════════════════════════════════════

print("\n=== 9. SI - STACKUP BUILDER ===")

board_2l = FakeStackupBoard([
    LayerInfo('F.Cu', 3, 0.035, True),
    LayerInfo('Dielectric', 10, 0.8, False),
    LayerInfo('B.Cu', 0, 0.035, True),
])
su = build_stackup(board_2l)
check(f"2-layer: {len(su.layers)} dielectric layer(s)", len(su.layers) == 1)
check(f"Thickness ~ 0.8mm (got {su.layers[0].thickness_mm})",
      abs(su.layers[0].thickness_mm - 0.8) < 0.01)
check(f"Total height ~ 0.8mm (got {su.total_height_mm})",
      abs(su.total_height_mm - 0.8) < 0.01)
check(f"n_copper = 2 (got {su.n_copper_layers})", su.n_copper_layers == 2)

# ══════════════════════════════════════════════════════════════════════════════
# 10. POWER TREE DETECTOR
# ══════════════════════════════════════════════════════════════════════════════

print("\n=== 10. POWER TREE DETECTOR ===")
check("3V3 -> 3.3V", PowerTreeDetector._guess_voltage("3V3") == 3.3)
check("5V -> 5.0V", PowerTreeDetector._guess_voltage("5V") == 5.0)
check("GND -> 0.0V", PowerTreeDetector._guess_voltage("GND") == 0.0)
check("SIGNAL -> None", PowerTreeDetector._guess_voltage("SIGNAL") is None)
check("VCC3V3 -> 3.3V", PowerTreeDetector._guess_voltage("VCC3V3") == 3.3)

# ══════════════════════════════════════════════════════════════════════════════
# 11. CURRENT DENSITY & POWER DISSIPATION
# ══════════════════════════════════════════════════════════════════════════════

print("\n=== 11. CURRENT DENSITY & POWER DISSIPATION ===")

check(f"Current density grids present", len(results.current_density) > 0)
check(f"Power dissipation grids present", len(results.power_dissipation) > 0)

if results.current_density:
    j_grid = list(results.current_density.values())[0]
    check(f"J_max > 0 (got {j_grid.max():.2e} A/m2)", j_grid.max() > 0)
    check(f"J has zeros (off-copper)", np.any(j_grid == 0))

if results.power_dissipation:
    p_grid = list(results.power_dissipation.values())[0]
    check(f"P_max > 0 (got {p_grid.max():.2e} W/m2)", p_grid.max() > 0)

# ══════════════════════════════════════════════════════════════════════════════
# 12. TEMPERATURE-DEPENDENT RESISTIVITY
# ══════════════════════════════════════════════════════════════════════════════

print("\n=== 12. TEMPERATURE-DEPENDENT RESISTIVITY ===")

factor_20 = 1.0 / (1.0 + COPPER_TEMP_COEFF * (20.0 - COPPER_REF_TEMP))
check(f"rho(20C)/rho0 = 1.0 (got {factor_20:.6f})", abs(factor_20 - 1.0) < 1e-10)

factor_100 = 1.0 / (1.0 + COPPER_TEMP_COEFF * (100.0 - COPPER_REF_TEMP))
expected_100 = 1.0 / (1.0 + 0.00393 * 80)
check(f"rho(100C)/rho0 ~ {expected_100:.3f} (got {factor_100:.3f})",
      abs(factor_100 - expected_100) < 0.01)

# ══════════════════════════════════════════════════════════════════════════════
# 13. TEMP-ADJUSTED CONDUCTANCE MATRIX
# ══════════════════════════════════════════════════════════════════════════════

print("\n=== 13. TEMP-ADJUSTED CONDUCTANCE MATRIX ===")

temp_grid = np.full((mesher4.nx, mesher4.ny), 100.0)
G_cold, _, _ = mesher4.build_conductance_matrix_with_temp(3, temp_grid=None)
G_hot, _, _ = mesher4.build_conductance_matrix_with_temp(3, temp_grid=temp_grid)

diag_cold = G_cold.diagonal()
diag_hot = G_hot.diagonal()
mask = diag_cold > 0
ratio = diag_hot[mask] / diag_cold[mask]
expected_ratio = 1.0 / (1.0 + COPPER_TEMP_COEFF * (100.0 - COPPER_REF_TEMP))
check(f"Hot/cold conductance ratio ~ {expected_ratio:.3f} (got mean={ratio.mean():.3f})",
      abs(ratio.mean() - expected_ratio) < 0.05,
      f"expected ~{expected_ratio:.3f}, got {ratio.mean():.3f}")

# ══════════════════════════════════════════════════════════════════════════════
# SUMMARY
# ══════════════════════════════════════════════════════════════════════════════

total = passed + failed
print(f"\n{'=' * 60}")
print(f"  VALIDATION RESULTS: {passed}/{total} passed, {failed} failed")
print(f"{'=' * 60}")

if failed > 0:
    sys.exit(1)
else:
    print("\n  All simulation modules validated successfully!")
