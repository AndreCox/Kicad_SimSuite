from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse import diags as spdiags
from scipy.sparse.linalg import LinearOperator, cg, spilu, spsolve
from shapely.geometry import Point

from simsuite.core.board import BoardData
from simsuite.pi.mesher import PIMesher
from simsuite.pi.net_extractor import NetExtraction, NetExtractor

# ---------------------------------------------------------------------------
#  Physical constants
# ---------------------------------------------------------------------------
COPPER_CONDUCTIVITY_SM = 5.8e7          # σ₀ at 20 °C  [S/m]
COPPER_TEMP_COEFF = 0.00393             # α  [1/°C]
COPPER_REF_TEMP = 20.0                  # T₀  [°C]


@dataclass
class BCVoltageSource:
    node_idx: int
    voltage: float


@dataclass
class BCCurrentLoad:
    node_idx: int
    current_a: float


@dataclass
class PIResults:
    net_name: str = ''
    n_nodes: int = 0
    voltages: np.ndarray | None = None
    v_min: float = 0.0
    v_max: float = 0.0
    ir_drop_max: float = 0.0
    i_total: float = 0.0
    current_density: dict[int, np.ndarray] = field(default_factory=dict)
    voltage_grid: dict[int, np.ndarray] = field(default_factory=dict)
    node_map: dict[int, int] = field(default_factory=dict)
    converged: bool = True
    iterations: int = 0
    source_currents: list[float] = field(default_factory=list)
    load_currents: list[float] = field(default_factory=list)
    kcl_error: float = 0.0
    # --- New fields for thermal integration ---
    power_dissipation: dict[int, np.ndarray] = field(default_factory=dict)
    temperature_grid: dict[int, np.ndarray] = field(default_factory=dict)
    residual_norm: float = 0.0
    solver_method: str = ''
    layer_thicknesses: dict[int, float] = field(default_factory=dict)


class PISolver:
    def __init__(
        self,
        board: BoardData,
        net_extractor: NetExtractor,
        cell_size_mm: float = 1.0,
        source_layer: int | None = None,
        rasterize: str = 'points',
    ):
        self._board = board
        self._net_extractor = net_extractor
        self._cell_size_mm = cell_size_mm
        self._source_layer = source_layer
        self._rasterize = rasterize
        self._extraction: NetExtraction | None = None
        self._mesh: PIMesher | None = None
        self._results: PIResults | None = None

    def solve(
        self,
        net_name: str,
        voltage_sources: list[tuple[float, float, float]] | None = None,
        current_loads: list[tuple[float, float, float]] | None = None,
        ground_nodes: list[tuple[float, float]] | None = None,
        voltage: float = 3.3,
        temperature_grid: dict[int, np.ndarray] | None = None,
    ) -> PIResults:
        self._extraction = self._net_extractor.extract(net_name)

        if not self._extraction.layers:
            raise RuntimeError(f"No copper geometry found for net '{net_name}'")

        active_layers = [
            l for l in self._extraction.layers
            if l.copper_polygon and not l.copper_polygon.is_empty
        ]
        if not active_layers:
            raise RuntimeError(f"No conductive layer found for net '{net_name}'")

        if self._source_layer is None:
            self._source_layer = active_layers[0].layer_id

        layer_ids = [l.layer_id for l in active_layers]
        has_vias = bool(self._extraction.vias)

        # Pre-build prepared geometries for fast point-in-polygon tests.
        # Prepared geometries are ~10x faster than repeated contains() calls.
        from shapely import prepared as shapely_prepared
        _prepared_polys: list[tuple[int, shapely_prepared.PreparedGeometry]] = []
        for layer in active_layers:
            poly = layer.copper_polygon
            if poly and not poly.is_empty:
                _prepared_polys.append((layer.layer_id, shapely_prepared.prep(poly)))

        def _layer_for_point(px_mm: float, py_mm: float) -> int | None:
            pt = Point(px_mm, py_mm)
            for lid, prep_poly in _prepared_polys:
                if prep_poly.contains(pt) or prep_poly.touches(pt):
                    return lid
            return None

        def _layer_for_point_with_tolerance(px_mm: float, py_mm: float) -> int | None:
            pt = Point(px_mm, py_mm)
            # First try strict polygon containment with prepared geometries
            for lid, prep_poly in _prepared_polys:
                if prep_poly.contains(pt) or prep_poly.touches(pt):
                    return lid
            # Fallback: check if point maps to a cell with copper or a neighboring copper cell
            cell_idx = _coord_to_cell(px_mm, py_mm)
            if cell_idx is not None:
                ci = cell_idx // self._mesh.ny
                cj = cell_idx % self._mesh.ny
                for layer in active_layers:
                    grid = self._mesh.get_grid(layer.layer_id)
                    if grid is None:
                        continue
                    for di in (-1, 0, 1):
                        for dj in (-1, 0, 1):
                            ni, nj = ci + di, cj + dj
                            if (0 <= ni < self._mesh.nx and 0 <= nj < self._mesh.ny
                                    and grid[ni, nj] > 0):
                                return layer.layer_id
            return None

        # Build per-layer thickness lookup
        layer_thickness_m: dict[int, float] = {}
        for l in active_layers:
            layer_thickness_m[l.layer_id] = l.thickness_mm * 1e-3

        self._mesh = PIMesher(self._extraction, cell_size_mm=self._cell_size_mm,
                              rasterize=self._rasterize)
        # Use board outline bounds (not just copper polygon bounds) so the mesh
        # covers the full board.  Areas within the board but outside the copper
        # polygon stay NaN → appear as gaps in the heatmap.
        board_bounds = self._board.board_bounds_mm()
        if board_bounds:
            self._mesh.mesh(bounds=board_bounds)
        else:
            self._mesh.mesh()

        def _coord_to_cell(px_mm: float, py_mm: float) -> int | None:
            i = int((px_mm - self._mesh.x0) / self._mesh.dx_mm)
            j = int((py_mm - self._mesh.y0) / self._mesh.dy_mm)
            if not (0 <= i < self._mesh.nx and 0 <= j < self._mesh.ny):
                return None
            return i * self._mesh.ny + j

        # -----------------------------------------------------------------
        #  Build conductance matrix — with optional temperature adjustment
        # -----------------------------------------------------------------
        if has_vias:
            if temperature_grid is not None:
                G, n_active, global_node_map = (
                    self._mesh.build_multi_layer_matrix_with_temp(
                        layer_ids, temperature_grid,
                    )
                )
            else:
                G, n_active, global_node_map = self._mesh.build_multi_layer_matrix(layer_ids)
            node_map = {}
            for (lid, cell_idx), gidx in global_node_map.items():
                node_map[(lid, cell_idx)] = gidx

            def _resolve_bc(px_mm, py_mm):
                cell_idx = _coord_to_cell(px_mm, py_mm)
                if cell_idx is None:
                    return None
                _lid = _layer_for_point_with_tolerance(px_mm, py_mm)
                if _lid is None:
                    return None
                ci = cell_idx // self._mesh.ny
                cj = cell_idx % self._mesh.ny
                # Exact cell first, then the 8 neighbors. A corner-first scan
                # would offset the BC by one cell even when the exact cell
                # has copper.
                for radius in (0, 1):
                    for di in range(-radius, radius + 1):
                        for dj in range(-radius, radius + 1):
                            if radius and max(abs(di), abs(dj)) != radius:
                                continue
                            ni, nj = ci + di, cj + dj
                            if not (0 <= ni < self._mesh.nx and 0 <= nj < self._mesh.ny):
                                continue
                            nidx = ni * self._mesh.ny + nj
                            gidx = global_node_map.get((_lid, nidx))
                            if gidx is not None:
                                return gidx
                return None

        else:
            if temperature_grid is not None:
                G, n_active, node_map_1l = (
                    self._mesh.build_conductance_matrix_with_temp(
                        self._source_layer, temperature_grid.get(self._source_layer),
                    )
                )
            else:
                G, n_active, node_map_1l = self._mesh.build_conductance_matrix(self._source_layer)
            node_map = dict(node_map_1l)
            global_node_map = {(self._source_layer, cell_idx): node
                               for cell_idx, node in node_map_1l.items()}

            def _resolve_bc(px_mm, py_mm):
                cell_idx = _coord_to_cell(px_mm, py_mm)
                if cell_idx is None:
                    return None
                lid = _layer_for_point_with_tolerance(px_mm, py_mm)
                if lid is None or lid != self._source_layer:
                    return None
                ci = cell_idx // self._mesh.ny
                cj = cell_idx % self._mesh.ny
                # Exact cell first, then the 8 neighbors (corner-first scans
                # offset the BC by one cell unnecessarily).
                for radius in (0, 1):
                    for di in range(-radius, radius + 1):
                        for dj in range(-radius, radius + 1):
                            if radius and max(abs(di), abs(dj)) != radius:
                                continue
                            ni, nj = ci + di, cj + dj
                            if 0 <= ni < self._mesh.nx and 0 <= nj < self._mesh.ny:
                                nidx = ni * self._mesh.ny + nj
                                node = node_map.get(nidx)
                                if node is not None:
                                    return node
                return None

        if n_active == 0:
            raise RuntimeError(f"No conductive cells found for net '{net_name}'")

        # Identify isolated floating components before modifying G for Dirichlet boundary conditions
        try:
            from scipy.sparse.csgraph import connected_components
            n_components, labels = connected_components(G, directed=False)
            _cc_ok = True
        except Exception:
            n_components = 1
            labels = np.zeros(n_active, dtype=np.int32)
            _cc_ok = False

        # -----------------------------------------------------------------
        #  Apply boundary conditions
        # -----------------------------------------------------------------
        orig_diag = G.diagonal().copy()
        b = np.zeros(n_active, dtype=np.float64)
        fixed_nodes: dict[int, float] = {}

        def _valid_node(node: int | None) -> bool:
            return node is not None and node < n_active and orig_diag[node] > 0

        if voltage_sources:
            for px_mm, py_mm, volts in voltage_sources:
                node = _resolve_bc(px_mm, py_mm)
                if _valid_node(node):
                    fixed_nodes[node] = volts
        else:
            cell_idx = _coord_to_cell(
                active_layers[0].copper_polygon.centroid.x,
                active_layers[0].copper_polygon.centroid.y,
            )
            if cell_idx is not None:
                for lid in layer_ids:
                    node = global_node_map.get((lid, cell_idx))
                    if _valid_node(node):
                        fixed_nodes[node] = voltage
                        break

        if ground_nodes:
            for px_mm, py_mm in ground_nodes:
                node = _resolve_bc(px_mm, py_mm)
                if _valid_node(node):
                    fixed_nodes[node] = 0.0
        elif not current_loads:
            # Auto-find ground: farthest node from source on the source layer.
            # SKIPPED when current loads are present: the loads close the
            # circuit through the source (KCL: I_source = I_loads). An
            # auto-ground here would instead create a low-resistance
            # short-circuit path across the pour that dwarfs the load.
            source_nm = (
                {cell_idx: gidx for (lid, cell_idx), gidx in global_node_map.items()
                 if lid == self._source_layer}
                if has_vias
                else node_map
            )
            far_node = self._find_farthest_node(source_nm)
            if _valid_node(far_node):
                fixed_nodes[far_node] = 0.0

        # Current loads are applied AFTER Dirichlet BC below, so they
        # aren't overwritten by b[node] = node_voltage.

        if not fixed_nodes:
            raise RuntimeError(
                "No boundary conditions could be applied. "
                "Check that pads fall on copper for this net."
            )

        # Resolve current loads, redirecting any that land on a voltage source
        # node to the nearest non-source copper cell.
        resolved_loads: list[tuple[int, float]] = []
        source_nodes = set(fixed_nodes.keys())
        for px_mm, py_mm, amps in (current_loads or []):
            node = _resolve_bc(px_mm, py_mm)
            if not _valid_node(node):
                continue
            if node in source_nodes:
                # Load landed on a voltage source node — find nearest
                # copper cell that is NOT a source/ground node.
                found = False
                cell_idx = _coord_to_cell(px_mm, py_mm)
                if cell_idx is not None:
                    ci = cell_idx // self._mesh.ny
                    cj = cell_idx % self._mesh.ny
                    found = False
                    # Search in expanding rings
                    for radius in range(1, max(self._mesh.nx, self._mesh.ny)):
                        for di in range(-radius, radius + 1):
                            for dj in range(-radius, radius + 1):
                                if abs(di) != radius and abs(dj) != radius:
                                    continue  # only check perimeter
                                ni, nj = ci + di, cj + dj
                                if not (0 <= ni < self._mesh.nx and 0 <= nj < self._mesh.ny):
                                    continue
                                nidx = ni * self._mesh.ny + nj
                                # Check both multi-layer and single-layer maps
                                if has_vias:
                                    for lid in layer_ids:
                                        alt = global_node_map.get((lid, nidx))
                                        if alt is not None and alt not in source_nodes:
                                            resolved_loads.append((alt, amps))
                                            found = True
                                            break
                                    if found:
                                        break
                                else:
                                    alt = node_map.get(nidx)
                                    if alt is not None and alt not in source_nodes:
                                        resolved_loads.append((alt, amps))
                                        found = True
                                        break
                            if found:
                                break
                        if found:
                            break
                if not found:
                    print(f"[SimSuite] WARNING: Current load at ({px_mm:.1f}, {py_mm:.1f}) "
                          f"could not be placed — no non-source copper cell found")
            else:
                resolved_loads.append((node, amps))

        # Diagnostic: loads landing on components without any BC would drain
        # through the floating-island regularization instead of returning to
        # the source, breaking KCL closure. Flag them explicitly.
        if _cc_ok and fixed_nodes and resolved_loads:
            bc_comps = {int(labels[k]) for k in fixed_nodes if k < len(labels)}
            orphan_nodes = [(node, amps) for node, amps in resolved_loads
                            if int(labels[node]) not in bc_comps]
            if orphan_nodes:
                print(f"[SimSuite] WARNING: {len(orphan_nodes)} of "
                      f"{len(resolved_loads)} current load(s) sit on copper "
                      f"components with no boundary condition — their current "
                      f"leaks via regularization and KCL will not close: "
                      f"{[(n, round(a, 3)) for n, a in orphan_nodes]}")

        # Diagnostic: print BC info
        print(f"[SimSuite] BCs: {len(fixed_nodes)} fixed nodes, {len(current_loads) if current_loads else 0} current loads")
        if fixed_nodes:
            voltages_list = list(fixed_nodes.values())
            print(f"[SimSuite]   Voltage range: {min(voltages_list):.6f} to {max(voltages_list):.6f} V")
            # Check if source and ground are the same node
            unique_voltages = set(fixed_nodes.values())
            if len(fixed_nodes) >= 2 and len(unique_voltages) < 2:
                print(f"[SimSuite] WARNING: All fixed nodes have the same voltage! "
                      f"Voltages: {list(unique_voltages)}")
            if len(fixed_nodes) == 2:
                nodes = list(fixed_nodes.keys())
                n0, n1 = nodes[0], nodes[1]
                print(f"[SimSuite]   Source node: {n0} at {fixed_nodes[n0]:.3f} V")
                print(f"[SimSuite]   Ground node: {n1} at {fixed_nodes[n1]:.3f} V")
                if n0 == n1:
                    print("[SimSuite]   WARNING: Source and ground are the SAME node!")
                # Check connected components
                try:
                    from scipy.sparse.csgraph import connected_components
                    n_comp, labels = connected_components(G, directed=False)
                    if n_comp > 1:
                        same_comp = (labels[n0] == labels[n1]) if n0 < n_active and n1 < n_active else False
                        print(f"[SimSuite]   Connected components: {n_comp}, source&ground same component: {same_comp}")
                except Exception:
                    pass
        if current_loads:
            total_load = sum(a for _, _, a in current_loads)
            print(f"[SimSuite]   Total load current: {total_load:.3f} A")
        print(f"[SimSuite]   Mesh: {self._mesh.nx}x{self._mesh.ny} cells, {n_active} active nodes")

        G = G.tolil()
        col_cache: dict[int, np.ndarray] = {}
        for node_idx in fixed_nodes:
            col_cache[node_idx] = G[:, node_idx].toarray().flatten().copy()
        for node_idx in fixed_nodes:
            G[node_idx, :] = 0
            G[:, node_idx] = 0
            G[node_idx, node_idx] = 1
        for node_idx, node_voltage in fixed_nodes.items():
            b -= col_cache[node_idx] * node_voltage
            b[node_idx] = node_voltage

        # Apply resolved current loads AFTER Dirichlet BC
        for node, amps in resolved_loads:
            if _valid_node(node):
                b[node] -= amps

        # Regularization for numerical stability — ONLY on copper components
        # that contain no boundary condition (floating islands). Two hard
        # rules:
        #   * Never add reg to a Dirichlet row: it corrupts the imposed
        #     voltage (solved V = V_imposed/(1+reg)) and breaks exact KCL.
        #   * Never add reg to components holding sources/grounds: the
        #     pinned Laplacian is already nonsingular there, and reg would
        #     leak current to the implicit 0 V reference, biasing I_source
        #     and destroying the exact-KCL property (validate_simulations
        #     requires kcl_error < 1e-6).
        # Floating-island reg keeps the global matrix nonsingular; those
        # nodes are NaN-masked downstream anyway.
        if _cc_ok:
            bc_components = {int(labels[k]) for k in fixed_nodes if k < len(labels)}
            if bc_components:
                needs_reg = ~np.isin(labels, list(bc_components))
            else:
                needs_reg = np.ones(n_active, dtype=bool)
        else:
            # connected_components failed — fall back to reg on every
            # non-Dirichlet node so the system stays nonsingular.
            needs_reg = np.ones(n_active, dtype=bool)
            for k in fixed_nodes:
                if k < n_active:
                    needs_reg[k] = False
        n_reg = int(needs_reg.sum())
        if n_reg > 0:
            reg = 1e-3
            G = G + spdiags(np.where(needs_reg, reg, 0.0), 0, shape=(n_active, n_active))
            print(f"[SimSuite] Regularization: {n_reg} floating-island nodes referenced at 1e-3 S")

        # Solve in CSR: spsolve/spilu/cg warn (and run slower) on lil, and G
        # is not mutated after the solve.
        G = csr_matrix(G)

        # -----------------------------------------------------------------
        #  Solve
        # -----------------------------------------------------------------
        residual_norm = 0.0

        if n_active < 10000:
            solution = spsolve(G, b)
            converged = True
            iterations = 1
            solver_method = 'direct_spsolve'
        else:
            # ILUTP preconditioner — much better than diagonal Jacobi
            # for multi-layer boards with via stitching
            try:
                ilu = spilu(G, drop_tol=1e-4, fill_factor=20)
                M = LinearOperator(
                    (n_active, n_active),
                    matvec=ilu.solve,
                )
                solver_method = 'cg_ilutp'
            except Exception:
                # Fallback to diagonal (Jacobi) if ILU fails
                M = spdiags(1.0 / G.diagonal(), 0, n_active, n_active)
                solver_method = 'cg_jacobi'

            # Relative tolerance: ||b|| scales with conductance × voltage
            # (sheet conductances ~10^4 S × 24 V → ||b|| ~10^5), so an
            # absolute atol demands a machine-precision residual and CG
            # stalls far from the solution.  rtol is scale-invariant.
            # Convergence is judged from the measured residual because
            # scipy's cg `info` convention changed across versions
            # (1.16: 0 = normal exit, >0 = tolerance not reached).
            it_count = [0]

            def _count_iters(_xk):
                it_count[0] += 1

            solution, _info = cg(G, b, M=M, rtol=1e-8, atol=0.0,
                                 maxiter=10000, callback=_count_iters)
            iterations = it_count[0]

            # Compute residual norm
            residual_norm = float(np.linalg.norm(G @ solution - b))
            b_norm = float(np.linalg.norm(b))
            converged = residual_norm <= 1e-6 * max(b_norm, 1.0)

        # -----------------------------------------------------------------
        #  Post-process: clamp solution to valid physical range
        # -----------------------------------------------------------------
        src_voltages = [v for v in fixed_nodes.values() if abs(v) > 1e-12]
        v_upper = max(src_voltages) if src_voltages else 0.0
        v_lower = min([v for v in fixed_nodes.values()]) if fixed_nodes else 0.0
        v_max_sol = float(solution.max())
        v_min_sol = float(solution.min())

        # For positive rails, physical range is [0.0, v_upper].
        # For negative rails, physical range is [v_lower, 0.0].
        v_min_limit = min(0.0, v_lower)
        v_max_limit = max(0.0, v_upper)
        tol = max(1.0, abs(v_max_limit)) * 0.1  # 10% tolerance for numerical fluctuations

        if v_max_sol > v_max_limit + tol:
            warnings.warn(f"Solution voltage {v_max_sol:.4f} exceeds max source limit {v_max_limit:.4f} V. "
                          f"Clamping to [{v_min_limit}, {v_max_limit}].", stacklevel=2)
            np.clip(solution, v_min_limit, v_max_limit, out=solution)
        elif v_min_sol < v_min_limit - tol:
            warnings.warn(f"Solution voltage {v_min_sol:.4f} below min limit {v_min_limit:.4f} V. "
                          f"Clamping.", stacklevel=2)
            np.clip(solution, v_min_limit, v_max_limit, out=solution)

        # Identify which connected components contain at least one fixed node (source/ground)
        connected_components_set = set()
        for node_idx in fixed_nodes:
            if node_idx < len(labels):
                connected_components_set.add(labels[node_idx])

        # Mark nodes that belong to isolated floating islands as NaN
        if n_components > 1:
            for i in range(n_active):
                if labels[i] not in connected_components_set:
                    solution[i] = np.nan

        # -----------------------------------------------------------------
        #  Build per-layer voltage grids, current density, power dissipation
        # -----------------------------------------------------------------
        nx, ny = self._mesh.nx, self._mesh.ny
        vgrids: dict[int, np.ndarray] = {}
        jgrids: dict[int, np.ndarray] = {}
        pgrids: dict[int, np.ndarray] = {}
        all_vmin = float('inf')
        all_vmax = float('-inf')

        dx = self._mesh.dx_mm * 1e-3
        dy = self._mesh.dy_mm * 1e-3

        for lid in layer_ids:
            vgrid = np.full((nx, ny), np.nan, dtype=np.float64)
            for (llid, cell_idx), gidx in global_node_map.items():
                if llid == lid and gidx < len(solution):
                    i = cell_idx // ny
                    j = cell_idx % ny
                    vgrid[i, j] = solution[gidx]
            vgrids[lid] = vgrid

            lm = float(np.nanmin(vgrid))
            lx = float(np.nanmax(vgrid))
            if not np.isnan(lm):
                all_vmin = min(all_vmin, lm)
            if not np.isnan(lx):
                all_vmax = max(all_vmax, lx)

            # --- Per-layer thickness and resistivity ---
            thick_m = layer_thickness_m.get(lid, 35e-6)
            sheet_rho = 1.0 / (COPPER_CONDUCTIVITY_SM * thick_m)

            # If temperature grid is provided, compute spatially varying ρ
            if temperature_grid is not None and lid in temperature_grid:
                tgrid = temperature_grid[lid]
                # ρ(T) = ρ₀ · (1 + α·(T - T₀))
                temp_factor = 1.0 + COPPER_TEMP_COEFF * (tgrid - COPPER_REF_TEMP)
                temp_factor = np.where(np.isnan(temp_factor), 1.0, temp_factor)
                local_sheet_rho = sheet_rho * temp_factor
            else:
                local_sheet_rho = sheet_rho

            # --- Vectorized current density via np.gradient ---
            # E = -∇V,  J = E / ρ_sheet = -∇V / ρ_sheet
            # Fill NaN cells (non-copper) with nearest neighbor voltage before
            # computing gradient, so that boundary copper cells get correct dV.
            from scipy.ndimage import distance_transform_edt
            v_filled = vgrid.copy()
            nan_mask_v = np.isnan(v_filled)
            if nan_mask_v.any() and not nan_mask_v.all():
                # Nearest-neighbor fill: for each NaN cell, use the voltage of
                # the nearest non-NaN cell.  distance_transform_edt returns the
                # index of the nearest non-NaN for each NaN location.
                indices = distance_transform_edt(nan_mask_v, return_distances=False, return_indices=True)
                v_filled[nan_mask_v] = vgrid[tuple(indices[:, nan_mask_v])]
            elif nan_mask_v.all():
                v_filled[:] = 0.0

            dvdx, dvdy = np.gradient(v_filled, dx, dy)
            jgrid = np.sqrt(dvdx**2 + dvdy**2) / local_sheet_rho
            # Zero out non-copper cells (where original vgrid was NaN)
            jgrid = np.where(np.isnan(vgrid), 0.0, jgrid)
            jgrids[lid] = jgrid

            # --- Exact power dissipation from edge conductances [W/m²] ---
            # P_edge = g_edge · (V_a − V_b)², split half to each endpoint.
            # Mirrors the mesher's assembly exactly (harmonic-mean σ with
            # temperature adjustment, thickness, dy/dx / dx/dy geometry),
            # so Σ(P_cell · cell_area) == V_source · I_source to machine
            # precision — unlike the finite-difference J²ρ estimate, which
            # under-resolves contact crowding and missed ~31% of the energy.
            cop_mask = ~np.isnan(vgrid)
            # Truncated-CV weights mirroring the mesher's Neumann-boundary
            # link halving (mesher._build_conductance_python): links parallel
            # to a copper boundary carry half conductance, so their edge
            # power must be halved identically for ΣP·dA == V·I to hold.
            above = np.zeros_like(cop_mask)
            above[:, 0] = True
            above[:, 1:] = ~cop_mask[:, :-1]
            below = np.zeros_like(cop_mask)
            below[:, -1] = True
            below[:, :-1] = ~cop_mask[:, 1:]
            vm = above | below
            left = np.zeros_like(cop_mask)
            left[0, :] = True
            left[1:, :] = ~cop_mask[:-1, :]
            right = np.zeros_like(cop_mask)
            right[-1, :] = True
            right[:-1, :] = ~cop_mask[1:, :]
            hm = left | right
            wx = vm[:-1, :] | vm[1:, :]   # (nx-1, ny) for x-edges (i,j)-(i+1,j)
            wy = hm[:, :-1] | hm[:, 1:]   # (nx, ny-1) for y-edges (i,j)-(i,j+1)
            vv = np.nan_to_num(vgrid)  # safe differences; masked below
            grid_l = self._mesh.get_grid(lid)
            sig = np.full((nx, ny), float(COPPER_CONDUCTIVITY_SM))
            if grid_l is not None:
                sig = np.where(grid_l > 0, grid_l, float(COPPER_CONDUCTIVITY_SM))
            if temperature_grid is not None and lid in temperature_grid:
                tgrid_l = temperature_grid[lid]
                tf_l = 1.0 + COPPER_TEMP_COEFF * (tgrid_l - COPPER_REF_TEMP)
                tf_l = np.where(np.isnan(tf_l), 1.0, tf_l)
                sig = sig / tf_l
            p_cell = np.zeros((nx, ny))
            # x-direction edges (i,j)-(i+1,j): g = σ_edge · t · dy/dx
            sa, sb = sig[:-1, :], sig[1:, :]
            denom = sa + sb
            sig_x = np.where(denom > 0, 2.0 * sa * sb / np.where(denom > 0, denom, 1.0), 0.0)
            g_x = sig_x * thick_m * (dy / dx)
            both_x = cop_mask[:-1, :] & cop_mask[1:, :]
            dv_x = vv[1:, :] - vv[:-1, :]
            px = np.where(both_x, 0.5 * g_x * dv_x ** 2, 0.0) * np.where(wx, 0.5, 1.0)
            p_cell[:-1, :] += px
            p_cell[1:, :] += px
            p_cell = np.where(cop_mask, p_cell, 0.0)
            # y-direction edges (i,j)-(i,j+1): g = σ_edge · t · dx/dy
            sa, sb = sig[:, :-1], sig[:, 1:]
            denom = sa + sb
            sig_y = np.where(denom > 0, 2.0 * sa * sb / np.where(denom > 0, denom, 1.0), 0.0)
            g_y = sig_y * thick_m * (dx / dy)
            both_y = cop_mask[:, :-1] & cop_mask[:, 1:]
            dv_y = vv[:, 1:] - vv[:, :-1]
            py = np.where(both_y, 0.5 * g_y * dv_y ** 2, 0.0) * np.where(wy, 0.5, 1.0)
            p_cell[:, :-1] += py
            p_cell[:, 1:] += py
            cell_area = dx * dy
            pgrid = np.where(cop_mask, p_cell / cell_area, 0.0)
            pgrids[lid] = pgrid

        if all_vmin == float('inf'):
            all_vmin = 0.0
        if all_vmax == float('-inf'):
            all_vmax = 0.0

        # -----------------------------------------------------------------
        #  Source / load current accounting
        # -----------------------------------------------------------------
        source_currents = []
        load_currents = []
        sum_fixed_currents = 0.0
        i_total_load = 0.0

        for node_idx in fixed_nodes:
            col = col_cache[node_idx]
            # Only sum over non-NaN solution entries (floating islands are NaN)
            finite_mask = ~np.isnan(solution)
            I_k = float(np.dot(col[finite_mask], solution[finite_mask]))
            sum_fixed_currents += I_k
            v = fixed_nodes[node_idx]
            # source_currents holds VOLTAGE-SOURCE currents only. Ground
            # nodes (V = 0) are return paths, not sources; including them
            # would make sum(source_currents) equal the KCL residual
            # instead of the supplied current.
            if abs(v) > 1e-12:
                source_currents.append(I_k)

        for _, amps in resolved_loads:
            load_currents.append(amps)
            i_total_load += amps

        # i_total = SUPPLY current: total current delivered by the voltage
        # sources. Sign follows the rail (positive sourcing into a positive
        # rail, negative for a negative rail). This is NOT the KCL residual:
        # in a 2-terminal network I_source + I_ground cancel, so summing all
        # fixed-node currents would report ~0 instead of the operating point.
        i_total = float(sum(source_currents))

        # KCL residual: ALL fixed-node currents (sources + grounds) must
        # balance the extracted load currents.
        kcl_error = abs(sum_fixed_currents - i_total_load)

        # Warn if the effective network resistance is extremely low
        # (source and load on same copper pour).  This produces
        # unrealistically high currents because the mesh resolution
        # limits the minimum representable resistance.
        if abs(i_total) > 1.0:  # more than 1A
            v_source = max(fixed_nodes.values())
            v_ground = min(fixed_nodes.values())
            v_diff = v_source - v_ground
            if abs(v_diff) > 0.1:  # meaningful voltage difference
                r_eff = v_diff / abs(i_total)
                if r_eff < 1e-3:  # less than 1 milliohm
                    print(f"[SimSuite] WARNING: Very low effective resistance "
                          f"R_eff={r_eff*1e6:.1f} µΩ between source and ground. "
                          f"Source and load may be on the same copper pour. "
                          f"Consider placing them on different pads or different nets.")
        layer_thick_mm: dict[int, float] = {}
        for l in active_layers:
            layer_thick_mm[l.layer_id] = l.thickness_mm

        results = PIResults(
            net_name=net_name,
            n_nodes=n_active,
            voltages=solution,
            converged=converged,
            iterations=iterations,
            v_min=all_vmin,
            v_max=all_vmax,
            ir_drop_max=all_vmax - all_vmin,
            i_total=i_total,
            voltage_grid=vgrids,
            current_density=jgrids,
            source_currents=source_currents,
            load_currents=load_currents,
            kcl_error=kcl_error,
            power_dissipation=pgrids,
            temperature_grid=(
                dict(temperature_grid) if temperature_grid is not None
                else {}
            ),
            residual_norm=residual_norm,
            solver_method=solver_method,
            layer_thicknesses=layer_thick_mm,
        )

        self._results = results
        return results

    def _pad_to_node(self, px_mm: float, py_mm: float) -> int | None:
        if not self._mesh:
            return None
        i = int((px_mm - self._mesh.x0) / self._mesh.dx_mm)
        j = int((py_mm - self._mesh.y0) / self._mesh.dy_mm)
        i = max(0, min(i, self._mesh.nx - 1))
        j = max(0, min(j, self._mesh.ny - 1))
        cell_idx = i * self._mesh.ny + j
        return self._results.node_map.get(cell_idx) if self._results else None

    def _find_center_nodes(self, node_map: dict[int, int]) -> list[int]:
        if not self._mesh:
            return []
        grid = self._mesh.get_grid(self._source_layer)
        if grid is None:
            return []
        cells = [(i, j) for i in range(self._mesh.nx) for j in range(self._mesh.ny) if grid[i, j] > 0]
        if not cells:
            return []
        ci = sum(c[0] for c in cells) // len(cells)
        cj = sum(c[1] for c in cells) // len(cells)
        result = []
        for i, j in cells:
            if abs(i - ci) <= 2 and abs(j - cj) <= 2:
                cell_idx = i * self._mesh.ny + j
                if cell_idx in node_map:
                    result.append(node_map[cell_idx])
        return result

    def _find_farthest_node(self, node_map: dict[int, int]) -> int | None:
        if not self._mesh:
            return None
        grid = self._mesh.get_grid(self._source_layer)
        if grid is None:
            return None
        cells = [(i, j) for i in range(self._mesh.nx) for j in range(self._mesh.ny) if grid[i, j] > 0]
        if not cells:
            return None
        ci = sum(c[0] for c in cells) // len(cells)
        cj = sum(c[1] for c in cells) // len(cells)
        best = max(cells, key=lambda c: (c[0] - ci) ** 2 + (c[1] - cj) ** 2)
        cell_idx = best[0] * self._mesh.ny + best[1]
        return node_map.get(cell_idx)

    @property
    def results(self) -> PIResults | None:
        return self._results

    @property
    def mesh(self) -> PIMesher | None:
        return self._mesh

    @property
    def extraction(self) -> NetExtraction | None:
        return self._extraction

    # -----------------------------------------------------------------
    # Async solve helpers (run solver in background thread)
    # -----------------------------------------------------------------

    @staticmethod
    def solve_threaded(
        board,
        net_extractor,
        net_name: str,
        voltage_sources,
        current_loads,
        ground_nodes,
        voltage: float,
        cell_size_mm: float,
        source_layer=None,
        temperature_grid=None,
        on_progress=None,
        on_complete=None,
    ):
        """Run solve() in a background thread, posting progress via callbacks.

        Parameters
        ----------
        on_progress : callable(str)
            Called with status messages (e.g. "Meshing...", "Solving...").
        on_complete : callable(dict)
            Called with {'success': bool, 'results': PIResults|None, 'error': str|None}.
        Each callback is marshalled to the main thread via wx.CallAfter
        (when wx is available), so it is safe to update UI from them.
        """
        import threading

        # Lazy-import wx — only needed when solve_threaded is called from UI code
        def _call_after(fn, arg):
            """Post callback to main thread via wx, or call directly if wx unavailable."""
            try:
                import wx
                wx.CallAfter(fn, arg)
            except ImportError:
                fn(arg)

        def _worker():
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")

                    if on_progress:
                        _call_after(on_progress, "Meshing geometry...")

                    solver = PISolver(board, net_extractor, cell_size_mm=cell_size_mm,
                                      source_layer=source_layer)

                    if on_progress:
                        _call_after(on_progress, "Building conductance matrix...")

                    results = solver.solve(
                        net_name=net_name,
                        voltage_sources=voltage_sources,
                        current_loads=current_loads,
                        ground_nodes=ground_nodes,
                        voltage=voltage,
                        temperature_grid=temperature_grid,
                    )

                    if on_complete:
                        _call_after(on_complete, {
                            'success': True,
                            'results': results,
                            'solver': solver,
                            'error': None,
                        })
            except Exception as e:
                if on_complete:
                    _call_after(on_complete, {
                        'success': False,
                        'results': None,
                        'solver': None,
                        'error': str(e),
                    })

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        return t
