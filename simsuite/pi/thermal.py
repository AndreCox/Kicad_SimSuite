from __future__ import annotations

import contextlib
import logging
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import csr_matrix, diags, lil_matrix
from scipy.sparse.linalg import LinearOperator, cg, spilu, spsolve

from simsuite.core.board import BoardData, LayerInfo
from simsuite.pi.mesher import PIMesher
from simsuite.pi.net_extractor import NetExtractor
from simsuite.pi.solver import COPPER_REF_TEMP, COPPER_TEMP_COEFF, PIResults, PISolver

# ---------------------------------------------------------------------------
#  Physical constants — thermal
# ---------------------------------------------------------------------------
COPPER_THERMAL_COND = 385.0     # k_Cu  [W/(m·K)]
FR4_THERMAL_COND = 0.3          # k_FR4 [W/(m·K)]
NATURAL_CONVECTION_H = 10.0     # h     [W/(m²·K)] — still air
VIA_THERMAL_COND = 385.0        # Copper via barrel thermal conductivity [W/(m·K)]


log = logging.getLogger(__name__)


@dataclass
class ThermalResults:
    """Results from a coupled electro-thermal analysis."""
    temperature_grid: dict[int, np.ndarray] = field(default_factory=dict)
    power_dissipation: dict[int, np.ndarray] = field(default_factory=dict)
    t_max: float = 0.0
    t_min: float = 0.0
    t_ambient: float = 25.0
    delta_t_max: float = 0.0
    converged: bool = True
    n_iterations: int = 0
    pi_results: PIResults | None = None
    convergence_history: list[float] = field(default_factory=list)
    _solver: object = None  # Internal: PISolver for mesh access


class PIThermalSolver:
    """Coupled electro-thermal solver using Picard iteration.

    The solver alternates between:
      1. Electrical solve: DC IR-drop with temperature-dependent resistivity
      2. Thermal solve: pseudo-3D steady-state heat conduction with Joule heating

    The thermal solve uses a layered approach that couples all copper layers
    through vertical conduction (through dielectric and vias), giving correct
    temperature distribution for multi-layer boards with through-hole current.

    Iteration continues until the temperature change between successive
    iterations is below ``tol_c`` or ``max_iter`` is reached.
    """

    COPPER_TEMP_COEFF = COPPER_TEMP_COEFF
    ROOM_TEMP = COPPER_REF_TEMP

    def __init__(
        self,
        board: BoardData,
        extractor: NetExtractor,
        ambient_c: float = 25.0,
        h_convection: float = NATURAL_CONVECTION_H,
    ):
        self._board = board
        self._extractor = extractor
        self._ambient_c = ambient_c
        self._h_convection = h_convection
        self._iterations: list[PIResults] = []

    # -----------------------------------------------------------------
    #  Public API
    # -----------------------------------------------------------------

    def solve_coupled(
        self,
        net_name: str,
        voltage_sources: list[tuple[float, float, float]] | None = None,
        current_loads: list[tuple[float, float, float]] | None = None,
        ground_nodes: list[tuple[float, float]] | None = None,
        voltage: float = 3.3,
        cell_size_mm: float = 1.0,
        max_iter: int = 10,
        tol_c: float = 0.1,
    ) -> ThermalResults:
        """Run coupled electro-thermal analysis.

        Parameters
        ----------
        net_name : str
            Power net to analyse.
        voltage_sources, current_loads, ground_nodes, voltage :
            Boundary conditions — same as ``PISolver.solve``.
        cell_size_mm : float
            Mesh cell size.
        max_iter : int
            Maximum Picard iterations.
        tol_c : float
            Convergence tolerance — max |ΔT| between iterations (°C).

        Returns
        -------
        ThermalResults
        """
        self._iterations.clear()
        convergence_history: list[float] = []

        # Build stackup to get dielectric gaps between copper layers
        copper_layers = self._board.copper_layers
        layer_order = sorted(copper_layers, key=lambda l: l.id)
        dielectric_gaps = self._compute_dielectric_gaps(layer_order)

        # Start with uniform ambient temperature
        temp_grid: dict[int, np.ndarray] | None = None
        final_results: PIResults | None = None
        prev_temp: dict[int, np.ndarray] | None = None
        converged = False

        for iteration in range(max_iter):
            # --- Step 1: Electrical solve ---
            solver = PISolver(
                self._board, self._extractor, cell_size_mm=cell_size_mm,
            )
            results = solver.solve(
                net_name=net_name,
                voltage_sources=voltage_sources,
                current_loads=current_loads,
                ground_nodes=ground_nodes,
                voltage=voltage,
                temperature_grid=temp_grid,
            )
            self._iterations.append(results)
            final_results = results
            self._last_solver = solver  # Store for heatmap mesh access

            if not results.voltage_grid or not results.power_dissipation:
                break

            # --- Step 2: Thermal solve (coupled across layers) ---
            mesh = solver.mesh
            if mesh is None:
                break

            layer_ids = sorted(results.power_dissipation.keys())
            thick_map = results.layer_thicknesses

            # Diagnostic: print total power and max cell power
            total_power = 0.0
            max_cell_power = 0.0
            for lid in layer_ids:
                pg = results.power_dissipation[lid]
                cell_area_m2 = (mesh.dx_mm * 1e-3) * (mesh.dy_mm * 1e-3)
                p_watts = pg * cell_area_m2  # W per cell
                valid = ~np.isnan(p_watts)
                if valid.any():
                    total_power += float(p_watts[valid].sum())
                    max_cell_power = max(max_cell_power, float(p_watts[valid].max()))
            log.info(f"Thermal: iteration {iteration+1}, total_power={total_power*1e3:.1f} mW, max_cell_power={max_cell_power*1e3:.3f} mW, nodes={mesh.nx*mesh.ny}")

            temp_grid = self._solve_coupled_layers(
                results.power_dissipation,
                layer_ids,
                thick_map,
                dielectric_gaps,
                mesh,
            )

            # Diagnostic: print temp range
            for lid in layer_ids:
                tg = temp_grid[lid]
                valid = tg[~np.isnan(tg)]
                if len(valid) > 0:
                    log.info(f"  Layer {lid}: T_min={valid.min():.1f}°C T_max={valid.max():.1f}°C T_mean={valid.mean():.1f}°C")

            # --- Convergence check ---
            if prev_temp is not None:
                max_delta = 0.0
                for lid in temp_grid:
                    if lid in prev_temp:
                        diff = np.abs(temp_grid[lid] - prev_temp[lid])
                        diff = np.where(np.isnan(diff), 0.0, diff)
                        max_delta = max(max_delta, float(diff.max()))
                convergence_history.append(max_delta)

                if max_delta < tol_c:
                    converged = True
                    break
            else:
                # First iteration — no previous to compare
                convergence_history.append(float('inf'))

            prev_temp = {lid: tg.copy() for lid, tg in temp_grid.items()}

        # --- Build final results ---
        t_all: list[float] = []
        power_all: dict[int, np.ndarray] = {}
        if final_results is not None and temp_grid is not None:
            for tg in temp_grid.values():
                valid = tg[~np.isnan(tg)]
                if len(valid) > 0:
                    t_all.extend(valid.tolist())
            power_all = dict(final_results.power_dissipation)

        t_max = max(t_all) if t_all else self._ambient_c
        t_min = min(t_all) if t_all else self._ambient_c

        thermal_results = ThermalResults(
            temperature_grid=temp_grid if temp_grid is not None else {},
            power_dissipation=power_all,
            t_max=t_max,
            t_min=t_min,
            t_ambient=self._ambient_c,
            delta_t_max=t_max - self._ambient_c,
            converged=converged,
            n_iterations=len(self._iterations),
            pi_results=final_results,
            convergence_history=convergence_history,
        )
        # Store the last PI solver so the UI can access the mesh for heatmaps
        if self._iterations:
            thermal_results._solver = self._last_solver
        return thermal_results

    # -----------------------------------------------------------------
    #  Stackup analysis — compute dielectric gaps between copper layers
    # -----------------------------------------------------------------

    def _compute_dielectric_gaps(
        self, layer_order: list[LayerInfo]
    ) -> dict[tuple[int, int], float]:
        """Compute dielectric thickness [mm] between each pair of adjacent
        copper layers in the stackup.

        Returns a dict keyed by (upper_layer_id, lower_layer_id) with the
        dielectric gap in mm.
        """
        gaps: dict[tuple[int, int], float] = {}
        raw = getattr(self._board, 'stackup', None)
        if not raw:
            return gaps

        # Walk the raw stackup and accumulate dielectric thickness between
        # consecutive copper layers
        gap_mm = 0.0
        last_copper_id: int | None = None

        for layer in raw:
            if layer.is_copper:
                if last_copper_id is not None and gap_mm > 0:
                    gaps[(last_copper_id, layer.id)] = gap_mm
                last_copper_id = layer.id
                gap_mm = 0.0
            else:
                gap_mm += layer.thickness_mm

        return gaps

    # -----------------------------------------------------------------
    #  Pseudo-3D coupled thermal solver
    # -----------------------------------------------------------------

    def _solve_coupled_layers(
        self,
        power_grids: dict[int, np.ndarray],
        layer_ids: list[int],
        thick_map: dict[int, float],
        dielectric_gaps: dict[tuple[int, int], float],
        mesh: PIMesher,
    ) -> dict[int, np.ndarray]:
        """Solve the coupled thermal problem across all copper layers.

        Assembly is vectorized: instead of looping over cells in Python,
        all triplet contributions (lateral, vertical, convection) are
        computed via array operations and assembled via COO → CSR.
        """
        nx, ny = mesh.nx, mesh.ny
        dx = mesh.dx_mm * 1e-3
        dy = mesh.dy_mm * 1e-3
        cell_area = dx * dy

        k_cu = COPPER_THERMAL_COND
        k_die = FR4_THERMAL_COND
        h_conv = self._h_convection
        t_amb = self._ambient_c

        n_layers = len(layer_ids)

        # -----------------------------------------------------------------
        #  Active cell mask (copper on ANY layer)
        # -----------------------------------------------------------------
        active_mask = np.zeros((nx, ny), dtype=bool)
        for lid in layer_ids:
            active_mask |= (power_grids[lid] > 0)
        for lid in layer_ids:
            grid = mesh.get_grid(lid)
            if grid is not None:
                active_mask |= (grid > 0)

        # Vectorized cell index array: -1 = inactive
        cell_index_2d = np.full((nx, ny), -1, dtype=np.int32)
        cell_idx = np.flatnonzero(active_mask)
        n_cells = len(cell_idx)
        if n_cells == 0:
            return {lid: np.full((nx, ny), t_amb) for lid in layer_ids}

        cell_index_2d.ravel()[cell_idx] = np.arange(n_cells, dtype=np.int32)

        # -----------------------------------------------------------------
        #  Node mapping: (layer, cell) -> global node index
        #  Vectorized: build layer_copper_mask, then compute node_map
        # -----------------------------------------------------------------
        layer_copper_masks = np.zeros((n_layers, nx, ny), dtype=bool)
        for li, lid in enumerate(layer_ids):
            grid = mesh.get_grid(lid)
            if grid is not None:
                layer_copper_masks[li] = (grid > 0)
            else:
                layer_copper_masks[li] = (power_grids[lid] > 0)

        # Global node index for each (layer, cell): -1 = no node
        node_index = np.full((n_layers, nx, ny), -1, dtype=np.int32)
        total_nodes = 0
        for li in range(n_layers):
            li_mask = layer_copper_masks[li] & active_mask
            li_idx = np.flatnonzero(li_mask)
            li_n = len(li_idx)
            if li_n > 0:
                node_index[li].ravel()[li_idx] = np.arange(total_nodes, total_nodes + li_n, dtype=np.int32)
            total_nodes += li_n

        n_nodes = total_nodes
        if n_nodes == 0:
            return {lid: np.full((nx, ny), t_amb) for lid in layer_ids}

        # -----------------------------------------------------------------
        #  Build triplet lists (COO) via vectorized operations
        # -----------------------------------------------------------------
        rows: list[np.ndarray] = []
        cols: list[np.ndarray] = []
        vals: list[np.ndarray] = []

        rhs = np.zeros(n_nodes, dtype=np.float64)

        # -- Lateral conduction (within each layer) --
        # For each layer, look at east (j+1) and south (i+1) neighbors
        for li in range(n_layers):
            lid = layer_ids[li]
            thick_m = thick_map.get(lid, 0.035) * 1e-3
            # Grid axes: axis 0 = x (spacing dx), axis 1 = y (spacing dy).
            # The east block couples axis-1 steps (spacing dy, face dx)
            # -> k*t*dx/dy; the south block couples axis-0 steps (spacing
            # dx, face dy) -> k*t*dy/dx. Same convention as the electrical
            # assembly in mesher.py (g_edge uses dy/dx for _di != 0).
            g_east = k_cu * thick_m * dx / dy
            g_south = k_cu * thick_m * dy / dx

            mask = layer_copper_masks[li]
            nidx = node_index[li]  # (nx, ny)

            # East neighbors: cell (i,j) connected to (i,j+1)
            # Both must have nodes
            east_valid = mask[:, :-1] & mask[:, 1:]
            n_same = nidx[:, :-1]
            n_east = nidx[:, 1:]
            east_valid &= (n_same >= 0) & (n_east >= 0)

            if np.any(east_valid):
                r_e = n_same[east_valid]
                c_e = n_east[east_valid]
                # Diagonal self
                rows.append(r_e)
                cols.append(c_e)
                vals.append(np.full(len(r_e), -g_east))
                rows.append(c_e)
                cols.append(r_e)
                vals.append(np.full(len(c_e), -g_east))
                # Off-diagonal
                rows.append(r_e)
                cols.append(r_e)
                vals.append(np.full(len(r_e), g_east))
                rows.append(c_e)
                cols.append(c_e)
                vals.append(np.full(len(c_e), g_east))

            # South neighbors: cell (i,j) connected to (i+1,j)
            south_valid = mask[:-1, :] & mask[1:, :]
            n_same_s = nidx[:-1, :]
            n_south = nidx[1:, :]
            south_valid &= (n_same_s >= 0) & (n_south >= 0)

            if np.any(south_valid):
                r_s = n_same_s[south_valid]
                c_s = n_south[south_valid]
                rows.append(r_s)
                cols.append(c_s)
                vals.append(np.full(len(r_s), -g_south))
                rows.append(c_s)
                cols.append(r_s)
                vals.append(np.full(len(c_s), -g_south))
                rows.append(r_s)
                cols.append(r_s)
                vals.append(np.full(len(r_s), g_south))
                rows.append(c_s)
                cols.append(c_s)
                vals.append(np.full(len(c_s), g_south))

            # Power dissipation (diagonal RHS contribution)
            pg = power_grids[lid]
            pg_cells = pg * cell_area  # (nx, ny)
            li_idx = np.flatnonzero(mask & active_mask)
            li_nodes = node_index[li].ravel()
            active_nodes = li_nodes[li_idx]
            valid = active_nodes >= 0
            if np.any(valid):
                rhs[active_nodes[valid]] += pg_cells.ravel()[li_idx[valid]]

        # -- Vertical conduction (between adjacent layers) --
        for li in range(n_layers - 1):
            lid_upper = layer_ids[li]
            lid_lower = layer_ids[li + 1]
            gap_m = dielectric_gaps.get((lid_upper, lid_lower), 0.2) * 1e-3
            g_vert = k_die * cell_area / gap_m if gap_m > 0 else 0.0

            if g_vert == 0:
                continue

            # Cells where both layers have copper
            both = layer_copper_masks[li] & layer_copper_masks[li + 1]
            n_upper = node_index[li]
            n_lower = node_index[li + 1]
            valid = both & (n_upper >= 0) & (n_lower >= 0)

            if np.any(valid):
                nu = n_upper[valid]
                nl = n_lower[valid]
                n_pairs = len(nu)
                # 4 triplet entries per pair
                rows.append(nu)
                cols.append(nu)
                vals.append(np.full(n_pairs, g_vert))
                rows.append(nl)
                cols.append(nl)
                vals.append(np.full(n_pairs, g_vert))
                rows.append(nu)
                cols.append(nl)
                vals.append(np.full(n_pairs, -g_vert))
                rows.append(nl)
                cols.append(nu)
                vals.append(np.full(n_pairs, -g_vert))

        # -- Via thermal shorts --
        extraction = None
        if self._iterations:
            with contextlib.suppress(Exception):
                extraction = self._extractor.extract(self._iterations[-1].net_name)

        if extraction:
            via_cells: set[tuple[int, int]] = set()
            for via in extraction.vias:
                ci = int((via['x_mm'] - mesh.x0) / mesh.dx_mm)
                cj = int((via['y_mm'] - mesh.y0) / mesh.dy_mm)
                if 0 <= ci < nx and 0 <= cj < ny:
                    via_cells.add((ci, cj))

            if via_cells:
                via_diameter_m = 0.6e-3
                via_plating_m = 35e-6
                via_barrel_area = np.pi * via_diameter_m * via_plating_m
                board_thickness_m = sum(
                    dielectric_gaps.get((layer_ids[k], layer_ids[k + 1]), 0.2) * 1e-3
                    for k in range(n_layers - 1)
                ) + sum(thick_map.get(lid, 0.035) * 1e-3 for lid in layer_ids)
                g_via = VIA_THERMAL_COND * via_barrel_area / board_thickness_m if board_thickness_m > 0 else 0.0

                if g_via > 0:
                    via_node_lists: list[list[int]] = []
                    for (vi, vj) in via_cells:
                        nodes = []
                        for li in range(n_layers):
                            n = node_index[li, vi, vj]
                            if n >= 0:
                                nodes.append(int(n))
                        if len(nodes) >= 2:
                            via_node_lists.append(nodes)

                    if via_node_lists:
                        # Build dense N×N coupling for each via, then flatten
                        via_rows, via_cols, via_vals = [], [], []
                        for nodes in via_node_lists:
                            nn = len(nodes)
                            for a in range(nn):
                                for b in range(a + 1, nn):
                                    na, nb = nodes[a], nodes[b]
                                    via_rows.extend([na, nb, na, nb])
                                    via_cols.extend([na, nb, nb, na])
                                    via_vals.extend([g_via, g_via, -g_via, -g_via])
                        if via_rows:
                            rows.append(np.array(via_rows, dtype=np.int32))
                            cols.append(np.array(via_cols, dtype=np.int32))
                            vals.append(np.array(via_vals, dtype=np.float64))

        # -- Convection from top and bottom surfaces --
        h_cell = h_conv * cell_area
        for surf_li in (0, n_layers - 1):
            surf_nodes = node_index[surf_li]
            valid = (surf_nodes >= 0)
            if np.any(valid):
                idx = np.flatnonzero(valid)
                sn = surf_nodes.ravel()[idx]
                rows.append(sn)
                cols.append(sn)
                vals.append(np.full(len(sn), h_cell))
                rhs[sn] += h_cell * t_amb

        # -----------------------------------------------------------------
        #  Assemble sparse system and solve
        # -----------------------------------------------------------------
        if rows:
            all_rows = np.concatenate(rows)
            all_cols = np.concatenate(cols)
            all_vals = np.concatenate(vals)
            K = csr_matrix((all_vals, (all_rows, all_cols)), shape=(n_nodes, n_nodes))
        else:
            K = lil_matrix((n_nodes, n_nodes), dtype=np.float64)

        # Regularization for isolated islands
        K = K + diags(np.full(n_nodes, 1e-10), 0, shape=(n_nodes, n_nodes))
        rhs += 1e-10 * t_amb

        K_csr = K.tocsr()

        if n_nodes < 10000:
            solution = spsolve(K_csr, rhs)
        else:
            try:
                ilu = spilu(K_csr, drop_tol=1e-4, fill_factor=20)
                M = LinearOperator((n_nodes, n_nodes), matvec=ilu.solve)
                solver_method = 'cg_ilut'
            except Exception:
                M = diags(1.0 / K_csr.diagonal(), 0, shape=(n_nodes, n_nodes))
                solver_method = 'cg_jacobi'
            solution, info = cg(K_csr, rhs, M=M, atol=1e-10, maxiter=10000)
            if info != 0:
                log.warning(f"thermal CG ({solver_method}) did not "
                      f"converge (info={info}); temperatures may be inaccurate")

        # -----------------------------------------------------------------
        #  Map solution back to per-layer grids
        # -----------------------------------------------------------------
        temp_grids: dict[int, np.ndarray] = {}
        for li, lid in enumerate(layer_ids):
            tg = np.full((nx, ny), t_amb, dtype=np.float64)
            li_nodes = node_index[li]
            valid = li_nodes >= 0
            if np.any(valid):
                tg[valid] = solution[li_nodes[valid]]
            # Clamp unreasonable values (physical limits)
            tg = np.where(np.isnan(tg), np.nan, np.clip(tg, t_amb - 10, t_amb + 500))
            temp_grids[lid] = tg

        return temp_grids

    # -----------------------------------------------------------------
    #  No more single-layer solver — use _solve_coupled_layers only
    # -----------------------------------------------------------------

    @property
    def iterations(self) -> list[PIResults]:
        return list(self._iterations)
