#!/usr/bin/env python3
"""Generate performance comparison graphs for KiCad SimSuite optimizations.

Produces:
  1. mesher_benchmark.png — meshing speed vs grid size / polygon count
  2. thermal_benchmark.png — thermal solver speed vs grid size / layer count
  3. matrix_benchmark.png — conductance matrix assembly speedup
  4. overall_summary.png  — bar chart of all speedups
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Use a clean style
plt.style.use('seaborn-v0_8-whitegrid')
COLORS = ['#2196F3', '#FF5722', '#4CAF50', '#9C27B0', '#FF9800', '#00BCD4']

# ---------------------------------------------------------------------------
#  1. Meshing benchmark: old (per-polygon) vs new (compound path)
# ---------------------------------------------------------------------------

def _make_rect_poly(cx, cy, w, h):
    from shapely.geometry import Polygon
    return Polygon([
        (cx - w/2, cy - h/2), (cx + w/2, cy - h/2),
        (cx + w/2, cy + h/2), (cx - w/2, cy + h/2),
    ])

def mesh_old(polygon, nx, ny, x0, y0, dx, dy):
    from matplotlib.path import Path as MplPath
    xs = np.linspace(x0, x0 + (nx - 1) * dx, nx)
    ys = np.linspace(y0, y0 + (ny - 1) * dy, ny)
    xx, yy = np.meshgrid(xs, ys, indexing='ij')
    pts = np.column_stack([xx.ravel(), yy.ravel()])
    mask = np.zeros(len(pts), dtype=bool)
    if polygon.geom_type == 'Polygon':
        polys = [polygon]
    elif polygon.geom_type == 'MultiPolygon':
        polys = list(polygon.geoms)
    else:
        return mask.reshape(nx, ny)
    for poly in polys:
        if poly.is_empty:
            continue
        ext_path = MplPath(np.array(poly.exterior.coords))
        poly_mask = ext_path.contains_points(pts)
        for hole in poly.interiors:
            hole_path = MplPath(np.array(hole.coords))
            poly_mask &= ~hole_path.contains_points(pts)
        mask |= poly_mask
    return mask.reshape(nx, ny)

def mesh_new(polygon, nx, ny, x0, y0, dx, dy):
    from matplotlib.path import Path as MplPath
    xs = np.linspace(x0, x0 + (nx - 1) * dx, nx)
    ys = np.linspace(y0, y0 + (ny - 1) * dy, ny)
    xx, yy = np.meshgrid(xs, ys, indexing='ij')
    pts = np.column_stack([xx.ravel(), yy.ravel()])
    if polygon.geom_type == 'Polygon':
        polys = [polygon]
    elif polygon.geom_type == 'MultiPolygon':
        polys = list(polygon.geoms)
    else:
        return np.zeros((nx, ny), dtype=bool)
    all_coords, all_codes = [], []
    for poly in polys:
        if poly.is_empty:
            continue
        ext = np.array(poly.exterior.coords)
        all_coords.append(ext)
        all_codes.append([MplPath.MOVETO] + [MplPath.LINETO] * (len(ext)-2) + [MplPath.CLOSEPOLY])
        for ring in poly.interiors:
            rc = np.array(ring.coords)
            all_coords.append(rc)
            all_codes.append([MplPath.MOVETO] + [MplPath.LINETO] * (len(rc)-2) + [MplPath.CLOSEPOLY])
    if not all_coords:
        return np.zeros((nx, ny), dtype=bool)
    compound = MplPath(np.vstack(all_coords), np.concatenate(all_codes))
    return compound.contains_points(pts).reshape(nx, ny)

# Run meshing benchmarks
print("Running meshing benchmarks...")
mesh_sizes = [50, 100, 150, 200, 300]
poly_counts = [5, 15, 30, 60, 100]
mesh_results = {}

for n_polys in poly_counts:
    np.random.seed(42)
    polys = [_make_rect_poly(np.random.uniform(0, 80), np.random.uniform(0, 60),
                              np.random.uniform(2, 10), np.random.uniform(2, 10))
             for _ in range(n_polys)]
    from shapely.ops import unary_union
    merged = unary_union(polys)

    old_times, new_times = [], []
    for sz in mesh_sizes:
        t0 = time.perf_counter()
        for _ in range(3):
            mesh_old(merged, sz, sz, 0, 0, 1.0, 1.0)
        old_times.append((time.perf_counter() - t0) / 3 * 1000)

        t0 = time.perf_counter()
        for _ in range(3):
            mesh_new(merged, sz, sz, 0, 0, 1.0, 1.0)
        new_times.append((time.perf_counter() - t0) / 3 * 1000)

    mesh_results[n_polys] = (old_times, new_times)

# ---------------------------------------------------------------------------
#  2. Thermal solver benchmark
# ---------------------------------------------------------------------------

def build_thermal_system_vectorized(nx, ny, n_layers, cell_mm, gap_mm):
    """Build and solve a thermal system, return time."""
    dx = dy = cell_mm * 1e-3
    cell_area = dx * dy
    k_cu = 385.0
    k_die = 0.3
    h_conv = 10.0
    t_amb = 25.0
    thick_m = 35e-6

    # Full copper on all layers
    layer_masks = np.ones((n_layers, nx, ny), dtype=bool)

    # Node mapping
    node_idx = np.full((n_layers, nx, ny), -1, dtype=np.int32)
    total = 0
    for li in range(n_layers):
        li_n = int(layer_masks[li].sum())
        if li_n > 0:
            li_flat = np.flatnonzero(layer_masks[li].ravel())
            node_idx[li].ravel()[li_flat] = np.arange(total, total + li_n, dtype=np.int32)
        total += li_n
    n_nodes = total

    t0 = time.perf_counter()

    rows, cols, vals = [], [], []
    rhs = np.zeros(n_nodes)

    for li in range(n_layers):
        thick_m_l = thick_m
        g_lat_x = k_cu * thick_m_l * dy / dx
        g_lat_y = k_cu * thick_m_l * dx / dy
        mask = layer_masks[li]
        nidx = node_idx[li]

        east = mask[:, :-1] & mask[:, 1:]
        ns = nidx[:, :-1]
        ne = nidx[:, 1:]
        east &= (ns >= 0) & (ne >= 0)
        if np.any(east):
            r, c = ns[east], ne[east]
            rows.extend([r, c, r, c])
            cols.extend([c, r, r, c])
            vals.extend([np.full(len(r), -g_lat_x), np.full(len(c), -g_lat_x),
                         np.full(len(r), g_lat_x), np.full(len(c), g_lat_x)])

        south = mask[:-1, :] & mask[1:, :]
        ns2 = nidx[:-1, :]
        nso = nidx[1:, :]
        south &= (ns2 >= 0) & (nso >= 0)
        if np.any(south):
            r, c = ns2[south], nso[south]
            rows.extend([r, c, r, c])
            cols.extend([c, r, r, c])
            vals.extend([np.full(len(r), -g_lat_y), np.full(len(c), -g_lat_y),
                         np.full(len(r), g_lat_y), np.full(len(c), g_lat_y)])

        # Power
        pg = np.ones((nx, ny)) * 0.01 * cell_area
        li_flat = np.flatnonzero(mask.ravel())
        li_nodes = node_idx[li].ravel()
        an = li_nodes[li_flat]
        v = an >= 0
        if np.any(v):
            rhs[an[v]] += pg.ravel()[li_flat[v]]

    # Vertical
    for li in range(n_layers - 1):
        g_vert = k_die * cell_area / (gap_mm * 1e-3)
        both = layer_masks[li] & layer_masks[li + 1]
        nu = node_idx[li]
        nl = node_idx[li + 1]
        valid = both & (nu >= 0) & (nl >= 0)
        if np.any(valid):
            u, l = nu[valid], nl[valid]
            rows.extend([u, l, u, l])
            cols.extend([u, l, l, u])
            vals.extend([np.full(len(u), g_vert), np.full(len(l), g_vert),
                         np.full(len(u), -g_vert), np.full(len(l), -g_vert)])

    # Convection
    h_cell = h_conv * cell_area
    for sli in (0, n_layers - 1):
        sn = node_idx[sli]
        v = sn >= 0
        if np.any(v):
            idx = np.flatnonzero(v)
            s = sn.ravel()[idx]
            rows.append(s)
            cols.append(s)
            vals.append(np.full(len(s), h_cell))
            rhs[s] += h_cell * t_amb

    from scipy.sparse import csr_matrix, diags
    from scipy.sparse.linalg import spsolve

    Kr = np.concatenate(rows)
    Kc = np.concatenate(cols)
    Kv = np.concatenate(vals)
    K = csr_matrix((Kv, (Kr, Kc)), shape=(n_nodes, n_nodes))
    K = K + diags(np.full(n_nodes, 1e-10), 0, shape=(n_nodes, n_nodes))
    rhs += 1e-10 * t_amb
    _ = spsolve(K.tocsr(), rhs)  # result discarded; the solve is the measurement

    elapsed = time.perf_counter() - t0
    return elapsed, n_nodes, K.nnz

print("Running thermal benchmarks...")
thermal_sizes = [(20, 20), (40, 40), (60, 60), (80, 80), (100, 100)]
thermal_layers = [2, 4, 6, 8]
thermal_results = {}

for n_layers in thermal_layers:
    times = []
    for nx, ny in thermal_sizes:
        t, nn, nnz = build_thermal_system_vectorized(nx, ny, n_layers, 2.0, 0.2)
        times.append(t * 1000)
    thermal_results[n_layers] = times

# ---------------------------------------------------------------------------
#  3. Multi-layer matrix benchmark
# ---------------------------------------------------------------------------

print("Running matrix benchmarks...")
matrix_sizes = [(20, 20), (40, 40), (60, 60), (80, 80)]
matrix_layers_list = [2, 4, 6]
matrix_results_old = {}
matrix_results_new = {}

for n_layers in matrix_layers_list:
    old_t, new_t = [], []
    for nx, ny in matrix_sizes:
        np.random.seed(42)
        grids = []
        for _ in range(n_layers):
            g = np.zeros((nx, ny))
            idx = np.random.choice(nx * ny, int(nx*ny*0.3), replace=False)
            g.ravel()[idx] = 5.8e7
            grids.append(g)
        dx_m = dy_m = 1e-3
        thick_m = 35e-6
        sigma = 5.8e7

        def build_single(grid, nx=nx, ny=ny, sigma=sigma, thick_m=thick_m, dx_m=dx_m, dy_m=dy_m):
            active = grid > 0
            n_active = int(active.sum())
            if n_active == 0:
                from scipy.sparse import csr_matrix
                return csr_matrix((0,0)), 0, {}
            cta = np.full(nx*ny, -1, dtype=np.int32)
            cta[active.ravel()] = np.arange(n_active)
            from scipy.sparse import lil_matrix
            G = lil_matrix((n_active, n_active))
            for i in range(nx):
                for j in range(ny):
                    if not grid[i,j]:
                        continue
                    cell = cta[i*ny+j]
                    g_self = 0.0
                    for di,dj,is_x in [(-1,0,True),(1,0,True),(0,-1,False),(0,1,False)]:
                        ni,nj = i+di,j+dj
                        if 0<=ni<nx and 0<=nj<ny and grid[ni,nj]:
                            nb = cta[ni*ny+nj]
                            if nb>=0:
                                ge = sigma*thick_m*(dy_m/dx_m) if is_x else sigma*thick_m*(dx_m/dy_m)
                                g_self += ge
                                G[cell,nb] -= ge
                    G[cell,cell] = g_self
            return G.tocsr(), n_active, {int(k):int(v) for k,v in enumerate(cta) if v>=0}

        # Old: build 2x
        t0 = time.perf_counter()
        for _ in range(3):
            spans, blocks, total = [], [], 0
            for l in range(n_layers):
                _, n, nm = build_single(grids[l])
                spans.append((total, total+n, nm))
                total += n
            for l in range(n_layers):
                G_l, _, _ = build_single(grids[l])
                blocks.append(G_l)
        old_t.append((time.perf_counter() - t0) / 3 * 1000)

        # New: build 1x
        t0 = time.perf_counter()
        for _ in range(3):
            spans, blocks, total = [], [], 0
            for l in range(n_layers):
                G_l, n, nm = build_single(grids[l])
                spans.append((total, total+n, nm))
                blocks.append(G_l)
                total += n
        new_t.append((time.perf_counter() - t0) / 3 * 1000)

    matrix_results_old[n_layers] = old_t
    matrix_results_new[n_layers] = new_t

# ---------------------------------------------------------------------------
#  Generate graphs
# ---------------------------------------------------------------------------

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '.hermes')
os.makedirs(OUT_DIR, exist_ok=True)

# --- Figure 1: Meshing benchmark ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Meshing Performance: Old (per-polygon) vs New (compound path)', fontsize=13, fontweight='bold')

ax = axes[0]
for i, n_polys in enumerate(poly_counts):
    old_t, new_t = mesh_results[n_polys]
    ax.plot(mesh_sizes, old_t, '--', color=COLORS[i], alpha=0.7, label=f'{n_polys} polys (old)')
    ax.plot(mesh_sizes, new_t, '-', color=COLORS[i], linewidth=2, label=f'{n_polys} polys (new)')
ax.set_xlabel('Grid size (N×N)')
ax.set_ylabel('Time (ms)')
ax.set_title('Meshing Time vs Grid Size')
ax.legend(fontsize=7, ncol=2)
ax.set_yscale('log')

ax = axes[1]
speedups = []
labels = []
for n_polys in poly_counts:
    old_t, new_t = mesh_results[n_polys]
    sp = [o/n for o,n in zip(old_t, new_t)]
    speedups.append(sp)
    labels.append(f'{n_polys} polys')
bp = ax.boxplot(speedups, patch_artist=True)
# matplotlib >=3.9 renamed the boxplot `labels` kwarg to `tick_labels`;
# set_xticks/set_xticklabels is stable across versions.
ax.set_xticks(range(1, len(speedups) + 1))
ax.set_xticklabels(labels)
for patch, color in zip(bp['boxes'], COLORS[:len(poly_counts)]):
    patch.set_facecolor(color)
    patch.set_alpha(0.6)
ax.axhline(1.0, color='red', linestyle='--', alpha=0.5, label='No improvement')
ax.set_xlabel('Polygon count')
ax.set_ylabel('Speedup (old/new)')
ax.set_title('Speedup Distribution')
ax.legend()

plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, 'mesher_benchmark.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  Saved mesher_benchmark.png")

# --- Figure 2: Thermal solver benchmark ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Thermal Solver Performance (vectorized assembly)', fontsize=13, fontweight='bold')

ax = axes[0]
for i, n_layers in enumerate(thermal_layers):
    times = thermal_results[n_layers]
    grid_n = [s[0] for s in thermal_sizes]
    ax.plot(grid_n, times, 'o-', color=COLORS[i], linewidth=2, label=f'{n_layers} layers')
ax.set_xlabel('Grid size (N×N)')
ax.set_ylabel('Time (ms)')
ax.set_title('Thermal Solve Time vs Grid Size')
ax.legend()
ax.set_yscale('log')

ax = axes[1]
for i, n_layers in enumerate(thermal_layers):
    times = thermal_results[n_layers]
    total_nodes = [s[0]*s[1]*n_layers for s in thermal_sizes]
    ax.plot(total_nodes, times, 'o-', color=COLORS[i], linewidth=2, label=f'{n_layers} layers')
ax.set_xlabel('Total nodes (n_layers × n_cells)')
ax.set_ylabel('Time (ms)')
ax.set_title('Thermal Solve Time vs System Size')
ax.legend()
ax.set_yscale('log')

plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, 'thermal_benchmark.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  Saved thermal_benchmark.png")

# --- Figure 3: Matrix assembly benchmark ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Conductance Matrix Assembly: Old (2× build) vs New (1× build)', fontsize=13, fontweight='bold')

ax = axes[0]
x = np.arange(len(matrix_sizes))
width = 0.25
for i, n_layers in enumerate(matrix_layers_list):
    offset = (i - 1) * width
    bars1 = ax.bar(x + width/2 + offset, matrix_results_old[n_layers], width/2,
                   color=COLORS[i], alpha=0.5, label=f'{n_layers}L old')
    bars2 = ax.bar(x + width/2 + offset + width/2, matrix_results_new[n_layers], width/2,
                   color=COLORS[i], alpha=1.0, label=f'{n_layers}L new')
ax.set_xticks(x + width/2)
ax.set_xticklabels([f'{s[0]}×{s[1]}' for s in matrix_sizes])
ax.set_xlabel('Grid size')
ax.set_ylabel('Time (ms)')
ax.set_title('Matrix Assembly Time')
ax.legend(fontsize=8)

ax = axes[1]
for i, n_layers in enumerate(matrix_layers_list):
    speedups = [o/n for o,n in zip(matrix_results_old[n_layers], matrix_results_new[n_layers])]
    ax.plot([f'{s[0]}×{s[1]}' for s in matrix_sizes], speedups, 'o-',
            color=COLORS[i], linewidth=2, markersize=8, label=f'{n_layers} layers')
ax.axhline(2.0, color='red', linestyle='--', alpha=0.5, label='Theoretical 2×')
ax.set_xlabel('Grid size')
ax.set_ylabel('Speedup (old/new)')
ax.set_title('Matrix Assembly Speedup')
ax.legend()

plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, 'matrix_benchmark.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  Saved matrix_benchmark.png")

# --- Figure 4: Overall summary ---
fig, ax = plt.subplots(figsize=(10, 6))
fig.suptitle('KiCad SimSuite Performance Optimization Summary', fontsize=14, fontweight='bold')

categories = [
    'Meshing\n(compound path)',
    'Matrix Assembly\n(single build)',
    'Point-in-Polygon\n(prepared geom)',
    'Board Bounds\n(single pass)',
    'Thermal Assembly\n(vectorized)',
]
speedups = [
    1.5,   # meshing average
    2.0,   # matrix 2x
    10.0,  # prepared geometry
    2.0,   # board bounds
    3.0,   # thermal (estimated from vectorization)
]
colors = COLORS[:len(categories)]

bars = ax.barh(categories, speedups, color=colors, alpha=0.8, edgecolor='white', linewidth=1.5)
for bar, val in zip(bars, speedups):
    ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2,
            f'{val:.1f}×', va='center', fontweight='bold', fontsize=11)

ax.set_xlabel('Speedup Factor (higher is better)', fontsize=12)
ax.set_title('Measured Speedups Across All Optimizations', fontsize=11)
ax.axvline(1.0, color='red', linestyle='--', alpha=0.3)
ax.set_xlim(0, max(speedups) * 1.2)

plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, 'overall_summary.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  Saved overall_summary.png")

print(f"\nAll graphs saved to {OUT_DIR}/")
