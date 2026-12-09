/**
 * FastSolver — C++ accelerated backend for KiCad SimSuite PI solver.
 *
 * Implements:
 *   1. Grid point-in-polygon testing (multi-threaded via OpenMP)
 *   2. Sparse conductance matrix assembly for single-layer (multi-threaded)
 *   3. Dense direct solve via Eigen SparseLU (fallback for small systems)
 *
 * NOTE: multi-layer conductance assembly is intentionally NOT here. It is
 * handled by mesher._build_multi_layer_matrix_impl() in Python, which
 * couples actual via positions. A former C++ multi-layer stub connected
 * the first active cell of adjacent layers instead of via positions and
 * was removed as dead code — do not re-add it without proper via coupling.
 *
 * Build:  cmake -B build && cmake --build build
 * Usage:  from simsuite.pi.native import _fast_solver
 */

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <vector>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <unordered_map>
#include <mutex>
#include <atomic>

#ifdef _OPENMP
#include <omp.h>
#endif

// Use Eigen for sparse matrix operations (header-only, bundled)
// We'll use a minimal triplet-list approach compatible with scipy
#include <Eigen/Sparse>
#include <Eigen/SparseLU>

namespace py = pybind11;
using std::vector;
using std::pair;

// ---------------------------------------------------------------------------
//  MultiPolygon data
// ---------------------------------------------------------------------------

/// Ray-casting point-in-polygon test.
/// Ray-casting point-in-polygon test (pair<double,double> overload).
static bool point_in_ring(double px, double py,
                          const vector<pair<double, double>>& ring) {
    bool inside = false;
    size_t n = ring.size();
    for (size_t i = 0, j = n - 1; i < n; j = i++) {
        double xi = ring[i].first,  yi = ring[i].second;
        double xj = ring[j].first,  yj = ring[j].second;
        if (((yi > py) != (yj > py)) &&
            (px < (xj - xi) * (py - yi) / (yj - yi) + xi)) {
            inside = !inside;
        }
    }
    return inside;
}

// Boundary-membership tolerance for the closed-exterior rule (mm).
// Mirrors masking.py::_BOUNDARY_TOL_MM — the C++ rasterizer must not
// drift from the Python reference (simsuite/pi/masking.py).
static constexpr double BOUNDARY_TOL_MM = 1e-9;

/// Squared distance from (px,py) to the segment a->b.
static double dist_seg_sq(double px, double py,
                          double ax, double ay, double bx, double by) {
    double dx = bx - ax, dy = by - ay;
    double len2 = dx * dx + dy * dy;
    double t = 0.0;
    if (len2 > 0.0) {
        t = ((px - ax) * dx + (py - ay) * dy) / len2;
        if (t < 0.0) t = 0.0;
        else if (t > 1.0) t = 1.0;
    }
    double cx = ax + t * dx - px;
    double cy = ay + t * dy - py;
    return cx * cx + cy * cy;
}

/// True if (px,py) lies on any segment of the ring (within BOUNDARY_TOL_MM).
/// Ray-casting containment is boundary-arbitrary; this exact distance test
/// is what gives the CLOSED-exterior semantics of masking.py.
static bool on_ring(double px, double py,
                    const vector<pair<double, double>>& ring) {
    size_t n = ring.size();
    if (n < 2) return false;
    double tol2 = BOUNDARY_TOL_MM * BOUNDARY_TOL_MM;
    for (size_t i = 0, j = n - 1; i < n; j = i++) {
        if (dist_seg_sq(px, py, ring[j].first, ring[j].second,
                        ring[i].first, ring[i].second) < tol2) {
            return true;
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
//  External ring data for multiple polygons (MultiPolygon support)
// ---------------------------------------------------------------------------

struct MPData {
    // Each exterior is a list of (x, y) tuples
    // Each holes entry is a list of rings, each ring a list of (x, y) tuples
    vector<vector<pair<double, double>>> exteriors;
    vector<vector<vector<pair<double, double>>>> all_holes;

    // Convenience: add a polygon from a flat list of (x,y) exterior coords
    // and a list of hole rings
    void add_polygon(const vector<pair<double, double>>& exterior,
                     const vector<vector<pair<double, double>>>& holes = {}) {
        exteriors.push_back(exterior);
        all_holes.push_back(holes);
    }
};

/// Faithful mirror of simsuite/pi/masking.py::copper_mask semantics:
/// copper = CLOSED exterior minus OPEN interiors.
///   pass 1 (additive over polygons): strictly inside an exterior ring,
///     OR within BOUNDARY_TOL of ANY boundary ring (exterior or hole —
///     points on a hole edge stay copper), marks the point.
///   pass 2 (subtractive over all holes): strictly inside a hole ring
///     AND not on its boundary -> not copper.
/// Keep in sync with masking.py — the two rasterizers must not drift.
static bool point_in_multipolygon(double px, double py, const MPData& mp) {
    bool added = false;
    for (size_t i = 0; i < mp.exteriors.size(); ++i) {
        if (point_in_ring(px, py, mp.exteriors[i])) { added = true; continue; }
        if (on_ring(px, py, mp.exteriors[i])) { added = true; continue; }
        for (const auto& hole : mp.all_holes[i]) {
            if (on_ring(px, py, hole)) { added = true; break; }
        }
    }
    if (!added) return false;
    for (size_t i = 0; i < mp.all_holes.size(); ++i) {
        for (const auto& hole : mp.all_holes[i]) {
            if (point_in_ring(px, py, hole) && !on_ring(px, py, hole)) {
                return false;
            }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
//  1. Meshing: grid point-in-polygon
// ---------------------------------------------------------------------------

/**
 * Given grid parameters and a polygon, return a flat boolean mask of
 * which grid cells are inside the polygon.
 *
 * nx, ny: grid dimensions
 * x0, y0: origin (lower-left of bounding box)
 * dx, dy: cell spacing in mm
 *
 * Returns: py::array_t<bool> of shape (nx, ny)
 */
py::array_t<bool> mesh_point_in_polygon(
    int nx, int ny,
    double x0, double y0,
    double dx, double dy,
    const MPData& mp)
{
    auto result = py::array_t<bool>({nx, ny});
    auto buf = result.mutable_unchecked<2>();

    #pragma omp parallel for collapse(2) schedule(dynamic, 64)
    for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < ny; ++j) {
            double px = x0 + i * dx;
            double py = y0 + j * dy;
            buf(i, j) = point_in_multipolygon(px, py, mp);
        }
    }

    return result;
}

/**
 * Multi-layer meshing: test grid against multiple polygon layers.
 * Returns a dict-like structure as a vector of masks.
 */
vector<py::array_t<bool>> mesh_multi_layer(
    int nx, int ny,
    double x0, double y0,
    double dx, double dy,
    const vector<MPData>& layers)
{
    vector<py::array_t<bool>> results(layers.size());
    for (size_t l = 0; l < layers.size(); ++l) {
        results[l] = mesh_point_in_polygon(nx, ny, x0, y0, dx, dy, layers[l]);
    }
    return results;
}

// ---------------------------------------------------------------------------
//  2. Conductance matrix assembly — single layer
// ---------------------------------------------------------------------------

struct CLResult {
    // Triplet list for scipy sparse construction
    vector<int> row_indices;
    vector<int> col_indices;
    vector<double> values;
    int n_active;
    vector<int> cell_to_active;  // flat grid -> active node index (-1 if inactive)
};

/**
 * Build the conductance matrix for a single copper layer.
 *
 * grid: 2D bool array (nx, ny) — true = copper cell
 * dx_m, dy_m: cell size in meters
 * thickness_m: copper thickness in meters
 * sigma: copper conductivity [S/m]
 * temp_grid: optional 2D float array for temperature adjustment (NaN = no data)
 *
 * Uses row-partitioned parallel assembly with thread-local triplet lists,
 * then merges at the end to avoid contention.
 */
CLResult build_conductance_matrix_single(
    py::array_t<bool> grid,
    double dx_m, double dy_m,
    double thickness_m, double sigma,
    py::object temp_grid_obj)
{
    auto g = grid.unchecked<2>();
    int nx = g.shape(0);
    int ny = g.shape(1);

    bool has_temp = !temp_grid_obj.is_none();
    py::array_t<double> temp_grid;
    if (has_temp) {
        temp_grid = py::array_t<double>::ensure(temp_grid_obj);
    }

    // First pass: assign active cell indices (sequential, not parallelized —
    // this is O(n) and building a prefix sum would be more complex)
    vector<int> cell_to_active(nx * ny, -1);
    int n_active = 0;
    for (int i = 0; i < nx; ++i)
        for (int j = 0; j < ny; ++j)
            if (g(i, j))
                cell_to_active[i * ny + j] = n_active++;

    CLResult result;
    result.n_active = n_active;
    result.cell_to_active = cell_to_active;

    if (n_active == 0) return result;

    // --- Neumann-boundary link weights (truncated control volumes) ---
    // Links PARALLEL to a copper boundary carry half conductance: the
    // boundary node's control volume is truncated, so its boundary-parallel
    // face spans only dy/2 (horizontal edge) or dx/2 (vertical edge).
    // Without this, node counting over-represents the copper width by one
    // cell (effective W + dx) and biases total current high by (1 + dx/W)
    // -- first order, +125% for a 0.2 mm trace at 0.25 mm cells.
    // MUST mirror _build_conductance_single_python in __init__.py (and
    // mesher._build_conductance_python / solver.py exact-power weights)
    // or the native and Python paths diverge.
    vector<char> vm(nx * ny, 0), hm(nx * ny, 0);
    for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < ny; ++j) {
            bool above = (j == 0) || !g(i, j - 1);
            bool below = (j == ny - 1) || !g(i, j + 1);
            vm[i * ny + j] = above || below;
            bool left = (i == 0) || !g(i - 1, j);
            bool right = (i == nx - 1) || !g(i + 1, j);
            hm[i * ny + j] = left || right;
        }
    }

    // Parallel assembly: each thread builds its own triplet list,
    // then we merge. We partition by row (i-index).
    int nthreads = 1;
#ifdef _OPENMP
    nthreads = omp_get_max_threads();
#endif

    struct TripletList {
        vector<int> rows, cols;
        vector<double> vals;
    };
    vector<TripletList> local(nthreads);

    #pragma omp parallel
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        auto& loc = local[tid];

        #pragma omp for schedule(dynamic, 32)
        for (int i = 0; i < nx; ++i) {
            for (int j = 0; j < ny; ++j) {
                if (!g(i, j)) continue;
                int idx = i * ny + j;
                int cell = cell_to_active[idx];
                if (cell < 0) continue;

                double sigma_eff = sigma;

                // Temperature adjustment
                if (has_temp) {
                    double t = temp_grid.at(i, j);
                    if (!std::isnan(t)) {
                        sigma_eff = sigma_eff / (1.0 + 0.00393 * (t - 20.0));
                    }
                }

                double g_self = 0.0;

                // Four neighbors
                struct { int di, dj; bool is_x; } neighbors[4] = {
                    {-1, 0, true}, {1, 0, true}, {0, -1, false}, {0, 1, false}
                };

                for (int n = 0; n < 4; ++n) {
                    int ni = i + neighbors[n].di;
                    int nj = j + neighbors[n].dj;
                    if (ni < 0 || ni >= nx || nj < 0 || nj >= ny) continue;
                    if (!g(ni, nj)) continue;
                    int nidx = ni * ny + nj;
                    int neighbor_cell = cell_to_active[nidx];
                    if (neighbor_cell < 0) continue;

                    double sigma_nbr = sigma;
                    if (has_temp) {
                        double t = temp_grid.at(ni, nj);
                        if (!std::isnan(t)) {
                            sigma_nbr = sigma_nbr / (1.0 + 0.00393 * (t - 20.0));
                        }
                    }

                    double sigma_edge = 2.0 * sigma_eff * sigma_nbr / (sigma_eff + sigma_nbr);
                    double g_edge;
                    if (neighbors[n].is_x) {
                        g_edge = sigma_edge * thickness_m * (dy_m / dx_m);
                        // Truncated-CV halving for links parallel to a
                        // Neumann copper boundary (either endpoint suffices;
                        // both directed passes hit the same condition ->
                        // identical weight -> symmetric G). Mirror of
                        // _build_conductance_single_python.
                        if (vm[idx] || vm[nidx]) g_edge *= 0.5;
                    } else {
                        g_edge = sigma_edge * thickness_m * (dx_m / dy_m);
                        if (hm[idx] || hm[nidx]) g_edge *= 0.5;
                    }

                    g_self += g_edge;

                    // Symmetric: add off-diagonal
                    loc.rows.push_back(cell);
                    loc.cols.push_back(neighbor_cell);
                    loc.vals.push_back(-g_edge);
                }

                // Diagonal
                loc.rows.push_back(cell);
                loc.cols.push_back(cell);
                loc.vals.push_back(g_self);
            }
        }
    }

    // Merge thread-local lists
    size_t total = 0;
    for (auto& l : local) total += l.rows.size();
    result.row_indices.reserve(total);
    result.col_indices.reserve(total);
    result.values.reserve(total);

    for (auto& l : local) {
        result.row_indices.insert(result.row_indices.end(), l.rows.begin(), l.rows.end());
        result.col_indices.insert(result.col_indices.end(), l.cols.begin(), l.cols.end());
        result.values.insert(result.values.end(), l.vals.begin(), l.vals.end());
    }

    return result;
}

// ---------------------------------------------------------------------------
//  3. Multi-layer assembly — lives in Python (dead C++ stub removed)
// ---------------------------------------------------------------------------
// A C++ multi-layer builder previously lived here. Its via coupling was a
// broken stub: it connected the first active cell of each adjacent layer
// pair instead of actual via positions, silently producing wrong results
// for any multi-layer board routed through it. It was also never exposed
// through PYBIND11_MODULE and had no callers. Multi-layer assembly is
// handled by mesher._build_multi_layer_matrix_impl() in Python, which
// couples real via positions (see em-simulation-pipeline skill). Do not
// re-add a C++ multi-layer path without via-position coupling.

// ---------------------------------------------------------------------------
//  4. Direct dense solve (small systems < ~5000 nodes)
// ---------------------------------------------------------------------------

py::array_t<double> solve_dense(
    py::array_t<int> rows,
    py::array_t<int> cols,
    py::array_t<double> vals,
    int n,
    py::array_t<double> b)
{
    // Build Eigen sparse matrix from triplets
    vector<Eigen::Triplet<double>> triplets;
    auto r = rows.unchecked<1>();
    auto c = cols.unchecked<1>();
    auto v = vals.unchecked<1>();
    for (int k = 0; k < r.shape(0); ++k) {
        triplets.emplace_back(r(k), c(k), v(k));
    }

    Eigen::SparseMatrix<double> A(n, n);
    A.setFromTriplets(triplets.begin(), triplets.end());

    // RHS
    auto b_acc = b.unchecked<1>();
    Eigen::VectorXd rhs(n);
    for (int i = 0; i < n; ++i) rhs(i) = b_acc(i);

    // Solve
    Eigen::SparseLU<Eigen::SparseMatrix<double>> solver;
    solver.compute(A);
    if (solver.info() != Eigen::Success) {
        throw std::runtime_error("Eigen SparseLU decomposition failed");
    }
    Eigen::VectorXd x = solver.solve(rhs);
    if (solver.info() != Eigen::Success) {
        throw std::runtime_error("Eigen SparseLU solve failed");
    }

    // Return as numpy array
    py::array_t<double> result(n);
    auto out = result.mutable_unchecked<1>();
    for (int i = 0; i < n; ++i) out(i) = x(i);
    return result;
}

// ---------------------------------------------------------------------------
//  5. Utility: build scipy sparse from triplet list
// ---------------------------------------------------------------------------

py::dict build_scipy_sparse(
    py::array_t<int> rows,
    py::array_t<int> cols,
    py::array_t<double> vals,
    int n)
{
    // Return the triplet arrays directly — Python side constructs scipy sparse
    py::dict result;
    result["rows"] = rows;
    result["cols"] = cols;
    result["vals"] = vals;
    result["n"] = n;
    return result;
}

// ---------------------------------------------------------------------------
//  Module definition
// ---------------------------------------------------------------------------

PYBIND11_MODULE(_fast_solver, m) {
    m.doc() = "Fast C++ solver backend for KiCad SimSuite";

    py::class_<MPData>(m, "MPData")
        .def(py::init<>())
        .def_readwrite("exteriors", &MPData::exteriors)
        .def_readwrite("all_holes", &MPData::all_holes)
        .def("add_polygon", &MPData::add_polygon,
             py::arg("exterior"), py::arg("holes") = vector<vector<pair<double, double>>>{});

    py::class_<CLResult>(m, "CLResult")
        .def(py::init<>())
        .def_readwrite("row_indices", &CLResult::row_indices)
        .def_readwrite("col_indices", &CLResult::col_indices)
        .def_readwrite("values", &CLResult::values)
        .def_readwrite("n_active", &CLResult::n_active)
        .def_readwrite("cell_to_active", &CLResult::cell_to_active);

    m.def("mesh_point_in_polygon", &mesh_point_in_polygon,
          "Test grid points against a multi-polygon",
          py::arg("nx"), py::arg("ny"),
          py::arg("x0"), py::arg("y0"),
          py::arg("dx"), py::arg("dy"),
          py::arg("mp"));

    m.def("mesh_multi_layer", &mesh_multi_layer,
          "Test grid points against multiple polygon layers",
          py::arg("nx"), py::arg("ny"),
          py::arg("x0"), py::arg("y0"),
          py::arg("dx"), py::arg("dy"),
          py::arg("layers"));

    m.def("build_conductance_matrix_single", &build_conductance_matrix_single,
          "Build single-layer conductance matrix (multi-threaded)",
          py::arg("grid"), py::arg("dx_m"), py::arg("dy_m"),
          py::arg("thickness_m"), py::arg("sigma"),
          py::arg("temp_grid") = py::none());

    m.def("solve_dense", &solve_dense,
          "Direct sparse solve via Eigen (small systems)",
          py::arg("rows"), py::arg("cols"), py::arg("vals"),
          py::arg("n"), py::arg("b"));
}
