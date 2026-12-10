"""Shared copper-mask rasterization for the PI mesher.

Single source of truth for "which grid nodes are copper". Both the pure
Python mesher (``simsuite.pi.mesher``) and the native-extension fallback
(``simsuite.pi.native``) call this so the two code paths cannot drift.

Semantics: copper = CLOSED exterior minus OPEN interiors.

  - Nodes strictly inside a polygon ring are copper.
  - Nodes exactly ON a ring are copper too. matplotlib's contains_points
    uses a winding rule that drops SOME edge points but not others (e.g.
    the bottom edge of an axis-aligned rectangle is excluded while the top
    edge is kept). That made the effective copper width resolution-
    dependent (a 10x2 mm bar meshed at 1/0.5/0.25 mm had effective widths
    1.0/1.5/1.75 mm) and broke mesh-convergence studies. Boundary
    membership is decided here with an exact vectorized distance test.
  - Hole boundary nodes are NOT subtracted (contains is strict): a point
    on a hole edge is copper, consistent with the closed-exterior rule.

NOTE: the compiled C++ extension (``simsuite.pi.native._fast_solver``) has
its own rasterizer for the _HAS_NATIVE path. As of 2026-12-09 it mirrors
this module's closed-exterior rule exactly (ray-casting containment OR an
exact point-segment distance test at _BOUNDARY_TOL_MM, holes subtracted as
OPEN interiors only). tests/test_native_parity.py pins the two paths
together node-for-node — if you change boundary semantics here, re-run it.
Ray-casting point-in-polygon tests are boundary-arbitrary by nature; never
rely on the containment test alone for boundary membership.
"""
from __future__ import annotations

import numpy as np

_BOUNDARY_TOL_MM = 1e-9


def copper_mask(nx: int, ny: int, x0: float, y0: float,
                dx: float, dy: float, polygon) -> np.ndarray:
    """Rasterize a shapely polygon onto an (nx, ny) node grid.

    Node positions: x_i = x0 + i*dx (i in [0, nx-1]), likewise for y.
    Returns a bool array shaped (nx, ny).
    """
    import shapely as _shp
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

    pts_xy = _shp.points(pts[:, 0], pts[:, 1])

    # Exteriors: strict containment OR exact boundary membership.
    for poly in polys:
        if poly.is_empty:
            continue
        mask |= MplPath(np.array(poly.exterior.coords)).contains_points(pts)
        bnd = poly.boundary  # includes hole rings; see rule above
        if not bnd.is_empty:
            mask |= np.asarray(_shp.distance(bnd, pts_xy)) < _BOUNDARY_TOL_MM

    # Holes: subtract strict interiors only (boundary nodes stay copper).
    # A single compound Path does NOT correctly subtract holes (matplotlib
    # fill-rule bug), so holes get their own contains_points calls.
    # NOTE: contains_points is NOT strict on boundaries for every edge
    # orientation — observed 2026-12-09: a clockwise hole ring's vertical
    # edge was classified INSIDE, dropping hole-boundary nodes that the
    # closed-exterior rule says must stay copper. Enforce the documented
    # rule explicitly: subtract only nodes strictly inside the hole, never
    # nodes within _BOUNDARY_TOL of its rings. The C++ rasterizer mirrors
    # this exact rule (tests/test_native_parity.py pins both together).
    for poly in polys:
        if poly.is_empty:
            continue
        for ring in poly.interiors:
            ring_pts = np.array(ring.coords)
            inside = MplPath(ring_pts).contains_points(pts)
            on_bnd = np.asarray(
                _shp.distance(_shp.LineString(ring_pts), pts_xy)
            ) < _BOUNDARY_TOL_MM
            mask &= ~(inside & ~on_bnd)

    return mask.reshape(nx, ny)


def copper_mask_overlap(nx: int, ny: int, x0: float, y0: float,
                        dx: float, dy: float, polygon) -> np.ndarray:
    """Rasterize copper onto an (nx, ny) node grid by control-volume overlap.

    A node is copper when its control volume [x_i ± dx/2] × [y_j ± dy/2]
    intersects the copper polygon (boundary contact counts).  Unlike
    ``copper_mask`` (point containment at node positions), features
    narrower than the cell pitch — e.g. 10 mil tracks on a 0.5 mm grid —
    rasterize to continuous chains instead of dashed, disconnected
    fragments, which matters for real boards where trace width << cell
    size.  Opt-in via ``PIMesher(..., rasterize='overlap')``; the default
    point-containment semantics are unchanged (and pinned by
    tests/test_native_parity.py for the native path).

    Requires shapely 2.x (vectorized ``box`` / ``STRtree``).
    """
    import shapely as _shp

    xs = np.linspace(x0, x0 + (nx - 1) * dx, nx)
    ys = np.linspace(y0, y0 + (ny - 1) * dy, ny)
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    xf, yf = X.ravel(), Y.ravel()
    boxes = _shp.box(xf - dx / 2, yf - dy / 2, xf + dx / 2, yf + dy / 2)
    mask = np.zeros(len(boxes), dtype=bool)

    if polygon.geom_type == 'Polygon':
        polys = [polygon]
    elif polygon.geom_type == 'MultiPolygon':
        polys = list(polygon.geoms)
    else:
        return mask.reshape(nx, ny)

    tree = _shp.STRtree(boxes)
    for poly in polys:
        if poly.is_empty:
            continue
        # Exact intersection test. A predicate-less STRtree.query filters
        # by bounding box only, which over-marks every control volume that
        # falls inside a large polygon's bbox: a full-board pour with
        # clearance holes would rasterize to a solid rectangle instead of
        # its true outline. 'intersects' refines each candidate exactly,
        # so holes/notches are honoured while thin tracks still rasterize
        # to continuous chains (a CV touching the trace counts as hitting).
        hits = np.asarray(
            tree.query(poly, predicate='intersects'), dtype=int)
        mask[hits] = True

    return mask.reshape(nx, ny)
