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
its own rasterizer for the _HAS_NATIVE path. If it is ever rebuilt, its
boundary semantics must be checked against this module — ray-casting
point-in-polygon tests are boundary-arbitrary by nature.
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
    from matplotlib.path import Path as MplPath
    import shapely as _shp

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
    for poly in polys:
        if poly.is_empty:
            continue
        for ring in poly.interiors:
            mask &= ~MplPath(np.array(ring.coords)).contains_points(pts)

    return mask.reshape(nx, ny)