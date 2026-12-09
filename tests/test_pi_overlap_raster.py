"""Tests for control-volume overlap rasterization (simsuite.pi.masking).

Point-containment rasterization (the default) dashes features narrower
than the cell pitch — e.g. 10 mil tracks on a 0.5 mm grid — into
disconnected islands.  ``copper_mask_overlap`` marks every node whose
control volume intersects copper, keeping thin features connected.
Default ('points') semantics are unchanged and pinned by
tests/test_native_parity.py.
"""
from __future__ import annotations

import numpy as np
import pytest
from shapely.geometry import Polygon, box

from simsuite.pi.masking import copper_mask, copper_mask_overlap
from simsuite.pi.mesher import PIMesher
from simsuite.pi.net_extractor import NetCopperLayer, NetExtraction


def _grid(nx=41, ny=21, dx=0.5, dy=0.5, x0=0.0, y0=0.0):
    xs = np.linspace(x0, x0 + (nx - 1) * dx, nx)
    ys = np.linspace(y0, y0 + (ny - 1) * dy, ny)
    return xs, ys


class TestOverlapMask:
    def test_thin_trace_between_rows_stays_connected(self):
        """0.2 mm band centered at y=5.25 misses every node row.

        Point containment finds nothing; overlap marks the two node rows
        whose control volumes intersect the band, as one continuous chain.
        """
        band = box(2.0, 5.15, 18.0, 5.35)
        xs, ys = _grid()
        mask_pts = copper_mask(41, 21, 0.0, 0.0, 0.5, 0.5, band)
        mask_ovl = copper_mask_overlap(41, 21, 0.0, 0.0, 0.5, 0.5, band)

        assert mask_pts.sum() == 0, "no node lies inside the band"

        # Rows y=5.0 (CV [4.75, 5.25]) and y=5.5 (CV [5.25, 5.75]) intersect.
        j_lo, j_hi = 10, 11
        assert mask_ovl[:, j_lo].any() and mask_ovl[:, j_hi].any()
        # Columns: CV [0.5i ± 0.25] intersects x in [2, 18] → i in 4..36.
        marked_i = np.flatnonzero(mask_ovl[:, j_lo])
        assert marked_i.min() == 4 and marked_i.max() == 36
        assert len(marked_i) == 33
        # Nothing outside the two intersecting rows.
        others = mask_ovl.copy()
        others[:, j_lo] = False
        others[:, j_hi] = False
        assert not others.any()

    def test_overlap_marks_control_volume_touch(self):
        """A polygon touching a CV edge (not its center) still marks it."""
        poly = box(2.75, 2.75, 2.9, 2.9)  # contains no node (nodes at 0.5k)
        assert copper_mask(41, 21, 0.0, 0.0, 0.5, 0.5, poly).sum() == 0
        mask = copper_mask_overlap(41, 21, 0.0, 0.0, 0.5, 0.5, poly)
        # CV of node (2.5, 2.5) is [2.25, 2.75]² → corner-touches the poly.
        assert mask[5, 5]
        # CV of node (2.0, 2.0) is [1.75, 2.25]² → clear of the poly.
        assert not mask[4, 4]
        # CV of node (3.0, 3.0) is [2.75, 3.25]² → overlaps the poly area.
        assert mask[6, 6]
        # Far nodes stay clear.
        assert not mask[10, 10]

    def test_multipolygon_and_empty(self):
        from shapely.geometry import MultiPolygon
        mp = MultiPolygon([box(1.0, 1.0, 2.0, 2.0), box(8.0, 8.0, 9.0, 9.0)])
        mask = copper_mask_overlap(41, 21, 0.0, 0.0, 0.5, 0.5, mp)
        assert mask.sum() > 0
        assert mask[2, 2] and mask[17, 17]  # node (1,1) and (8.5,8.5) area

        empty = Polygon()
        assert not copper_mask_overlap(41, 21, 0.0, 0.0, 0.5, 0.5,
                                       empty).any()

    def test_overlap_respects_holes_in_large_polygon(self):
        """A big polygon with a hole must not rasterize to a solid bbox.

        Regression (PDB Vout pour): a predicate-less STRtree.query
        filters by bounding box only, so every control volume inside the
        polygon's bbox was marked copper and a full-board pour with
        clearance holes rasterized to a solid rectangle (fill 1.0).
        Exact 'intersects' refinement honours the hole.
        """
        outer = box(0.0, 0.0, 10.0, 10.0)
        hole = box(3.0, 3.0, 7.0, 7.0)
        poly = Polygon(outer.exterior, [hole.exterior])
        dx = dy = 0.25
        mask = copper_mask_overlap(41, 41, 0.0, 0.0, dx, dy, poly)
        # Node (5, 5) is dead center of the hole -> must stay non-copper.
        assert not mask[20, 20]
        # A node in the solid ring (1, 1) must be copper.
        assert mask[4, 4]
        # Fill stays well below a solid bbox (pre-fix it was 1.0).
        assert mask.mean() < 0.95

    def test_mesher_overlap_mode_connects_thin_trace(self):
        """End-to-end: thin trace meshes to ONE component in overlap mode."""
        trace = box(2.0, 5.15, 18.0, 5.35)
        ext = NetExtraction(
            net_name='NET',
            layers=[NetCopperLayer(layer_id=0, name='F.Cu',
                                   thickness_mm=0.035, copper_polygon=trace)],
        )
        m_pts = PIMesher(ext, cell_size_mm=0.5)
        m_pts.mesh(bounds=(0.0, 0.0, 20.0, 10.0))
        m_ovl = PIMesher(ext, cell_size_mm=0.5, rasterize='overlap')
        m_ovl.mesh(bounds=(0.0, 0.0, 20.0, 10.0))

        G_pts, n_pts, _ = m_pts.build_conductance_matrix(0)
        G_ovl, n_ovl, _ = m_ovl.build_conductance_matrix(0)

        from scipy.sparse.csgraph import connected_components
        c_pts = connected_components(G_pts, directed=False)[0] if n_pts else 0
        c_ovl = connected_components(G_ovl, directed=False)[0] if n_ovl else 0

        assert n_pts == 0 or c_pts > 1, "point mode must NOT connect the band"
        assert n_ovl > 0 and c_ovl == 1, "overlap mode must connect the band"

    def test_mesher_rejects_bad_mode(self):
        ext = NetExtraction(net_name='N')
        with pytest.raises(ValueError):
            PIMesher(ext, rasterize='voxels')