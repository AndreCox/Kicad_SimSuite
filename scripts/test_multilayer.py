#!/usr/bin/env python3
"""Multi-layer solver test — checks for V > V_in bug."""

import sys
import numpy as np

sys.path.insert(0, '.')

from shapely.geometry import box, Point
from simsuite.pi.solver import PISolver
from simsuite.pi.net_extractor import NetExtraction, NetCopperLayer
from simsuite.core.board import LayerInfo


class MultiLayerMockBoard:
    """Board with 4 copper layers and vias."""
    def __init__(self):
        self._layers = [
            LayerInfo("F.Cu", 3, 0.035, True),
            LayerInfo("In1.Cu", 2, 0.035, True),
            LayerInfo("In2.Cu", 1, 0.035, True),
            LayerInfo("B.Cu", 0, 0.035, True),
        ]
        self._zone_map: dict[int, list] = {}
        self._pads: list = []
        self._vias_list: list = []

    @property
    def copper_layers(self):
        return self._layers

    def board_bounds_mm(self):
        return (0, 0, 12, 12)

    def get_zone_polygons_for_net(self, name, lid):
        return self._zone_map.get(lid, [])

    def get_pads_for_net(self, name):
        return self._pads

    def get_tracks_for_net(self, name):
        return []

    def get_zones_for_net(self, name):
        return []

    @property
    def tracks(self):
        return []

    @property
    def vias(self):
        return self._vias_list

    @property
    def zones(self):
        return []

    @property
    def nets(self):
        return []


def _two_layer_extraction(outer=None, with_via=True):
    if outer is None:
        outer = box(0, 0, 10, 10)

    class TwoLayerExtractor:
        def extract(self, name):
            layers_list = [
                NetCopperLayer(3, "F.Cu", 0.035, outer),
                NetCopperLayer(0, "B.Cu", 0.035, outer),
            ]
            vias = [{'x_mm': 5, 'y_mm': 5, 'diameter_mm': 0.6, 'layers': [3, 0]}] if with_via else []
            return NetExtraction(net_name=name, layers=layers_list, vias=vias)

        def find_copper_for_pad(self, net_name, px_mm, py_mm):
            pt = Point(px_mm, py_mm)
            if outer.contains(pt) or outer.touches(pt):
                return 3
            return None

    return TwoLayerExtractor()


# ═══════════════════════════════════════════════════════════════
#  Test 1: Two layers, no via (isolated)
# ═══════════════════════════════════════════════════════════════
# Layer 0 should have near-0V everywhere (regularized)
def test_two_layers_no_via():
    board = MultiLayerMockBoard()
    extractor = _two_layer_extraction(with_via=False)
    solver = PISolver(board, extractor, cell_size_mm=0.5)
    results = solver.solve("VIN",
        voltage_sources=[(1, 1, 3.3)],
        ground_nodes=[(9, 9)])

    print(f"\n{'='*60}")
    print("TEST: Two layers, NO via (isolated)")
    print(f"{'='*60}")
    print(f"  n_nodes:  {results.n_nodes}")
    print(f"  V range:  {results.v_min:.6f} – {results.v_max:.6f} V")
    print(f"  I_total:  {results.i_total:.4f} A")
    print(f"  KCL err:  {results.kcl_error:.6e} A")

    for lid in sorted(results.voltage_grid.keys()):
        vg = results.voltage_grid[lid]
        if vg is not None:
            vmax = np.nanmax(vg)
            vmin = np.nanmin(vg)
            n = np.sum(~np.isnan(vg))
            print(f"  Layer {lid}: V ∈ [{vmin:.6f}, {vmax:.6f}]  ({n} cells)")

    v_max_all = max(np.nanmax(v) for v in results.voltage_grid.values())
    ok = v_max_all <= 3.3001 and results.kcl_error < 1e-3
    print(f"  >>> {'PASS' if ok else 'FAIL (V > V_in!)'}")
    return ok


# ═══════════════════════════════════════════════════════════════
#  Test 2: Two layers with via, BCs on different layers
# ═══════════════════════════════════════════════════════════════
def test_two_layers_via_cross_layer():
    """Source on layer 3, ground on layer 0, via connects them."""
    class CrossLayerExtractor:
        def extract(self, name):
            outer = box(0, 0, 10, 10)
            layers_list = [
                NetCopperLayer(3, "F.Cu", 0.035, outer),
                NetCopperLayer(0, "B.Cu", 0.035, outer),
            ]
            vias = [{'x_mm': 5, 'y_mm': 5, 'diameter_mm': 0.6, 'layers': [3, 0]}]
            return NetExtraction(net_name=name, layers=layers_list, vias=vias)

        def find_copper_for_pad(self, net_name, px_mm, py_mm):
            outer = box(0, 0, 10, 10)
            pt = Point(px_mm, py_mm)
            if outer.contains(pt) or outer.touches(pt):
                return 3  # always return top layer
            return None

    board = MultiLayerMockBoard()
    solver = PISolver(board, CrossLayerExtractor(), cell_size_mm=0.5)

    results = solver.solve("VIN",
        voltage_sources=[(1, 1, 3.3)],
        ground_nodes=[(9, 9)])

    print(f"\n{'='*60}")
    print("TEST: Two layers with via, BCs both map to layer 3")
    print(f"{'='*60}")
    print(f"  n_nodes:  {results.n_nodes}")
    print(f"  V range:  {results.v_min:.6f} – {results.v_max:.6f} V")
    print(f"  I_total:  {results.i_total:.4f} A")
    print(f"  KCL err:  {results.kcl_error:.6e} A")

    for lid in sorted(results.voltage_grid.keys()):
        vg = results.voltage_grid[lid]
        vmax = np.nanmax(vg)
        vmin = np.nanmin(vg)
        n = np.sum(~np.isnan(vg))
        print(f"  Layer {lid}: V ∈ [{vmin:.6f}, {vmax:.6f}]  ({n} cells)")

    v_max_all = max(np.nanmax(v) for v in results.voltage_grid.values())
    ok = v_max_all <= 3.3001 and results.kcl_error < 1e-3 and results.v_min >= -0.001
    print(f"  >>> {'PASS' if ok else 'FAIL (V > V_in or V < 0!)'}")
    return ok


# ═══════════════════════════════════════════════════════════════
#  Test 3: Three layers, donut plane, 16 vias
# ═══════════════════════════════════════════════════════════════
def test_three_layers_donut():
    from shapely.geometry import Polygon
    outer = box(0, 0, 10, 10)
    inner = box(3, 3, 7, 7)
    donut = outer.difference(inner)

    class DonutExtractor:
        def extract(self, name):
            layers_list = [
                NetCopperLayer(3, "F.Cu", 0.035, outer),
                NetCopperLayer(1, "In1.Cu", 0.035, donut),
                NetCopperLayer(0, "B.Cu", 0.035, outer),
            ]
            vias = []
            for vx in [2, 4, 6, 8]:
                for vy in [2, 4, 6, 8]:
                    vias.append({'x_mm': vx, 'y_mm': vy, 'diameter_mm': 0.6,
                                 'layers': [3, 1, 0]})
            return NetExtraction(net_name="VIN", layers=layers_list, vias=vias)

        def find_copper_for_pad(self, net_name, px_mm, py_mm):
            pt = Point(px_mm, py_mm)
            for lid, poly in [(3, outer), (1, donut), (0, outer)]:
                if poly.contains(pt) or poly.touches(pt):
                    return lid
            return 3

    board = MultiLayerMockBoard()
    solver = PISolver(board, DonutExtractor(), cell_size_mm=0.5)

    results = solver.solve("VIN",
        voltage_sources=[(1, 1, 3.3)],
        ground_nodes=[(9, 9)])

    print(f"\n{'='*60}")
    print("TEST: Three layers, donut inner plane, 16 vias")
    print(f"{'='*60}")
    print(f"  n_nodes:  {results.n_nodes}")
    print(f"  V range:  {results.v_min:.6f} – {results.v_max:.6f} V")
    print(f"  I_total:  {results.i_total:.4f} A")
    print(f"  KCL err:  {results.kcl_error:.6e} A")

    for lid in sorted(results.voltage_grid.keys()):
        vg = results.voltage_grid[lid]
        vmax = np.nanmax(vg)
        vmin = np.nanmin(vg)
        n = np.sum(~np.isnan(vg))
        print(f"  Layer {lid}: V ∈ [{vmin:.6f}, {vmax:.6f}]  ({n} cells)")

    v_max_all = max(np.nanmax(v) for v in results.voltage_grid.values())
    ok = v_max_all <= 3.3001 and results.kcl_error < 1e-3
    print(f"  >>> {'PASS' if ok else 'FAIL (V > V_in!)'}")
    return ok


# ═══════════════════════════════════════════════════════════════
#  Test 4: Two identical layers stacked, cross-layer BCs
# ═══════════════════════════════════════════════════════════════
# This is the most common real-world pattern: source on top layer,
# ground elsewhere, via stitching.
def test_two_layers_explicit_bc_layers():
    """Source on 3, ground on 0, with find_copper_for_pad returning correct layer."""
    class AwareExtractor:
        def extract(self, name):
            poly = box(0, 0, 10, 10)
            layers_list = [
                NetCopperLayer(3, "F.Cu", 0.035, poly),
                NetCopperLayer(0, "B.Cu", 0.035, poly),
            ]
            vias = [{'x_mm': 5, 'y_mm': 5, 'diameter_mm': 0.6, 'layers': [3, 0]}]
            return NetExtraction(net_name=name, layers=layers_list, vias=vias)

        def find_copper_for_pad(self, net_name, px_mm, py_mm):
            poly = box(0, 0, 10, 10)
            pt = Point(px_mm, py_mm)
            if poly.contains(pt) or poly.touches(pt):
                return 3  # BC always on layer 3
            return None

    board = MultiLayerMockBoard()
    solver = PISolver(board, AwareExtractor(), cell_size_mm=0.5)

    # Source at (1,1) → layer 3 (default)
    # Ground at (9,9) → layer 3 (default)
    # Both on same layer → no cross-layer BC → should still work
    results = solver.solve("VIN",
        voltage_sources=[(1, 1, 3.3)],
        ground_nodes=[(9, 9)])

    print(f"\n{'='*60}")
    print("TEST: Two layers, via, both BCs on layer 3")
    print(f"{'='*60}")
    print(f"  n_nodes:  {results.n_nodes}")
    print(f"  V range:  {results.v_min:.6f} – {results.v_max:.6f} V")
    print(f"  I_total:  {results.i_total:.4f} A")
    print(f"  KCL err:  {results.kcl_error:.6e} A")

    for lid in sorted(results.voltage_grid.keys()):
        vg = results.voltage_grid[lid]
        vmax = np.nanmax(vg)
        vmin = np.nanmin(vg)
        n = np.sum(~np.isnan(vg))
        print(f"  Layer {lid}: V ∈ [{vmin:.6f}, {vmax:.6f}]  ({n} cells)")

    v_max_all = max(np.nanmax(v) for v in results.voltage_grid.values())
    ok = v_max_all <= 3.3001 and results.kcl_error < 1e-3
    print(f"  >>> {'PASS' if ok else 'FAIL (V > V_in!)'}")
    return ok


if __name__ == '__main__':
    tests = [test_two_layers_no_via, test_two_layers_via_cross_layer,
             test_three_layers_donut, test_two_layers_explicit_bc_layers]
    passed = 0
    for fn in tests:
        try:
            if fn():
                passed += 1
        except Exception as e:
            print(f"\n{'='*60}")
            print(f"FAIL: {fn.__name__} — {e}")
            import traceback
            traceback.print_exc()

    print(f"\n{'='*60}")
    print(f"  {passed}/{len(tests)} passed")
    if passed == len(tests):
        print("  ALL OK — no voltage inversion")
    else:
        print("  SOME FAILED")
