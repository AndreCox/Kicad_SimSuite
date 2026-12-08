#!/usr/bin/env python3
"""Multi-layer stress test: random shapes, many vias, check for V > V_in."""

import sys
import numpy as np
from shapely.geometry import box, Point
from shapely.ops import unary_union

sys.path.insert(0, '.')

from simsuite.pi.solver import PISolver
from simsuite.pi.net_extractor import NetExtraction, NetCopperLayer
from simsuite.core.board import LayerInfo


class Board:
    def __init__(self, copper_layers, zone_map, vias_list):
        self._layers = copper_layers
        self._zone_map = zone_map
        self._vias_list = vias_list

    @property
    def copper_layers(self):
        return self._layers

    def board_bounds_mm(self):
        return (0, 0, 20, 20)

    def get_zone_polygons_for_net(self, name, lid):
        return self._zone_map.get(lid, [])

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
        return self._vias_list

    @property
    def zones(self):
        return []

    @property
    def nets(self):
        return []


def make_extractor(zone_map, vias, net_name="VIN"):
    """Make an extractor that queries the zone_map for find_copper_for_pad."""
    class Extractor:
        def extract(self, name):
            layers = []
            for lid, polys in zone_map.items():
                combined = unary_union(polys) if polys else box()
                layers.append(NetCopperLayer(lid, f"L{lid}", 0.035, combined))
            return NetExtraction(net_name=name, layers=layers, vias=vias)

        def find_copper_for_pad(self, net_name, px_mm, py_mm):
            pt = Point(px_mm, py_mm)
            for lid in sorted(zone_map.keys(), reverse=True):
                for poly in zone_map[lid]:
                    if poly.contains(pt) or poly.touches(pt):
                        return lid
            return None

    return Extractor()


def run_test(name, zone_map, vias, sources, grounds=None, loads=None):
    vias_list = [{'x_mm': vx, 'y_mm': vy, 'diameter_mm': 0.6, 'layers': vl}
                 for vx, vy, vl in vias]

    copper_layers = [LayerInfo(f"L{lid}", lid, 0.035, True)
                     for lid in zone_map.keys()]

    board = Board(copper_layers, zone_map, vias_list)
    extractor = make_extractor(zone_map, vias_list)

    for cell_size in [1.0, 0.5]:
        solver = PISolver(board, extractor, cell_size_mm=cell_size)
        try:
            r = solver.solve("VIN", voltage_sources=sources,
                             ground_nodes=grounds, current_loads=loads)
        except Exception as e:
            print(f"  [{name}] cell={cell_size:.1f} FAIL: {e}")
            continue

        vmax = r.v_max
        vmin = r.v_min
        nl = len(r.voltage_grid)
        max_per_layer = {}
        for lid in sorted(r.voltage_grid.keys()):
            vg = r.voltage_grid[lid]
            max_per_layer[lid] = (float(np.nanmax(vg)), int(np.sum(~np.isnan(vg))))

        src_v = sources[0][2] if sources else 0
        has_inversion = vmax > src_v + 0.001 or vmin < -0.001
        status = "INVERSION!" if has_inversion else "ok"
        print(f"  [{name}] cell={cell_size:.1f} "
              f"V∈[{vmin:.4f},{vmax:.4f}] layers={nl} "
              f"per_layer={max_per_layer} "
              f"I={r.i_total:.2f}A KCL={r.kcl_error:.2e} {status}")

        if has_inversion:
            # Find the bad values
            for lid in sorted(r.voltage_grid.keys()):
                vg = r.voltage_grid[lid]
                bad = vg[~np.isnan(vg) & ((vg > src_v + 0.001) | (vg < -0.001))]
                if len(bad):
                    print(f"    L{lid}: {len(bad)} cells out of range: "
                          f"min={float(np.nanmin(vg)):.4f} max={float(np.nanmax(vg)):.4f}")
                    print(f"    values: {bad[:5]}")

    return


if __name__ == '__main__':
    outer = box(0, 0, 15, 15)

    # Test 1: Identical planes on 4 layers, 9 vias, source only (no ground)
    print("--- Test 1: 4 identical planes, no ground ---")
    run_test(
        "4L-no-gnd",
        zone_map={3: [outer], 2: [outer], 1: [outer], 0: [outer]},
        vias=[(5, 5, [3, 2]), (7, 7, [2, 1]), (9, 9, [1, 0]),
              (5, 7, [3, 1]), (7, 9, [2, 0])],
        sources=[(2, 2, 16.0)],
    )

    # Test 2: Identical planes, 4 layers, source + load, no ground
    print("\n--- Test 2: 4 identical planes, source + load, no ground ---")
    run_test(
        "4L-src+load",
        zone_map={3: [outer], 2: [outer], 1: [outer], 0: [outer]},
        vias=[(5, 5, [3, 2, 1, 0]), (10, 10, [3, 2, 1, 0]),
              (3, 8, [2, 0]), (8, 3, [3, 1])],
        sources=[(2, 2, 16.0)],
        loads=[(13, 13, 0.5)],
    )

    # Test 3: Different shapes per layer, via at edges of copper
    print("\n--- Test 3: Different shapes per layer ---")
    from shapely.geometry import Polygon
    inner = box(4, 4, 11, 11)
    donut = outer.difference(inner)
    strip = box(0, 6, 15, 9)
    corner = box(8, 8, 15, 15)
    run_test(
        "3L-diff-shapes",
        zone_map={3: [outer], 1: [donut, strip], 0: [corner]},
        vias=[(3, 3, [3, 1]), (7, 7, [3, 1]), (11, 11, [3, 0]),
              (4, 6, [1, 0]), (12, 12, [3, 1, 0])],
        sources=[(1, 1, 16.0)],
        grounds=[(14, 14)],
    )

    # Test 4: Worst-case — vias at edges of different-shaped copper islands
    print("\n--- Test 4: Fragmented shapes, many edge vias ---")
    left = box(0, 0, 6, 15)
    right = box(9, 0, 15, 15)
    top = box(0, 9, 15, 15)
    bot = box(0, 0, 15, 6)
    run_test(
        "4L-fragmented",
        zone_map={3: [left], 2: [top], 1: [right], 0: [bot]},
        vias=[(6, 5, [3, 1]), (5, 9, [3, 2]), (9, 6, [2, 1]),
              (10, 6, [1, 0]), (5, 10, [2, 0]), (6, 6, [3, 2, 1]),
              (9, 9, [2, 1, 0]), (5, 5, [3, 0])],
        sources=[(3, 3, 16.0)],
        grounds=[(12, 3)],
    )

    print("\n--- Done ---")
