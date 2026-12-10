from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
from shapely.geometry import MultiPolygon, Point, Polygon
from shapely.ops import unary_union

from simsuite.core.board import NM_TO_MM, BoardData

log = logging.getLogger(__name__)


@dataclass
class NetCopperLayer:
    layer_id: int
    name: str
    thickness_mm: float
    copper_polygon: Polygon | MultiPolygon


@dataclass
class NetExtraction:
    net_name: str
    layers: list[NetCopperLayer] = field(default_factory=list)
    pad_positions_mm: list[tuple[float, float, str]] = field(default_factory=list)
    n_pads: int = 0
    vias: list[dict] = field(default_factory=list)


VIA_DIAMETER_MM = 0.6
VIA_RESISTANCE_OHMS = 0.001


class NetExtractor:
    def __init__(self, board: BoardData):
        self._board = board

    def extract(self, net_name: str) -> NetExtraction:
        result = NetExtraction(net_name=net_name)

        # 1. Extract vias first so they can be included in the copper polygons of all relevant layers
        copper_layer_ids = {l.id for l in self._board.copper_layers}
        for via in self._board.vias:
            if via.net and via.net.name == net_name:
                x_mm = via.position.x * NM_TO_MM
                y_mm = via.position.y * NM_TO_MM
                diameter_mm = via.diameter * NM_TO_MM if hasattr(via, 'diameter') else VIA_DIAMETER_MM
                start_layer = via.layer_start if hasattr(via, 'layer_start') else None
                end_layer = via.layer_end if hasattr(via, 'layer_end') else None
                connected = [
                    lid for lid in sorted(copper_layer_ids)
                    if (start_layer is None or lid >= start_layer) and
                       (end_layer is None or lid <= end_layer)
                ]
                result.vias.append({
                    'x_mm': x_mm,
                    'y_mm': y_mm,
                    'diameter_mm': diameter_mm,
                    'layers': connected,
                })

        # Diagnostic: inspect pad copper_layers
        for p in self._board._pads[:3]:
            if p.net and p.net.name == net_name and hasattr(p, 'padstack'):
                ps = p.padstack
                cl_layers = [cl.layer for cl in ps.copper_layers] if hasattr(ps, 'copper_layers') else []
                log.debug(f"Pad {getattr(p, 'number', '?')}: copper_layers={cl_layers}, padstack_type={getattr(ps, 'type', '?')}")
                # Check for through-hole specific attributes
                for attr in ['drill', 'size', 'shape']:
                    if hasattr(ps, attr):
                        log.debug(f"  {attr}: {getattr(ps, attr)}")

        # 2. Extract per-layer copper geometry
        for layer in self._board.copper_layers:
            lid = layer.id
            zones = self._board.get_zone_polygons_for_net(net_name, lid)
            tracks = self._get_track_polygons_for_net(net_name, lid)
            pads = self._board.get_pad_polygons_for_net(net_name, lid)

            # Include vias as copper circles to ensure mesh connectivity
            vias = []
            for v in result.vias:
                if lid in v['layers']:
                    v_poly = Point(v['x_mm'], v['y_mm']).buffer(v['diameter_mm']/2)
                    vias.append(v_poly)

            copper_union = []
            if zones:
                copper_union.append(unary_union(zones))
            if tracks:
                copper_union.append(unary_union(tracks))
            if pads:
                copper_union.append(unary_union(pads))
            if vias:
                copper_union.append(unary_union(vias))

            combined = unary_union(copper_union) if copper_union else Polygon()

            result.layers.append(NetCopperLayer(
                layer_id=lid,
                name=layer.name,
                thickness_mm=layer.thickness_mm,
                copper_polygon=combined,
            ))

        # 3. Extract pad positions for solver boundary conditions
        pads = self._board.get_pads_for_net(net_name)
        result.n_pads = len(pads)
        for p in pads:
            result.pad_positions_mm.append((p.x_mm, p.y_mm, p.number))

        return result

    def _get_track_polygons_for_net(self, net_name: str, layer_id: int) -> list[Polygon]:
        polys = []
        for track in self._board.get_tracks_for_net(net_name):
            if track.layer != layer_id:
                continue
            half_w = (track.width * NM_TO_MM) / 2.0
            sx, sy = track.start.x * NM_TO_MM, track.start.y * NM_TO_MM
            ex, ey = track.end.x * NM_TO_MM, track.end.y * NM_TO_MM
            dx, dy = ex - sx, ey - sy
            length = np.hypot(dx, dy)
            if length < 1e-12:
                continue
            ux, uy = dx / length, dy / length
            px, py = -uy * half_w, ux * half_w
            pts = [
                (sx + px, sy + py),
                (sx - px, sy - py),
                (ex - px, ey - py),
                (ex + px, ey + py),
            ]
            polys.append(Polygon(pts))
        return polys

    def find_copper_for_pad(self, net_name: str, px_mm: float, py_mm: float) -> int | None:
        for layer in self._board.copper_layers:
            polys = self._board.get_zone_polygons_for_net(net_name, layer.id)
            for poly in polys:
                if poly.contains(Point(px_mm, py_mm)) or poly.touches(Point(px_mm, py_mm)):
                    return layer.id
            tracks = self._get_track_polygons_for_net(net_name, layer.id)
            for poly in tracks:
                if poly.contains(Point(px_mm, py_mm)) or poly.touches(Point(px_mm, py_mm)):
                    return layer.id
        return None
