from __future__ import annotations

import numpy as np
from shapely.geometry import Polygon, MultiPolygon, Point, box as shapely_box
from shapely.ops import unary_union

from simsuite.core.board import BoardData, NM_TO_MM


class PIExtractor:
    def __init__(self, board: BoardData):
        self._board = board
        self._copper_layers: list[CopperLayerData] = []
        self._zone_polygons: dict[int, list[Polygon]] = {}
        self._track_polygons: dict[int, list[Polygon]] = {}
        self._vias: list[ViaData] = []

    def extract(self):
        self._copper_layers.clear()
        self._zone_polygons.clear()
        self._track_polygons.clear()
        self._vias.clear()

        for layer in self._board.copper_layers:
            lid = layer.id
            zones = self._board.get_zone_polygons(lid)
            tracks = self._board.get_track_polygons(lid)
            self._zone_polygons[lid] = zones
            self._track_polygons[lid] = tracks

            copper_union = []
            if zones:
                copper_union.append(unary_union(zones))
            if tracks:
                copper_union.append(unary_union(tracks))
            combined = unary_union(copper_union) if copper_union else Polygon()

            self._copper_layers.append(CopperLayerData(
                layer_id=lid,
                name=layer.name,
                thickness_mm=layer.thickness_mm,
                copper_polygon=combined,
            ))

        for via in self._board.vias:
            layers = list(getattr(via, 'layers', [via.layer if hasattr(via, 'layer') else 0]))
            self._vias.append(ViaData(
                x=via.position.x * NM_TO_MM,
                y=via.position.y * NM_TO_MM,
                drill_mm=via.drill_diameter * NM_TO_MM,
                layers=layers,
            ))

    @property
    def board(self) -> BoardData:
        return self._board

    @property
    def copper_layers(self) -> list[CopperLayerData]:
        return self._copper_layers

    @property
    def zone_polygons(self) -> dict[int, list[Polygon]]:
        return self._zone_polygons

    @property
    def track_polygons(self) -> dict[int, list[Polygon]]:
        return self._track_polygons

    @property
    def vias(self) -> list[ViaData]:
        return self._vias

    def copper_at(self, x_mm: float, y_mm: float, layer_id: int) -> bool:
        pt = Point(x_mm, y_mm)
        for layer in self._copper_layers:
            if layer.layer_id == layer_id and layer.copper_polygon:
                if layer.copper_polygon.contains(pt) or layer.copper_polygon.touches(pt):
                    return True
        return False


class CopperLayerData:
    def __init__(self, layer_id: int, name: str, thickness_mm: float, copper_polygon: Polygon | MultiPolygon):
        self.layer_id = layer_id
        self.name = name
        self.thickness_mm = thickness_mm
        self.copper_polygon = copper_polygon


class ViaData:
    def __init__(self, x: float, y: float, drill_mm: float, layers: list[int]):
        self.x = x
        self.y = y
        self.drill_mm = drill_mm
        self.layers = list(layers)
