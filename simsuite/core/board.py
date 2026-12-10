from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from kipy.board import Board
from kipy.board_types import BoardLayer, ZoneType, is_copper_layer
from shapely.geometry import Polygon

NM_TO_MM = 1e-6

# Net-name patterns that identify a power/ground rail.  Matched
# case-insensitively; the regex catches voltage-rail naming (+12V, +3.3V,
# +3V3).  Extracted to module level so classification is unit-testable
# without a live board (BoardData needs the KiCad API).  The old inline
# list compared mixed-case keywords ('Vin') against an upper-cased name, so
# 'Vin' could never match, and it had no +NNV / VOUT pattern — power rails
# leaked into the signal-net lists (audit §20).
_POWER_NET_KEYWORDS = (
    'VCC', 'VDD', 'VSS', 'GND', 'GROUND', '3V3', '5V', '1V8', '1V2',
    'VIN', 'VOUT', 'VBUS', 'V+', 'V-', 'VPH', 'VBAT',
)
_POWER_RAIL_RE = re.compile(r'^\+\d+(?:\.\d+)?V', re.IGNORECASE)  # +12V, +3.3V, +3V3, +5V


def is_power_net_name(name: str) -> bool:
    """True if *name* looks like a power/ground rail rather than a signal.

    Case-insensitive keyword match plus a leading-voltage-rail pattern.
    Conservative: signals such as ``CAN_H``, ``/MCU/CAN_TX``, ``S1`` or
    ``Net-(U1-ISNS+)`` do not match.
    """
    if _POWER_RAIL_RE.match(name):
        return True
    upper = name.upper()
    return any(kw in upper for kw in _POWER_NET_KEYWORDS)


@dataclass
class LayerInfo:
    name: str
    id: int
    thickness_mm: float
    is_copper: bool


@dataclass
class NetInfo:
    net_id: int
    name: str


@dataclass
class PadInfo:
    number: str
    x_mm: float
    y_mm: float
    net_name: str


class BoardData:
    def __init__(self, board: Board):
        self._board = board
        self._stackup: list[LayerInfo] = []
        self._nets: list = []
        self._tracks: list = []
        self._vias: list = []
        self._zones: list = []
        self._footprints: list = []
        self._pads: list = []
        self._parse()

    def _parse(self):
        stackup = self._board.get_stackup()
        self._stackup = []
        for layer in stackup.layers:
            is_cu = is_copper_layer(layer.layer)
            thickness_nm = layer.thickness if hasattr(layer, 'thickness') and layer.thickness else 0
            layer_id = int(layer.layer)
            # Get the standard KiCad layer name (F.Cu, B.Cu, In1.Cu, etc.)
            ki_name = BoardLayer.Name(layer.layer)
            if ki_name:
                ki_name = ki_name.replace('BL_', '').replace('_', '.')
            # For copper layers, always use the standard KiCad name so the user
            # sees F.Cu / B.Cu / In1.Cu etc. matching KiCad's layer manager
            name = ki_name if (ki_name and is_cu) else (layer.user_name or ki_name or f"Layer {layer_id}")
            self._stackup.append(LayerInfo(
                name=name,
                id=layer_id,
                thickness_mm=thickness_nm * NM_TO_MM,
                is_copper=is_cu,
            ))

        self._nets = list(self._board.get_nets())
        self._tracks = list(self._board.get_tracks())
        self._vias = list(self._board.get_vias())
        all_zones = list(self._board.get_zones())
        self._zones = [z for z in all_zones if hasattr(z, 'type') and z.type == ZoneType.ZT_COPPER]
        self._footprints = list(self._board.get_footprints())
        self._pads = list(self._board.get_pads())

    @property
    def stackup(self) -> list[LayerInfo]:
        return self._stackup

    @property
    def copper_layers(self) -> list[LayerInfo]:
        """Return copper layers sorted top-to-bottom (F_Cu first, B_Cu last)."""
        # F_Cu has the lowest copper layer ID (3), B_Cu the highest (34)
        # Sorting by ID ascending gives top-to-bottom order matching KiCad's layer manager
        return sorted(
            [l for l in self._stackup if l.is_copper],
            key=lambda l: l.id,
        )

    @property
    def tracks(self) -> list:
        return self._tracks

    @property
    def vias(self) -> list:
        return self._vias

    @property
    def zones(self) -> list:
        return self._zones

    @property
    def footprints(self) -> list:
        return self._footprints

    @property
    def pads(self) -> list:
        return self._pads

    @property
    def nets(self) -> list:
        return self._nets

    def net_by_name(self, name: str):
        for net in self._nets:
            if net.name == name:
                return net
        return None

    def net_names(self) -> list[str]:
        names = []
        seen = set()
        for net in self._nets:
            if net.name not in seen:
                names.append(net.name)
                seen.add(net.name)
        return names

    def power_nets(self) -> list[str]:
        power = []
        seen = set()
        for net in self._nets:
            if net.name in seen:
                continue
            seen.add(net.name)
            if is_power_net_name(net.name):
                power.append(net.name)
        return power

    def tracks_on_layer(self, layer_id: int) -> list:
        return [t for t in self._tracks if t.layer == layer_id]

    def zones_on_layer(self, layer_id: int) -> list:
        return [z for z in self._zones if layer_id in z.layers]

    def get_pads_for_net(self, net_name: str) -> list[PadInfo]:
        result = []
        for p in self._pads:
            if p.net and p.net.name == net_name:
                result.append(PadInfo(
                    number=p.number,
                    x_mm=p.position.x * NM_TO_MM,
                    y_mm=p.position.y * NM_TO_MM,
                    net_name=net_name,
                ))
        return result

    def get_tracks_for_net(self, net_name: str) -> list:
        return [t for t in self._tracks if t.net and t.net.name == net_name]

    def get_zones_for_net(self, net_name: str) -> list:
        return [z for z in self._zones if z.net and z.net.name == net_name]

    def get_footprint_by_pad(self, pad_number: str, net_name: str):
        for fp in self._footprints:
            if fp.reference_field and fp.reference_field.text.value == pad_number:
                return fp
        return None

    def get_zone_polygons(self, layer_id: int) -> list[Polygon]:
        polys = []
        for zone in self.zones_on_layer(layer_id):
            fp = zone.filled_polygons
            if isinstance(fp, dict) and layer_id in fp:
                for pwh in fp[layer_id]:
                    outline_pts = []
                    for node in pwh.outline.nodes:
                        if hasattr(node, 'point'):
                            outline_pts.append((node.point.x * NM_TO_MM, node.point.y * NM_TO_MM))

                    if len(outline_pts) < 3:
                        continue

                    holes_list = []
                    if hasattr(pwh, 'holes'):
                        for hole in pwh.holes:
                            hole_pts = []
                            for node in hole.nodes:
                                if hasattr(node, 'point'):
                                    hole_pts.append((node.point.x * NM_TO_MM, node.point.y * NM_TO_MM))
                            if len(hole_pts) >= 3:
                                holes_list.append(hole_pts)

                    polys.append(Polygon(outline_pts, holes_list))
        return polys

    def get_zone_polygons_for_net(self, net_name: str, layer_id: int) -> list[Polygon]:
        polys = []
        for zone in self._zones:
            if zone.net and zone.net.name == net_name and layer_id in zone.layers:
                fp = zone.filled_polygons
                if isinstance(fp, dict) and layer_id in fp:
                    for pwh in fp[layer_id]:
                        outline_pts = []
                        for node in pwh.outline.nodes:
                            if hasattr(node, 'point'):
                                outline_pts.append((node.point.x * NM_TO_MM, node.point.y * NM_TO_MM))

                        if len(outline_pts) < 3:
                            continue

                        holes_list = []
                        if hasattr(pwh, 'holes'):
                            for hole in pwh.holes:
                                hole_pts = []
                                for node in hole.nodes:
                                    if hasattr(node, 'point'):
                                        hole_pts.append((node.point.x * NM_TO_MM, node.point.y * NM_TO_MM))
                                if len(hole_pts) >= 3:
                                    holes_list.append(hole_pts)

                        polys.append(Polygon(outline_pts, holes_list))
        return polys

    def get_track_polygons(self, layer_id: int) -> list[Polygon]:
        polys = []
        for track in self.tracks_on_layer(layer_id):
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

    def get_pad_polygons_for_net(self, net_name: str, layer_id: int) -> list[Polygon]:
        polys = []
        for p in self._pads:
            if (p.net and p.net.name == net_name
                    and hasattr(p, 'padstack') and p.padstack.copper_layers):
                for cl in p.padstack.copper_layers:
                    if cl.layer == layer_id:
                        w = cl.size.x * NM_TO_MM if hasattr(cl, 'size') else 0.5
                        h = cl.size.y * NM_TO_MM if hasattr(cl, 'size') else 0.5
                        x = p.position.x * NM_TO_MM
                        y = p.position.y * NM_TO_MM

                        pad_box = Polygon([
                            (x - w/2, y - h/2),
                            (x + w/2, y - h/2),
                            (x + w/2, y + h/2),
                            (x - w/2, y + h/2)
                        ])

                        if hasattr(p.padstack, 'angle') and p.padstack.angle and hasattr(p.padstack.angle, 'degrees'):
                            angle = p.padstack.angle.degrees
                            if angle != 0:
                                from shapely.affinity import rotate
                                pad_box = rotate(pad_box, angle, origin=(x, y))

                        polys.append(pad_box)
                        break
        return polys

    def board_bounds_mm(self) -> tuple[float, float, float, float]:
        """Compute board bounding box in mm from all geometry.

        Collects track endpoints, pad/via positions and zone outline points
        into coordinate lists, then takes min/max.  Board-sized geometry
        (thousands of primitives) makes the Python loop cost negligible.
        """
        all_x: list[float] = []
        all_y: list[float] = []

        # Tracks — collect all endpoints
        if self._tracks:
            for t in self._tracks:
                all_x.append(t.start.x * NM_TO_MM)
                all_y.append(t.start.y * NM_TO_MM)
                all_x.append(t.end.x * NM_TO_MM)
                all_y.append(t.end.y * NM_TO_MM)

        # Pads
        if self._pads:
            for p in self._pads:
                all_x.append(p.position.x * NM_TO_MM)
                all_y.append(p.position.y * NM_TO_MM)

        # Vias
        if self._vias:
            for v in self._vias:
                all_x.append(v.position.x * NM_TO_MM)
                all_y.append(v.position.y * NM_TO_MM)

        # Zones — extract outline points (these are the expensive ones)
        for z in self._zones:
            fp = z.filled_polygons
            if isinstance(fp, dict):
                for polys in fp.values():
                    for pwh in polys:
                        for node in pwh.outline.nodes:
                            if hasattr(node, 'point'):
                                all_x.append(node.point.x * NM_TO_MM)
                                all_y.append(node.point.y * NM_TO_MM)

        if not all_x:
            return (0, 0, 100, 100)

        return (min(all_x), min(all_y), max(all_x), max(all_y))
