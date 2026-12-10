from __future__ import annotations

import math
from dataclasses import dataclass, field

from simsuite.core.board import NM_TO_MM, BoardData

POWER_KEYWORDS = ['VCC', 'VDD', 'VSS', 'GND', '3V3', '5V', '1V8', 'VIN', 'V+', 'V-', 'AGND', 'AVCC', 'AVDD', 'PWR']


@dataclass
class TraceSegment:
    net_name: str
    layer_id: int
    start_mm: tuple[float, float]
    end_mm: tuple[float, float]
    width_mm: float
    length_mm: float


@dataclass
class TraceNet:
    net_name: str
    segments: list[TraceSegment] = field(default_factory=list)

    @property
    def total_length_mm(self) -> float:
        return sum(s.length_mm for s in self.segments)

    @property
    def layers(self) -> set[int]:
        return {s.layer_id for s in self.segments}

    @property
    def avg_width_mm(self) -> float | None:
        if not self.segments:
            return None
        return sum(s.width_mm * s.length_mm for s in self.segments) / sum(s.length_mm for s in self.segments)


@dataclass
class CoupledPair:
    aggressor: TraceNet
    victim: TraceNet
    spacing_mm: float | None
    coupling_length_mm: float
    layer_id: int
    start_mm: tuple[float, float]
    end_mm: tuple[float, float]


class TraceExtractor:
    def __init__(self, board: BoardData):
        self._board = board
        self._signal_nets: list[str] | None = None
        self._nets: dict[str, TraceNet] = {}

    def extract_signal_nets(self) -> list[str]:
        if self._signal_nets is not None:
            return self._signal_nets
        all_nets = self._board.net_names()
        power = set(self._board.power_nets())
        power_lower = {n.upper() for n in power}
        signal = [n for n in all_nets if n.upper() not in power_lower]
        self._signal_nets = signal
        return signal

    def get_net(self, net_name: str) -> TraceNet:
        if net_name in self._nets:
            return self._nets[net_name]
        tracks = self._board.get_tracks_for_net(net_name)
        segments: list[TraceSegment] = []
        for t in tracks:
            sx = t.start.x * NM_TO_MM
            sy = t.start.y * NM_TO_MM
            ex = t.end.x * NM_TO_MM
            ey = t.end.y * NM_TO_MM
            length = math.hypot(ex - sx, ey - sy)
            if length < 1e-12:
                continue
            segments.append(TraceSegment(
                net_name=net_name,
                layer_id=t.layer,
                start_mm=(sx, sy),
                end_mm=(ex, ey),
                width_mm=t.width * NM_TO_MM,
                length_mm=length,
            ))
        net = TraceNet(net_name=net_name, segments=segments)
        self._nets[net_name] = net
        return net

    def nets_with_copper(self) -> list[str]:
        """Every net that has at least one copper track segment (signal OR power).

        The EM panel simulates any trace — field maps, the coreless current
        sensor and S-parameters are all valid on power rails such as +12V — so
        its net list must not be limited to signal nets.  Nets with no copper
        (floating ``unconnected-*`` pins, etc.) are excluded.
        """
        out: list[str] = []
        for name in self._board.net_names():
            if self.get_net(name).segments:
                out.append(name)
        return out

    def find_coupled_pairs(self, net_names: list[str] | None = None, max_spacing_mm: float = 3.0) -> list[CoupledPair]:
        if net_names is None:
            net_names = self.extract_signal_nets()
        if len(net_names) < 2:
            return []

        nets = {n: self.get_net(n) for n in net_names}
        pairs: list[CoupledPair] = []

        for i in range(len(net_names)):
            for j in range(i + 1, len(net_names)):
                net_a = nets[net_names[i]]
                net_b = nets[net_names[j]]
                if not net_a.segments or not net_b.segments:
                    continue
                common_layers = net_a.layers & net_b.layers
                for lid in common_layers:
                    segs_a = [s for s in net_a.segments if s.layer_id == lid]
                    segs_b = [s for s in net_b.segments if s.layer_id == lid]
                    for sa in segs_a:
                        for sb in segs_b:
                            coupling, spacing, _ = _check_parallel_coupling(
                                sa, sb, max_spacing_mm
                            )
                            if coupling > 0:
                                pairs.append(CoupledPair(
                                    aggressor=net_a,
                                    victim=net_b,
                                    spacing_mm=spacing,
                                    coupling_length_mm=coupling,
                                    layer_id=lid,
                                    start_mm=(0, 0),
                                    end_mm=(0, 0),
                                ))

        pairs.sort(key=lambda p: p.coupling_length_mm, reverse=True)
        return pairs


def _check_parallel_coupling(
    a: TraceSegment, b: TraceSegment, max_spacing_mm: float
) -> tuple[float, float | None, float]:
    ax1, ay1 = a.start_mm
    ax2, ay2 = a.end_mm
    bx1, by1 = b.start_mm
    bx2, by2 = b.end_mm

    adx, ady = ax2 - ax1, ay2 - ay1
    alen = math.hypot(adx, ady)
    if alen < 1e-12:
        return 0.0, None, 0.0
    a_ux, a_uy = adx / alen, ady / alen

    vec_to_b = (bx1 - ax1, by1 - ay1)
    proj = vec_to_b[0] * a_ux + vec_to_b[1] * a_uy
    proj = max(0, min(proj, alen))

    dist = _point_line_distance(bx1, by1, ax1, ay1, ax2, ay2)
    dist2 = _point_line_distance(bx2, by2, ax1, ay1, ax2, ay2)

    # Window of half-a-segment length around the projection point,
    # clipped to [0, alen]. (Clamp constants were swapped once: the
    # degenerate form always returned the full segment length.)
    coupling_start = max(0.0, min(proj - alen / 2, alen))
    coupling_end = min(alen, max(proj + alen / 2, 0.0))
    coupling_length = coupling_end - coupling_start

    min_dist = min(dist, dist2)
    if min_dist > max_spacing_mm:
        return 0.0, None, 0.0

    return max(coupling_length, 0.0), min_dist, proj


def _point_line_distance(
    px: float, py: float, x1: float, y1: float, x2: float, y2: float
) -> float:
    dx, dy = x2 - x1, y2 - y1
    if abs(dx) < 1e-12 and abs(dy) < 1e-12:
        return math.hypot(px - x1, py - y1)
    t = max(0, min(1, ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))
