from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from simsuite.core.board import BoardData


NET_VOLTAGE_HINTS: dict[str, float] = {
    '3V3': 3.3, '3.3V': 3.3, 'VCC3V3': 3.3, '+3.3V': 3.3,
    '5V': 5.0, 'VCC5V': 5.0, '+5V': 5.0, '5V0': 5.0,
    '12V': 12.0, 'VCC12V': 12.0, '+12V': 12.0,
    '1V8': 1.8, 'VCC1V8': 1.8, '+1.8V': 1.8,
    '1V2': 1.2, 'VCC1V2': 1.2, '+1.2V': 1.2,
    'VIN': None, 'Vin': None,
    'GND': 0.0, 'VSS': 0.0, 'GROUND': 0.0,
}

VRM_KEYWORDS = ['REGULATOR', 'VRM', 'BUCK', 'LDO', 'DC-DC', 'VOUT', 'POWER']


@dataclass
class SourceAssignment:
    pad_number: str
    x_mm: float
    y_mm: float
    voltage: float


@dataclass
class LoadAssignment:
    pad_number: str
    x_mm: float
    y_mm: float
    current_a: float


@dataclass
class PowerRail:
    net_name: str
    suggested_voltage: float | None = None
    voltage: float = 0.0
    sources: list[SourceAssignment] = field(default_factory=list)
    loads: list[LoadAssignment] = field(default_factory=list)
    ground_pads: list[tuple[float, float, str]] = field(default_factory=list)
    n_zones: int = 0
    n_tracks: int = 0
    n_pads: int = 0


class PowerTreeDetector:
    def __init__(self, board: BoardData):
        self._board = board
        self._rails: list[PowerRail] = []

    def scan(self) -> list[PowerRail]:
        self._rails.clear()
        seen_nets: set[str] = set()

        for zone in self._board.zones:
            if not zone.net:
                continue
            net_name = zone.net.name
            if net_name in seen_nets:
                continue
            seen_nets.add(net_name)
            if not net_name.strip():
                continue

            rail = PowerRail(net_name=net_name)
            rail.suggested_voltage = self._guess_voltage(net_name)
            if rail.suggested_voltage is not None:
                rail.voltage = rail.suggested_voltage

            rail.n_zones = len(self._board.get_zones_for_net(net_name))
            rail.n_tracks = len(self._board.get_tracks_for_net(net_name))

            pads = self._board.get_pads_for_net(net_name)
            rail.n_pads = len(pads)

            if rail.n_zones > 0 or rail.n_tracks > 0 or rail.n_pads > 0:
                self._rails.append(rail)

        self._rails.sort(key=lambda r: r.voltage if r.voltage is not None else 0, reverse=True)
        return self._rails

    @property
    def rails(self) -> list[PowerRail]:
        return list(self._rails)

    @staticmethod
    def _guess_voltage(net_name: str) -> float | None:
        upper = net_name.upper().strip()
        for pattern, voltage in NET_VOLTAGE_HINTS.items():
            if pattern.upper() in upper or upper == pattern.upper():
                return voltage
        return None
