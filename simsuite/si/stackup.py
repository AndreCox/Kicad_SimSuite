from __future__ import annotations

from dataclasses import dataclass, field

from simsuite.core.board import BoardData

ER_FR4 = 4.3
TAND_FR4 = 0.02
COPPER_THICKNESS_1OZ_MM = 0.035


@dataclass
class DielectricLayer:
    thickness_mm: float
    er: float = ER_FR4
    tan_delta: float = TAND_FR4
    name: str = ''
    is_prepreg: bool = True


@dataclass
class StackupBuild:
    layers: list[DielectricLayer] = field(default_factory=list)
    copper_thickness_mm: float = COPPER_THICKNESS_1OZ_MM
    n_copper_layers: int = 0

    @property
    def total_height_mm(self) -> float:
        return sum(l.thickness_mm for l in self.layers)


def build_stackup(board: BoardData, default_er: float = ER_FR4) -> StackupBuild:
    raw = board.stackup
    if not raw:
        return StackupBuild()

    dielectric_layers: list[DielectricLayer] = []
    gap_mm = 0.0
    last_copper_idx = -1

    for i, layer in enumerate(raw):
        if layer.is_copper:
            if last_copper_idx >= 0 and gap_mm > 0:
                top_name = raw[last_copper_idx].name
                bot_name = layer.name
                dielectric_layers.append(DielectricLayer(
                    thickness_mm=gap_mm,
                    er=default_er,
                    tan_delta=TAND_FR4,
                    name=f'{top_name}-{bot_name}',
                ))
            last_copper_idx = i
            gap_mm = 0.0
        else:
            gap_mm += layer.thickness_mm

    n_copper = sum(1 for l in raw if l.is_copper)
    if n_copper >= 2 and not dielectric_layers:
        # No dielectric layers detected — create a default substrate
        # from the accumulated gap between copper layers
        default_thickness = max(gap_mm, 0.2)
        copper_names = [l.name for l in raw if l.is_copper]
        name = f'{copper_names[0]}-{copper_names[-1]}' if len(copper_names) >= 2 else 'default-substrate'
        dielectric_layers.append(DielectricLayer(
            thickness_mm=default_thickness,
            er=default_er,
            tan_delta=TAND_FR4,
            name=name,
        ))

    return StackupBuild(
        layers=dielectric_layers,
        copper_thickness_mm=COPPER_THICKNESS_1OZ_MM,
        n_copper_layers=sum(1 for l in raw if l.is_copper),
    )
