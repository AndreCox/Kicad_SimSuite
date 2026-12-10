#!/usr/bin/env python3
"""Real-board power-delivery demo (headless).

Runs the SimSuite PI pipeline against a real ``.kicad_pcb`` board without a
KiCad GUI session.  Copper geometry is read through the ``pcbnew`` Python
bindings, every power rail is extracted per layer, meshed and solved as a DC
conduction problem with source/load boundary conditions placed on connector
and IC pads, and IR-drop / current-density figures are rendered.

The board used by default is the 6-layer UAS power distribution board
(PDB): battery input -> ideal-diode/eFuse -> Vout bus -> six motor channels,
with an LM5148 synchronous buck producing +12 V and an LDO producing +3.3 V.

Usage (interpreter must provide pcbnew plus numpy/shapely/scipy/matplotlib):

    python3 scripts/demo_pdb_power_delivery.py <board.kicad_pcb> \
        [--outdir DIR] [--cell 0.5] [--no-figures]

Skips cleanly (exit 0) when the pcbnew bindings are unavailable.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from math import cos, radians, sin
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

try:
    import pcbnew  # type: ignore
except ImportError:
    print('[demo-pdb] SKIP: pcbnew Python bindings not available in this '
          'interpreter (run with the system Python that ships KiCad).')
    sys.exit(0)

import matplotlib  # noqa: E402 — must follow the pcbnew guard above

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from shapely.geometry import Polygon  # noqa: E402

from simsuite.core.board import LayerInfo  # noqa: E402
from simsuite.pi.net_extractor import NetExtractor  # noqa: E402
from simsuite.pi.solver import PISolver  # noqa: E402

NM_TO_MM = 1e-6

# ---------------------------------------------------------------------------
#  Rail definitions
#
#  Voltages and load currents are stated assumptions for the demo (the board
#  is a battery-fed distribution board; no load specification ships with the
#  layout).  Source pads are connector/regulator pins, load pads are the
#  consumers each rail feeds.  Positions are resolved from the board at run
#  time by (reference, pad number); repeated pads (multi-pin connectors)
#  collapse to their centroid.
# ---------------------------------------------------------------------------
RAILS = [
    dict(net='Vin', v_nom=24.0, label='Vin — battery input',
         sources=[('U2', '1')],
         loads=[('U4', '1', 6.0)]),
    dict(net='Vout', v_nom=24.0, label='Vout — power bus',
         sources=[('U4', '2')],
         loads=[('J2', '1', 1.0), ('J3', '1', 1.0), ('J4', '1', 1.0),
                ('J5', '1', 1.0), ('J6', '1', 1.0), ('J7', '1', 1.0),
                ('U1', '12', 0.75), ('U8', '8', 0.01)]),
    dict(net='+12V', v_nom=12.0, label='+12 V — buck output',
         sources=[('R8', '2')],
         loads=[('U7', '1', 0.06), ('U7', '3', 0.06), ('U3', '1', 0.03),
                ('J1', '8', 0.10), ('FCC1', '7', 0.05)]),
    dict(net='+3.3V', v_nom=3.3, label='+3.3 V — logic',
         sources=[('U7', '5')],
         loads=[('IC2', '4', 0.15), ('IC2', '20', 0.10), ('J8', '1', 0.05),
                ('U6', '5', 0.05), ('U8', '6', 0.02)]),
]


# ---------------------------------------------------------------------------
#  Board bridge: pcbnew BOARD -> BoardData-compatible surface
# ---------------------------------------------------------------------------
class _Pt:
    __slots__ = ('x', 'y')

    def __init__(self, x: float, y: float):
        self.x = x
        self.y = y


class _NetRef:
    __slots__ = ('name',)

    def __init__(self, name: str):
        self.name = name


@dataclass
class _TrackShim:
    net: _NetRef
    layer: int          # logical (top -> bottom) layer id
    width: float        # nm
    start: _Pt          # nm
    end: _Pt            # nm


@dataclass
class _ViaShim:
    net: _NetRef
    position: _Pt       # nm
    diameter: float     # nm
    layer_start: int | None
    layer_end: int | None


@dataclass
class _PadShim:
    net: _NetRef
    ref: str
    number: str
    x_mm: float
    y_mm: float
    w_mm: float
    h_mm: float
    angle_deg: float
    layers: set = field(default_factory=set)   # logical ids


def _find_copper_layers(b) -> list[tuple[str, int]]:
    """Enabled copper layers ordered top -> bottom as (name, physical id).

    The KiCad layer enum assigns IDs to In1.Cu..In30.Cu even when the board
    does not implement them (GetLayerID returns a valid id for any enum
    name), so name-probing is unreliable.  Instead scan physical ids and
    keep only *enabled* layers whose standard name ends in '.Cu'.
    """
    out: list[tuple[str, int]] = []
    for lid in range(0, 96):
        try:
            if not b.IsLayerEnabled(lid):
                continue
            name = b.GetStandardLayerName(lid)
        except Exception:
            continue
        if name.endswith('.Cu'):
            out.append((name, lid))

    def _key(item):
        name, _lid = item
        if name == 'F.Cu':
            return (0, 0)
        if name == 'B.Cu':
            return (2, 0)
        m = re.match(r'In(\d+)\.Cu', name)
        return (1, int(m.group(1)) if m else 999)

    out.sort(key=_key)
    return out


def _stackup_thickness(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for m in re.finditer(
            r'\(layer "((?:F|B)\.Cu|In\d+\.Cu)".{0,200}?\(thickness ([\d.eE+-]+)\)',
            text, re.S):
        out[m.group(1)] = float(m.group(2))
    return out


def _board_bounds_mm(b) -> tuple[float, float, float, float] | None:
    try:
        bb = b.GetBoardEdgesBoundingBox()
    except Exception:
        return None
    try:
        o = bb.GetOrigin()
        s = bb.GetSize()
        x0, y0 = o.x * NM_TO_MM, o.y * NM_TO_MM
        w = s.x if hasattr(s, 'x') else s.GetWidth()
        h = s.y if hasattr(s, 'y') else s.GetHeight()
        return (x0, y0, x0 + w * NM_TO_MM, y0 + h * NM_TO_MM)
    except Exception:
        return None


def _sps_to_polygons(sps) -> list[Polygon]:
    """SHAPE_POLY_SET (filled zone) -> list of shapely Polygons in mm."""
    polys: list[Polygon] = []
    try:
        n_out = sps.OutlineCount()
    except Exception:
        return polys
    for oi in range(n_out):
        try:
            lc = sps.Outline(oi)
            n = lc.GetPointCount()
            if n < 3:
                continue
            ext = [(lc.CPoint(k).x * NM_TO_MM, lc.CPoint(k).y * NM_TO_MM)
                   for k in range(n)]
            holes = []
            n_holes = sps.HoleCount(oi)
            for hi in range(n_holes):
                hlc = sps.Hole(oi, hi)
                hn = hlc.GetPointCount()
                if hn >= 3:
                    holes.append([(hlc.CPoint(k).x * NM_TO_MM,
                                   hlc.CPoint(k).y * NM_TO_MM)
                                  for k in range(hn)])
            poly = Polygon(ext, holes)
            if not poly.is_valid:
                # Zone-fill outlines regularly self-intersect at pinch
                # points (clearance threads between neighbouring features).
                # buffer(0) repairs them; the result may split into a
                # MultiPolygon or a GeometryCollection.
                poly = poly.buffer(0)
            parts = getattr(poly, 'geoms', None)
            geoms = [g for g in (parts if parts is not None else [poly])
                     if getattr(g, 'geom_type', '') == 'Polygon']
            for g in geoms:
                if g.is_valid and g.area > 1e-9:
                    polys.append(g)
        except Exception:
            continue
    return polys


class PcbNewBridge:
    """BoardData-compatible adapter over a headless ``pcbnew.BOARD``.

    Layer ids are renumbered top -> bottom (F.Cu = 0 ... B.Cu = n-1) so the
    pipeline's via layer-range logic stays monotonic; all geometry is
    converted to the nm/mm conventions used by ``BoardData``.
    """

    def __init__(self, pcb_board, board_path: Path):
        self._b = pcb_board
        self._layers = _find_copper_layers(pcb_board)
        if not self._layers:
            raise RuntimeError('No copper layers found on board')
        self._phys2log = {phys: i for i, (name, phys) in enumerate(self._layers)}
        text = board_path.read_text(encoding='utf-8', errors='replace')
        thick = _stackup_thickness(text)
        self._copper = [
            LayerInfo(name, i, thick.get(name, 0.035), True)
            for i, (name, _phys) in enumerate(self._layers)
        ]
        self._bounds = _board_bounds_mm(pcb_board)
        self._tracks: list[_TrackShim] = []
        self._vias: list[_ViaShim] = []
        self._pad_list: list[_PadShim] = []
        self._zones: list[_NetRef] = []
        self._zone_polys: dict[tuple[str, int], list[Polygon]] = {}
        self._track_cache: dict[str, list[_TrackShim]] = {}
        self._extract()

    # -- extraction ---------------------------------------------------------
    def _extract(self) -> None:
        b = self._b
        copper_phys = {phys for _name, phys in self._layers}
        for item in b.Tracks():
            tname = type(item).__name__
            net = item.GetNetname()
            if tname == 'PCB_TRACK':
                phys = int(item.GetLayer())
                if phys not in self._phys2log or not net:
                    continue
                s, e = item.GetStart(), item.GetEnd()
                self._tracks.append(_TrackShim(
                    net=_NetRef(net), layer=self._phys2log[phys],
                    width=float(item.GetWidth()),
                    start=_Pt(float(s.x), float(s.y)),
                    end=_Pt(float(e.x), float(e.y))))
            elif tname == 'PCB_VIA':
                if not net:
                    continue
                pos = item.GetPosition()
                try:
                    diam = float(item.GetWidth(self._layers[0][1]))
                except Exception:
                    diam = 600000.0  # 0.6 mm pipeline default
                ls, le = None, None
                try:
                    sp = int(item.GetPrimaryDrillStartLayer())
                    ep = int(item.GetPrimaryDrillEndLayer())
                    ls = self._phys2log.get(sp)
                    le = self._phys2log.get(ep)
                except Exception:
                    pass
                self._vias.append(_ViaShim(
                    net=_NetRef(net), position=_Pt(float(pos.x), float(pos.y)),
                    diameter=diam, layer_start=ls, layer_end=le))
        for fp in b.Footprints():
            ref = fp.GetReference()
            try:
                fp_layers = fp.GetOrientationDegrees()
            except Exception:
                fp_layers = 0.0
            for pp in fp.Pads():
                net = pp.GetNetname()
                if not net:
                    continue
                pos = pp.GetPosition()
                try:
                    w, h = pp.GetSize()
                    w, h = float(w) * NM_TO_MM, float(h) * NM_TO_MM
                except Exception:
                    w = h = 0.5
                try:
                    ang = float(pp.GetOrientationDegrees())
                except Exception:
                    ang = fp_layers
                layers = set()
                try:
                    ls = pp.GetLayerSet()
                    for phys in copper_phys:
                        if ls.Contains(phys):
                            layers.add(self._phys2log[phys])
                except Exception:
                    phys = int(pp.GetLayer())
                    if phys in self._phys2log:
                        layers = {self._phys2log[phys]}
                self._pad_list.append(_PadShim(
                    net=_NetRef(net), ref=ref, number=str(pp.GetNumber()),
                    x_mm=pos.x * NM_TO_MM, y_mm=pos.y * NM_TO_MM,
                    w_mm=w, h_mm=h, angle_deg=ang, layers=layers))
                if len(layers) >= 2:
                    # Through-hole pin: a vertical conductor spanning every
                    # layer it touches.  The pipeline only stitches vias
                    # between layers, so register the barrel as a via as
                    # well — otherwise per-layer pad copper would be
                    # treated as disconnected islands.
                    self._vias.append(_ViaShim(
                        net=_NetRef(net),
                        position=_Pt(float(pos.x), float(pos.y)),
                        diameter=min(w, h) * 1e6,  # mm -> nm
                        layer_start=min(layers), layer_end=max(layers)))
        for z in b.Zones():
            net = z.GetNetname()
            if not net:
                continue
            self._zones.append(_NetRef(net))
            for phys in sorted(copper_phys):
                try:
                    if not z.HasFilledPolysForLayer(phys):
                        continue
                    sps = z.GetFilledPolysList(phys)
                except Exception:
                    continue
                polys = _sps_to_polygons(sps)
                if polys:
                    key = (net, self._phys2log[phys])
                    self._zone_polys.setdefault(key, []).extend(polys)

    # -- BoardData-compatible surface ---------------------------------------
    @property
    def copper_layers(self):
        return self._copper

    @property
    def vias(self):
        return self._vias

    @property
    def _pads(self):
        return self._pad_list

    @property
    def zones(self):
        return self._zones

    @property
    def nets(self):
        names = {t.net.name for t in self._tracks}
        names |= {v.net.name for v in self._vias}
        names |= {p.net.name for p in self._pads}
        names |= {z.name for z in self._zones}
        return names

    def net_names(self) -> list[str]:
        """BoardData-compatible: every net name (cf. BoardData.net_names)."""
        return sorted(self.nets)

    def power_nets(self) -> list[str]:
        """BoardData-compatible: power/ground rails by name.

        Reuses the shipped classifier so this adapter and production agree
        on what counts as a power net (audit §20).
        """
        from simsuite.core.board import is_power_net_name
        return sorted(n for n in self.nets if is_power_net_name(n))

    @property
    def tracks(self):
        return self._tracks

    def board_bounds_mm(self):
        return self._bounds

    def get_zone_polygons_for_net(self, name: str, lid: int):
        return self._zone_polys.get((name, lid), [])

    def get_tracks_for_net(self, name: str):
        if name not in self._track_cache:
            self._track_cache[name] = [t for t in self._tracks
                                       if t.net.name == name]
        return self._track_cache[name]

    def get_pad_polygons_for_net(self, name: str, lid: int):
        polys = []
        for p in self._pads:
            if p.net.name != name or lid not in p.layers:
                continue
            w2, h2 = p.w_mm / 2.0, p.h_mm / 2.0
            a = radians(p.angle_deg)
            ca, sa = cos(a), sin(a)
            pts = []
            for dx, dy in ((-w2, -h2), (w2, -h2), (w2, h2), (-w2, h2)):
                pts.append((p.x_mm + dx * ca - dy * sa,
                            p.y_mm + dx * sa + dy * ca))
            poly = Polygon(pts)
            if poly.is_valid and poly.area > 0:
                polys.append(poly)
        return polys

    def get_pads_for_net(self, name: str):
        return [p for p in self._pads if p.net.name == name]


# ---------------------------------------------------------------------------
#  Boundary-condition placement
# ---------------------------------------------------------------------------
def resolve_pad(bridge: PcbNewBridge, ref: str, number: str):
    """Centroid of all pads matching (reference, pad number), in mm."""
    cands = [(p.x_mm, p.y_mm) for p in bridge._pads
             if p.ref == ref and p.number == number]
    if not cands:
        raise KeyError(f'No pad {ref}.{number} on board')
    return (sum(x for x, _ in cands) / len(cands),
            sum(y for _, y in cands) / len(cands))


# ---------------------------------------------------------------------------
#  Plot helpers (same conventions as render_validation_images.py)
# ---------------------------------------------------------------------------
def _imshow(ax, grid, mesh, title, cmap='viridis', log=False, label='',
            tickfmt=None):
    g = np.asarray(grid, dtype=float).T  # rows -> y, cols -> x
    extent = [mesh.x0, mesh.x0 + mesh.nx * mesh.dx_mm,
              mesh.y0, mesh.y0 + mesh.ny * mesh.dy_mm]
    if log:
        g = np.where(np.isfinite(g) & (g > 0), g, np.nan)
        if np.isfinite(g).any():
            im = ax.imshow(g, origin='lower', extent=extent, aspect='equal',
                           cmap=cmap, norm=LogNorm())
            cb = plt.colorbar(im, ax=ax)
        else:
            # Degenerate field (e.g. zero current everywhere): show an
            # empty frame instead of crashing the LogNorm colorbar.
            im = ax.imshow(np.zeros(g.shape), origin='lower', extent=extent,
                           aspect='equal', cmap=cmap, vmin=0, vmax=1)
            ax.text(0.5, 0.5, 'no data', transform=ax.transAxes,
                    ha='center', va='center', color='0.4')
            cb = None
    else:
        im = ax.imshow(g, origin='lower', extent=extent, aspect='equal',
                       cmap=cmap)
        cb = plt.colorbar(im, ax=ax)
    if cb is not None and label:
        cb.set_label(label)
    if cb is not None and tickfmt is not None:
        cb.ax.yaxis.set_major_formatter(FuncFormatter(tickfmt))
    ax.set_title(title, fontsize=10)
    ax.set_xlabel('x [mm]')
    ax.set_ylabel('y [mm]')
    return im


def _mark_bc(ax, sources, loads):
    for (x, y) in sources:
        ax.plot(x, y, '*', color='lime', markersize=14,
                markeredgecolor='k', zorder=5)
    for (x, y, _amps) in loads:
        ax.plot(x, y, 'o', color='red', markersize=6,
                markeredgecolor='k', zorder=5)


def _worst_layer(results) -> int:
    best, best_v = None, np.inf
    for lid, vg in results.voltage_grid.items():
        if vg is None:
            continue
        v = np.nanmin(vg)
        if v < best_v:
            best, best_v = lid, v
    return best


def _dominant_layer(results) -> int:
    """Layer carrying the most copper (most solved cells).

    The figures used to pick the *worst-drop* layer, which on a mixed
    stackup is often the thinnest, least-connected one (e.g. F.Cu holding
    only a small island while the full-board pour lives on inner layers).
    Rendering that layer shows the connector pins as isolated squares even
    though they are tied to the pour through their through-hole barrels.
    Picking the dominant-copper layer shows the plane that actually
    carries the current, so source and loads appear on connected copper.
    """
    best, best_n = None, -1
    for lid, vg in results.voltage_grid.items():
        if vg is None:
            continue
        n = int(np.isfinite(vg).sum())
        if n > best_n:
            best, best_n = lid, n
    return best if best is not None else 0


# ---------------------------------------------------------------------------
#  Figures
# ---------------------------------------------------------------------------
def fig_copper_overview(extractions, bounds, outdir: Path) -> Path | None:
    """Per-rail copper extraction across all layers (2x2)."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 11))
    cmap = plt.get_cmap('turbo')
    for ax, (rail, ext) in zip(axes.flat, extractions):
        active = [l for l in ext.layers
                  if l.copper_polygon and not l.copper_polygon.is_empty]
        n = len(active)
        for k, layer in enumerate(active):
            color = cmap(k / max(n - 1, 1))
            poly = layer.copper_polygon
            geoms = poly.geoms if poly.geom_type == 'MultiPolygon' else [poly]
            for g in geoms:
                xs, ys = g.exterior.xy
                ax.fill(xs, ys, color=color, alpha=0.55, linewidth=0)
                for hole in g.interiors:
                    hx, hy = hole.xy
                    ax.fill(hx, hy, color='white', alpha=1.0, linewidth=0)
        if bounds:
            x0, y0, x1, y1 = bounds
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0,
                                   fill=False, edgecolor='k', lw=1.2))
        area = sum(l.copper_polygon.area for l in active)
        ax.set_title(f'{rail["label"]}  ({n} layers, {area:.0f} mm²)',
                     fontsize=10)
        ax.set_aspect('equal')
        ax.set_xlabel('x [mm]')
        ax.set_ylabel('y [mm]')
    fig.suptitle('PDB power rails — extracted copper per layer', fontsize=13)
    fig.text(0.5, 0.005,
             'Fill colour encodes layer order, top (F.Cu) to bottom (B.Cu); '
             'black rectangle = board outline.',
             ha='center', fontsize=9, color='0.3')
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    out = outdir / 'fig10_pdb_copper.png'
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def fig_vout_irdrop(results, mesh, sources, loads, v_nom, outdir: Path,
                    layer_names=None):
    lid = _dominant_layer(results)
    lname = layer_names[lid] if layer_names else f'layer {lid}'
    vg = results.voltage_grid[lid]
    drop = (v_nom - vg) * 1e3  # mV
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    _imshow(axes[0], vg, mesh, f'Vout voltage — {lname}',
            cmap='viridis', label='V [V]',
            tickfmt=lambda v, _p: f'{v:.4f}')
    _mark_bc(axes[0], sources, loads)
    _imshow(axes[1], drop, mesh,
            f'Vout IR drop — {lname}  (max {np.nanmax(drop):.1f} mV)',
            cmap='inferno', label='ΔV [mV]')
    _mark_bc(axes[1], sources, loads)
    fig.suptitle('Vout power bus — 24 V, 6 × 1 A motor channels + buck load',
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = outdir / 'fig11_pdb_vout_irdrop.png'
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def fig_rail_comparison(extractions_results, outdir: Path, layer_names=None):
    """1x4 IR-drop maps, one per rail (mV)."""
    n = len(extractions_results)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.6))
    if n == 1:
        axes = [axes]
    for ax, (rail, results, mesh, sources, loads) in zip(axes,
                                                         extractions_results):
        lid = _dominant_layer(results)
        lname = layer_names[lid] if layer_names else f'layer {lid}'
        vg = results.voltage_grid[lid]
        drop = (rail['v_nom'] - vg) * 1e3
        _imshow(ax, drop, mesh,
                f'{rail["label"]}\nΔV max {np.nanmax(drop):.1f} mV '
                f'({lname})', cmap='inferno', label='ΔV [mV]')
        _mark_bc(ax, sources, loads)
    fig.suptitle('IR drop by rail (source ★, loads ●)', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = outdir / 'fig12_pdb_rail_comparison.png'
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def fig_current_density(results, mesh, outdir: Path, layer_names=None):
    lid = _dominant_layer(results)
    lname = layer_names[lid] if layer_names else f'layer {lid}'
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    _imshow(axes[0], results.current_density[lid], mesh,
            f'Vout sheet current density |J| — {lname}',
            cmap='plasma', log=True, label='|J| [A/m]')
    if results.power_dissipation and lid in results.power_dissipation:
        _imshow(axes[1], results.power_dissipation[lid], mesh,
                f'Vout power density — {lname}',
                cmap='hot', log=True, label='P [W/m²]')
    else:
        axes[1].axis('off')
    fig.suptitle('Vout current distribution', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = outdir / 'fig13_pdb_current_density.png'
    # bbox_inches='tight': the x-axis labels clipped at the bottom edge
    # (README figure review)
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
#  Main
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('board', type=Path, help='path to .kicad_pcb')
    ap.add_argument('--outdir', type=Path,
                    default=REPO / 'validation_images')
    ap.add_argument('--cell', type=float, default=0.5,
                    help='mesh cell size in mm (default 0.5)')
    ap.add_argument('--no-figures', action='store_true')
    args = ap.parse_args()

    if not args.board.exists():
        print(f'[demo-pdb] ERROR: board not found: {args.board}')
        return 2
    args.outdir.mkdir(parents=True, exist_ok=True)

    print(f'[demo-pdb] Loading {args.board}')
    board = pcbnew.LoadBoard(str(args.board))
    bridge = PcbNewBridge(board, args.board)
    layers = [(l.name, l.id, l.thickness_mm) for l in bridge.copper_layers]
    print(f'[demo-pdb] Copper layers (top->bottom): '
          f'{", ".join(f"{n}(id={i}, {t} mm)" for n, i, t in layers)}')
    print(f'[demo-pdb] Geometry: {len(bridge.tracks)} tracks, '
          f'{len(bridge.vias)} vias, {len(bridge._pads)} pads, '
          f'{len(bridge.zones)} zones, bounds={bridge.board_bounds_mm()}')

    extractor = NetExtractor(bridge)
    summary = {}
    rail_results = []
    for rail in RAILS:
        net = rail['net']
        v_nom = rail['v_nom']
        try:
            sources_xy = [resolve_pad(bridge, r, p) for r, p in rail['sources']]
            loads_xy = [(x, y, a) for (r, p, a) in rail['loads']
                        for (x, y) in [resolve_pad(bridge, r, p)]]
        except KeyError as e:
            print(f'[demo-pdb] WARNING: skipping {net}: {e}')
            continue
        # Overlap rasterization: real-board tracks are often narrower than
        # the mesh cell (10 mil traces on a 0.5 mm grid); point-in-polygon
        # rasterization would dash them into disconnected islands.
        solver = PISolver(bridge, extractor, cell_size_mm=args.cell,
                          rasterize='overlap')
        total_loads = sum(load[2] for load in loads_xy)
        print(f'\n[demo-pdb] === {rail["label"]} ({v_nom} V, '
              f'{len(loads_xy)} loads, {total_loads:.2f} A) ===')
        results = solver.solve(net,
                               voltage_sources=[(x, y, v_nom)
                                                for x, y in sources_xy],
                               current_loads=loads_xy,
                               voltage=v_nom)
        mesh = solver.mesh
        # Sanity: no voltage overshoot beyond the iterative-solver noise
        # floor (~mV for CG+ILUT), no negative voltages, and KCL closure
        # within 1% of the total current.
        ok = (results.v_max <= v_nom + 2e-3 and results.v_min >= -2e-3
              and abs(results.kcl_error)
              <= 1e-2 * max(results.i_total, 1e-9) + 1e-4)
        lid = _worst_layer(results)
        summary[net] = dict(
            v_nom=v_nom,
            i_loads_a=total_loads,
            v_min=round(results.v_min, 6),
            v_max=round(results.v_max, 6),
            ir_drop_max_mv=round(results.ir_drop_max * 1e3, 3),
            worst_layer=lid,
            n_nodes=results.n_nodes,
            kcl_error=results.kcl_error,
            i_total_a=round(results.i_total, 4),
            converged=results.converged,
            iterations=results.iterations,
            residual_norm=results.residual_norm,
            solver_method=results.solver_method,
            sanity_ok=bool(ok),
        )
        print(f'[demo-pdb]   V range: {results.v_min:.4f} .. {results.v_max:.4f} V'
              f'   IR drop max: {results.ir_drop_max * 1e3:.2f} mV'
              f'   I_total: {results.i_total:.3f} A'
              f'   KCL err: {results.kcl_error:.2e}')
        print(f'[demo-pdb]   nodes: {results.n_nodes}, worst layer: {lid}, '
              f'solver: {results.solver_method} '
              f'({results.iterations} iters, converged={results.converged}, '
              f'residual={results.residual_norm:.2e}), '
              f'sanity: {"OK" if ok else "FAIL"}')
        rail_results.append((rail, results, mesh, sources_xy, loads_xy))

    if not args.no_figures and rail_results:
        layer_names = [l.name for l in bridge.copper_layers]
        extractions = []
        for rail, _res, _mesh, _s, _l in rail_results:
            extractions.append((rail, extractor.extract(rail['net'])))
        made = []
        p = fig_copper_overview(extractions, bridge.board_bounds_mm(),
                                args.outdir)
        if p:
            made.append(p.name)
        vout = next((rr for rr in rail_results if rr[0]['net'] == 'Vout'),
                    rail_results[0])
        p = fig_vout_irdrop(vout[1], vout[2], vout[3], vout[4],
                            vout[0]['v_nom'], args.outdir, layer_names)
        if p:
            made.append(p.name)
        p = fig_rail_comparison(rail_results, args.outdir, layer_names)
        if p:
            made.append(p.name)
        p = fig_current_density(vout[1], vout[2], args.outdir, layer_names)
        if p:
            made.append(p.name)
        print(f'[demo-pdb] Figures: {", ".join(made)} -> {args.outdir}')

    out_json = args.outdir / 'pdb_results.json'
    out_json.write_text(json.dumps(summary, indent=2))
    print(f'[demo-pdb] Summary -> {out_json}')
    all_ok = all(s['sanity_ok'] for s in summary.values()) and summary
    print(f'[demo-pdb] {"ALL RAILS PASS sanity checks" if all_ok else "SANITY FAILURES PRESENT"}')
    return 0 if all_ok else 1


if __name__ == '__main__':
    sys.exit(main())
