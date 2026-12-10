"""Touchstone (.sNp) file parser for result viewing.

Minimal, dependency-free reader for the Touchstone formats openEMS and
scikit-rf write: frequency in HZ/KHZ/MHZ/GHZ, parameter data in
RI / DB / MA, real or complex reference.  Returns a plain dataclass so
UI code never touches parsing details.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

_FREQ_MULT = {"HZ": 1.0, "KHZ": 1e3, "MHZ": 1e6, "GHZ": 1e9}


@dataclass
class TouchstoneData:
    """Parsed two-component-per-element S-parameter sweep."""

    freq_hz: np.ndarray  # shape (N,)
    n_ports: int
    # s[i, j] -> complex array shape (N,)
    s: dict[tuple[int, int], np.ndarray] = field(default_factory=dict)

    def db(self, i: int, j: int) -> np.ndarray:
        """|S_ij| in dB (clipped to avoid log(0))."""
        mag = np.abs(self.s[(i, j)])
        return 20.0 * np.log10(np.maximum(mag, 1e-12))

    def pair_labels(self) -> list[tuple[int, int]]:
        """All (i, j) index pairs present, row-major."""
        return sorted(self.s.keys())


def _to_complex(vals: list[float], fmt: str) -> list[complex]:
    """Convert raw numbers to complex S-parameter elements per data format."""
    out: list[complex] = []
    if fmt not in ("RI", "DB", "MA"):
        raise ValueError(
            f"unsupported data format '{fmt}' (expected RI, DB or MA)")
    for k in range(0, len(vals) - 1, 2):
        a, b = vals[k], vals[k + 1]
        if fmt == "RI":
            out.append(complex(a, b))
        elif fmt == "MA":
            ang = np.deg2rad(b)
            out.append(complex(a * np.cos(ang), a * np.sin(ang)))
        else:  # DB
            mag = 10.0 ** (a / 20.0)
            ang = np.deg2rad(b)
            out.append(complex(mag * np.cos(ang), mag * np.sin(ang)))
    return out


def parse_touchstone(path: str | Path) -> TouchstoneData:
    """Parse a Touchstone file.

    Supports the common single-block layouts:
      * one data row per frequency holding all N^2 elements
        (what openEMS writes for 2-port runs), and
      * one row per (frequency, element) pair.

    Raises ValueError on malformed input so callers can surface it.
    """
    path = Path(path)
    fmt = {"param": "S", "freq": "HZ", "data": "RI", "ref": "R"}
    freqs: list[float] = []
    # rows[freq_index] -> list of complex values in file order
    rows: list[list[complex]] = []

    with open(path, encoding="utf-8", errors="replace") as fh:
        for lineno, raw in enumerate(fh, 1):
            line = raw.strip()
            if not line or line.startswith("!"):
                continue
            if line.startswith("#"):
                parts = line[1:].split()
                if len(parts) >= 4:
                    fmt["freq"], fmt["param"], fmt["data"], fmt["ref"] = (
                        parts[0].upper(), parts[1].upper(),
                        parts[2].upper(), parts[3].upper(),
                    )
                continue
            vals = line.replace(",", " ").split()
            try:
                nums = [float(v) for v in vals]
            except ValueError as exc:
                raise ValueError(f"{path}:{lineno}: non-numeric token") from exc
            if not nums:
                continue
            freqs.append(nums[0] * _FREQ_MULT.get(fmt["freq"], 1.0))
            rows.append(_to_complex(nums[1:], fmt["data"]))

    if not freqs:
        raise ValueError(f"{path}: no data rows found")

    n_per_row = len(rows[0])
    if n_per_row == 0:
        raise ValueError(f"{path}: data rows carry no values")
    if len({len(r) for r in rows}) != 1:
        raise ValueError(f"{path}: ragged data rows (mixed formats?)")

    n_rows = len(rows)
    n_uniq = len(set(freqs))  # layout B repeats each frequency N^2 times
    s: dict[tuple[int, int], np.ndarray] = {}
    n_ports = 1
    freq_out = np.array(freqs)

    # Layout A: one row per frequency holding the whole N^2-element matrix.
    root = round(n_per_row ** 0.5)
    if n_rows == n_uniq and root * root == n_per_row:
        n_ports = max(root, 1)
        for i in range(n_ports):
            for j in range(n_ports):
                k = i * n_ports + j
                s[(i, j)] = np.array([r[k] for r in rows])

    # Layout B: one row per element — N^2 rows share each frequency.
    if not s and n_per_row == 1 and n_uniq > 0 and n_rows % n_uniq == 0:
        per = n_rows // n_uniq
        root = round(per ** 0.5)
        if root * root == per and root >= 1:
            n_ports = root
            freq_out = np.array(freqs[::per])
            for i in range(n_ports):
                for j in range(n_ports):
                    k = i * n_ports + j
                    s[(i, j)] = np.array(
                        [rows[f * per + k] for f in range(n_uniq)])

    if not s:
        raise ValueError(
            f"{path}: cannot reconcile {n_rows} rows of "
            f"{n_per_row} values with an S-matrix layout")

    return TouchstoneData(freq_hz=freq_out, n_ports=n_ports, s=s)
