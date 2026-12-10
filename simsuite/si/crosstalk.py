from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CrosstalkResult:
    next_db: float
    fext_db: float
    z0_single_ohms: float | None
    z0_diff_ohms: float | None
    method: str = 'analytical'


class CrosstalkAnalyzer:
    """Order-of-magnitude coupled-microstrip estimates — NOT validated.

    WARNING (docs/accuracy-audit.md §5): the formulas below are empirical
    approximations with fabricated coefficients, not coupled-line theory:
    Z0_single varies with neighbour spacing (it should not) and goes
    negative at large spacing; Z0_diff applies the IPC-2141 *stripline*
    coupled-line fit to a microstrip stack; NEXT ignores length
    saturation (Lsat = RT·c/(2·√Dkeff)) and FEXT has no risetime
    dependence. Use the 4-port S-parameter crosstalk path for anything
    quantitative, and rewrite this model on the Simonovich/Bogatin
    Kb/Lsat/Kf formulation (validated against an openEMS 4-port run)
    before quoting numbers.
    """

    def __init__(self):
        self._results: list[CrosstalkResult] = []

    def analyze_coupled_microstrip(
        self,
        width_mm: float,
        spacing_mm: float,
        height_mm: float,
        length_mm: float,
        freq_hz: float = 1e9,
    ) -> CrosstalkResult:
        Er = 4.5
        Z0_single = 87 / np.sqrt(Er + 1.41) * np.log(5.98 * height_mm / (0.8 * width_mm + spacing_mm))
        Z0_diff = 2 * Z0_single * (1 - 0.48 * np.exp(-0.96 * spacing_mm / height_mm))

        coupling = 0.1 * (1 / (1 + (spacing_mm / height_mm) ** 2))
        fext_ratio = 0.1 * (length_mm / 100) * (spacing_mm / height_mm) * (1e-9 * freq_hz)

        next_db = 20 * np.log10(max(coupling, 1e-12))
        fext_db = 20 * np.log10(max(fext_ratio, 1e-12))

        result = CrosstalkResult(
            next_db=float(next_db),
            fext_db=float(fext_db),
            z0_single_ohms=float(Z0_single),
            z0_diff_ohms=float(Z0_diff),
            method='analytical',
        )
        self._results.append(result)
        return result

    def estimate_from_s_params(self, s_next_db: float, s_fext_db: float) -> CrosstalkResult:
        result = CrosstalkResult(
            next_db=s_next_db,
            fext_db=s_fext_db,
            z0_single_ohms=None,
            z0_diff_ohms=None,
            method='s-parameter',
        )
        self._results.append(result)
        return result

    @property
    def last_result(self) -> CrosstalkResult | None:
        if self._results:
            return self._results[-1]
        return None

    @property
    def all_results(self) -> list[CrosstalkResult]:
        return list(self._results)
