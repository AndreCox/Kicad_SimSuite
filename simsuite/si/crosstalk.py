"""Analytical crosstalk estimation for coupled PCB traces.

Model
-----
Quasi-TEM coupled-microstrip impedances from the Hammerstad-Jensen (H-J)
closed-form equations, combined with the NEXT/FEXT saturation framework
of Simonovich ("Coupled Transmission Lines and Crosstalk", LAMSIM
whitepaper Issue 01, 2022-06-13) and Bogatin ("Signal Integrity
Simplified", ch. 15):

    NEXT (backward crosstalk, matched terminations):
        Vb = Kb * Va * min(1, L/Lsat)          Kb = (Ke + Km)/4
    FEXT (far-end crosstalk, peak of the pulse at TD):
        Vf = (Va/2) * (Ke - Km) * TD/TR

with per-unit-length coupling coefficients extracted by quasi-TEM
even/odd mode decomposition (valid for inhomogeneous microstrip —
the modes carry different delays td_x = √εeff_x/c):

    Km = M/L  = (Z0e·td_e − Z0o·td_o) / (Z0e·td_e + Z0o·td_o)
    Ke = Cc/Cg = (td_o/Z0o − td_e/Z0e) / (2·td_e/Z0e)

(Kb = (Ke+Km)/4 in the injected-wave normalisation; Bogatin's Ke′ =
Cc/(Cg+Cc) differs only at second order in coupling — see
_coupling_coefficients.)

    Lsat = TR * c / (2 * sqrt(Dkeff))       (Simonovich eq. 4)
    TD   = L * sqrt(Dkeff) / c              (one-way delay)
    Dkeff = effective permittivity of the single trace (H-J).

Derivation of the Kb/Kf coefficients (documented so it can be audited):
a step on the aggressor injects, per unit length dz at position z, a
shunt current Cc*dV1/dt*dz and a series EMF M*dI1/dt*dz into the victim.
A shunt current I on a line matched at both ends launches waves of
amplitude I*Z0/2 each way; a series EMF e launches e/2 each way.  The
backward waves launched within z < v*TR/2 all arrive at the near end
while the edge is still rising (this is exactly Simonovich's saturation
condition TD = TR/2, hence Lsat = v*TR/2); integrating over that window
gives Vb_sat = (Va/4)*(Ke+Km).  The forward contributions from every z
arrive simultaneously at TD and *subtract* (Ke-Km), which vanishes at
first order for homogeneous dielectric (stripline — exactly under the
Ke' = Cc/(Cg+Cc) normalisation; the implemented Ke = Cc/Cg leaves a
second-order positive residual Cc^2/(Cg*(Cg+Cc))) and is negative for
microstrip (Km > Ke) — consistent with the negative-going FEXT pulse of
a rising aggressor edge (Simonovich figs. 5/6).  A rigorous two-mode
(even/odd arrival) ramp simulation confirms the sign for every
weak-to-moderate coupled geometry (audit §22); at low er and strong
coupling the Ke normalisation can flip the sign while the mode-delay
picture stays negative, so such geometries are flagged in `validity`.

References
----------
[1] E. Simonovich, "Coupled Transmission Lines and Crosstalk",
    LAMSIM whitepaper Issue 01, 2022-06-13 (blog 2022-08-14; originally
    Signal Integrity Journal 2022-08-09) — Lsat/Kb/Kf framework,
    eqs. 3-11; eq. 11 is the FEXT form below with Len folded into TD.
[2] KiCad `transline_calculations/coupled_microstrip.cpp` — static
    (no soldermask) Hammerstad-Jensen coupled-microstrip equations:
    thickness correction, even/odd filling factors, Z0e/Z0o chains.
    Transcribed from docs.kicad.org/doxygen (KiCad 10.x).
[3] LibreTexts, "Microwave and RF Design II — Transmission Lines",
    §5.6 (H-J coupled-line formulas; accuracy better than 1% for
    0.1 <= u <= 10 and g > 0.01; Zdiff = 2*Z0o).
[4] QUCS tech notes node75 — H-J single-line Z0/εeff (eqs. 11.4-11.6,
    11.15-11.18; <0.01% impedance accuracy for W/h <= 1).
[5] E. Bogatin, "Signal Integrity Simplified", ch. 15 — NEXT/FEXT
    coefficient conventions (Ke, Km).

Validity / accuracy
-------------------
- Quasi-TEM, symmetric pair over a solid ground plane, static
  (no soldermask, no dispersion).
- H-J bounds per [2]/[3]: coupled impedances <1% for 0.1 <= u <= 10,
  g > 0.01; single line <0.03% for W/h <= 1000 ([4]).
- Thickness handled through the effective-width correction Δu
  (Hammerstad, per [2]); the second-order εeff thickness refinement
  is omitted (error << 1% for t/h <= 0.2).
- The NEXT/FEXT amplitudes are engineering estimates: the Kb/Kf
  derivation assumes weak coupling and superposition of injected
  waves.  Cross-check against the rigorous two-mode plateau
  (Va/4)*|dTD|/TR puts |Vf| within a factor ~1.5-2 — dominated by the
  Va vs VaFE reference convention (Simonovich eqs. 10/11 refer to the
  far-end aggressor, ~Va/2 for matched terminations) and the Ke vs Ke'
  normalisation; the sign is robust across the H-J grid (audit §22).
  Validate with a 2D field solver or a 4-port FDTD run before quoting
  absolute dB values for critical designs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# Free-space impedance used by Hammerstad-Jensen (Ω).
ZF0 = 376.73
# Speed of light in mm/ns.
C_MM_PER_NS = 299.792458
# 10-90% rise time used when only a frequency is given: TR ≈ 0.35/f.
RISE_TIME_COEFF = 0.35


@dataclass
class CrosstalkResult:
    """Crosstalk estimate for a coupled trace pair.

    Amplitudes are referred to a 1 V aggressor step unless
    ``aggressor_v`` is given; ``next_db``/``fext_db`` are 20·log10 of
    the magnitude ratio |Vb|/Va and |Vf|/Va.
    """

    next_db: float          # NEXT level in dB (negative = attenuation)
    fext_db: float          # FEXT level in dB
    z0_single_ohms: float   # single-trace characteristic impedance
    z0_diff_ohms: float     # differential impedance = 2 * Z0_odd
    method: str             # 'hammerstad-jensen' or 's-parameter'
    z0_even_ohms: float = 0.0     # even-mode impedance Z0e
    z0_odd_ohms: float = 0.0      # odd-mode impedance Z0o
    ke: float = 0.0               # capacitive coupling coeff Cc/Cg
    km: float = 0.0               # inductive coupling coeff M/L
    kb: float = 0.0               # NEXT coefficient (Ke+Km)/4
    next_v: float = 0.0           # NEXT amplitude at Va=1 V (saturated)
    fext_v: float = 0.0           # signed FEXT peak at Va=1 V
    lsat_mm: float = 0.0          # NEXT saturation length
    td_ns: float = 0.0            # one-way propagation delay
    er_eff: float = 0.0           # Dkeff (single-line εeff)
    validity: str = ''            # non-empty when outside H-J bounds


class CrosstalkAnalyzer:
    """Analytical + S-parameter crosstalk estimation."""

    def __init__(self) -> None:
        self._results: list[CrosstalkResult] = []

    @property
    def last_result(self) -> CrosstalkResult | None:
        if self._results:
            return self._results[-1]
        return None

    @property
    def all_results(self) -> list[CrosstalkResult]:
        """Every result produced this session (chronological)."""
        return list(self._results)

    # ------------------------------------------------------------------
    # Hammerstad-Jensen building blocks (transcribed from [2]/[4]).
    # ------------------------------------------------------------------

    @staticmethod
    def _delta_u_thickness(u: float, t_h: float) -> float:
        """Hammerstad effective-width correction Δu = ΔW/h ([2])."""
        if t_h <= 0.0:
            return 0.0
        return (1.25 * t_h / math.pi) * (
            1.0
            + math.log(
                (2.0 + (4.0 * math.pi * u - 2.0)
                 / (1.0 + math.exp(-100.0 * (u - 1.0 / (2.0 * math.pi)))))
                / t_h
            )
        )

    @staticmethod
    def _a_factor(u: float) -> float:
        """H-J εeff exponent factor a(u) ([3]/[4])."""
        return (1.0
                + math.log((u ** 4 + (u / 52.0) ** 2) / (u ** 4 + 0.432)) / 49.0
                + math.log(1.0 + (u / 18.1) ** 3) / 18.7)

    @staticmethod
    def _b_factor(er: float) -> float:
        """H-J εeff exponent factor b(εr) ([3]/[4])."""
        return 0.564 * ((er - 0.9) / (er + 3.0)) ** 0.053

    @classmethod
    def _single_line(cls, u: float, er: float) -> tuple[float, float]:
        """Single microstrip (Z0, εeff) at width parameter u ([4]).

        QUCS eqs. 11.4-11.6 (Z0) and 11.15-11.18 (εeff).
        """
        f_u = 6.0 + (2.0 * math.pi - 6.0) * math.exp(
            -(30.666 / u) ** 0.7528)
        z_l1 = (ZF0 / (2.0 * math.pi)) * math.log(
            f_u / u + math.sqrt(1.0 + (2.0 / u) ** 2))
        a, b = cls._a_factor(u), cls._b_factor(er)
        er_eff = (er + 1.0) / 2.0 + (er - 1.0) / 2.0 * (1.0 + 10.0 / u) ** (-a * b)
        return z_l1 / math.sqrt(er_eff), er_eff

    @classmethod
    def _coupled_modes(cls, u_t: float, g: float, er: float,
                       z0_single: float, er_eff_single: float):
        """Static H-J coupled-microstrip Z0e/Z0o and mode εeff ([2]).

        Returns (z0e, z0o, er_eff_e, er_eff_o).  Soldermask and
        dispersion corrections are intentionally omitted (static model).
        """
        # --- even mode filling factor → εeff_e ---
        v = u_t * (20.0 + g * g) / (10.0 + g * g) + g * math.exp(-g)
        a_e = cls._a_factor(v)
        b_e = cls._b_factor(er)
        q_inf_e = (1.0 + 10.0 / v) ** (-a_e * b_e)
        er_eff_e = 0.5 * (er + 1.0) + 0.5 * (er - 1.0) * q_inf_e

        # --- odd mode filling factor → εeff_o ---
        b_odd = 0.747 * er / (0.15 + er)
        c_odd = b_odd - (b_odd - 0.207) * math.exp(-0.414 * u_t)
        d_odd = 0.593 + 0.694 * math.exp(-0.562 * u_t)
        q_inf_o = math.exp(-c_odd * g ** d_odd)
        a_o = 0.7287 * (er_eff_single - 0.5 * (er + 1.0)) * (
            1.0 - math.exp(-0.179 * u_t))
        er_eff_o = (0.5 * (er + 1.0) + a_o - er_eff_single) * q_inf_o \
            + er_eff_single

        # --- even-mode impedance ---
        q1 = 0.8695 * u_t ** 0.194
        q2 = 1.0 + 0.7519 * g + 0.189 * g ** 2.31
        q3 = (0.1975 + (16.6 + (8.4 / g) ** 6.0) ** (-0.387)
              + math.log(g ** 10.0 / (1.0 + (g / 3.4) ** 10.0)) / 241.0)
        q4 = 2.0 * q1 / (q2 * (math.exp(-g) * u_t ** q3
                               + (2.0 - math.exp(-g)) * u_t ** (-q3)))
        z0e = z0_single * math.sqrt(er_eff_single / er_eff_e) / (
            1.0 - math.sqrt(er_eff_e) * q4 * z0_single / ZF0)

        # --- odd-mode impedance ---
        q5 = 1.794 + 1.14 * math.log(
            1.0 + 0.638 / (g + 0.517 * g ** 2.43))
        q6 = (0.2305 + math.log(g ** 10.0 / (1.0 + (g / 5.8) ** 10.0)) / 281.3
              + math.log(1.0 + 0.598 * g ** 1.154) / 5.1)
        q7 = (10.0 + 190.0 * g * g) / (1.0 + 82.3 * g ** 3)
        q8 = math.exp(-6.5 - 0.95 * math.log(g) - (g / 0.15) ** 5.0)
        q9 = math.log(q7) * (q8 + 1.0 / 16.5)
        q10 = (q2 * q4 - q5 * math.exp(math.log(u_t) * q6
                                       * u_t ** (-q9))) / q2
        z0o = z0_single * math.sqrt(er_eff_single / er_eff_o) / (
            1.0 - math.sqrt(er_eff_o) * q10 * z0_single / ZF0)

        return z0e, z0o, er_eff_e, er_eff_o

    # ------------------------------------------------------------------
    # Coupling coefficients from mode impedances + mode delays.
    #
    # Quasi-TEM even/odd decomposition of a symmetric pair (valid for
    # inhomogeneous dielectric — microstrip — because the modes have
    # different delays):
    #   L_e = Z0e*td_e = L+M,   L_o = Z0o*td_o = L-M
    #   C_e = td_e/Z0e = Cg,    C_o = td_o/Z0o = Cg+2Cc
    # with td_x = sqrt(eps_eff_x)/c.  Hence
    #   Km = M/L  = (L_e - L_o)/(L_e + L_o)
    #   Ke = Cc/Cg = (C_o - C_e)/(2*C_e)
    # Bogatin's normalisation Ke' = Cc/(Cg+Cc) = (C_o-C_e)/(C_o+C_e)
    # agrees with Km exactly for homogeneous dielectric (stripline);
    # Ke and Ke/(1+Ke) differ only at second order in coupling.
    # ------------------------------------------------------------------

    @staticmethod
    def _coupling_coefficients(z0e: float, z0o: float,
                               er_eff_e: float, er_eff_o: float):
        """(Ke, Km, Kb) via even/odd mode decomposition — see block
        comment above.  Kb = (Ke+Km)/4 per the injected-wave derivation
        in the module docstring."""
        td_e = math.sqrt(er_eff_e)
        td_o = math.sqrt(er_eff_o)
        l_e = z0e * td_e          # ∝ L + M
        l_o = z0o * td_o          # ∝ L − M
        c_e = td_e / z0e          # ∝ Cg
        c_o = td_o / z0o          # ∝ Cg + 2Cc
        km = (l_e - l_o) / (l_e + l_o)
        ke = (c_o - c_e) / (2.0 * c_e)
        return ke, km, 0.25 * (ke + km)

    # ------------------------------------------------------------------
    # Public API.
    # ------------------------------------------------------------------

    def analyze_coupled_microstrip(
        self,
        width_mm: float,
        spacing_mm: float,
        height_mm: float,
        length_mm: float,
        freq_hz: float = 1e9,
        *,
        er: float = 4.5,
        thickness_mm: float = 0.035,
        risetime_ns: float | None = None,
        aggressor_v: float = 1.0,
    ) -> CrosstalkResult:
        """Estimate NEXT/FEXT for a symmetric coupled-microstrip pair.

        Parameters
        ----------
        width_mm, spacing_mm, height_mm, length_mm
            Pair geometry (trace width, edge-to-edge spacing,
            dielectric height below the traces, coupling length).
        freq_hz
            Used only to derive a default rise time when
            ``risetime_ns`` is not given (TR ≈ 0.35/f).
        er
            Substrate relative permittivity (default FR-4-ish 4.5).
        thickness_mm
            Copper thickness (default 35 µm = 1 oz).
        risetime_ns
            10–90% rise time of the aggressor edge; drives Lsat and
            FEXT.  Derived from ``freq_hz`` when None.
        aggressor_v
            Aggressor step amplitude Va (V).

        Returns
        -------
        CrosstalkResult
            ``next_db``/``fext_db`` are dB referred to Va; amplitudes
            ``next_v``/``fext_v`` are volts at ``aggressor_v``.
        """
        if width_mm <= 0 or height_mm <= 0 or spacing_mm <= 0:
            raise ValueError('width, spacing and height must be positive')
        if length_mm < 0:
            raise ValueError('length must be non-negative')

        u = width_mm / height_mm
        g = spacing_mm / width_mm
        t_h = thickness_mm / height_mm
        u_t = u + self._delta_u_thickness(u, t_h)

        z0_single, er_eff_single = self._single_line(u_t, er)
        z0e, z0o, er_eff_e, er_eff_o = self._coupled_modes(
            u_t, g, er, z0_single, er_eff_single)
        ke, km, _ = self._coupling_coefficients(z0e, z0o, er_eff_e, er_eff_o)
        neg_coupling = ke < 0.0 or km < 0.0
        strong_coupling = max(ke, km) > 0.25
        ke = max(ke, 0.0)
        km = max(km, 0.0)
        kb = 0.25 * (ke + km)

        # Rise time: explicit, or derived from the frequency.
        tr_ns = risetime_ns if risetime_ns is not None else RISE_TIME_COEFF * 1e9 / freq_hz
        # Saturation length (Simonovich eq. 4) and one-way delay.
        lsat_mm = tr_ns * C_MM_PER_NS / (2.0 * math.sqrt(er_eff_single))
        td_ns = length_mm * math.sqrt(er_eff_single) / C_MM_PER_NS

        # NEXT: Kb·Va·min(1, L/Lsat);  FEXT: (Va/2)(Ke−Km)·TD/TR.
        va = aggressor_v
        next_v = kb * va * min(1.0, length_mm / lsat_mm) if lsat_mm > 0 else 0.0
        fext_v = 0.5 * va * (ke - km) * (td_ns / tr_ns)

        # Validity bounds from [2]/[3]/[4].
        notes = []
        if neg_coupling:
            notes.append('negative mode-decomposition coupling — '
                         'geometry outside H-J validity')
        if strong_coupling:
            notes.append(f'strong coupling (Ke={ke:.2f}, Km={km:.2f}) — '
                         'weak-coupling Kb/Kf framework strained, '
                         'FEXT sign/magnitude unreliable')
        if not (0.1 <= u <= 10.0):
            notes.append(f'u={u:.3f} outside H-J range 0.1..10')
        if g <= 0.01:
            notes.append(f'g={g:.4f} below H-J range (>0.01)')
        if not (0.01 <= u <= 100.0):
            notes.append(f'u={u:.3f} outside single-line range 0.01..100')

        result = CrosstalkResult(
            next_db=max(20.0 * math.log10(max(next_v / va, 1e-12)), -120.0),
            fext_db=max(20.0 * math.log10(max(abs(fext_v) / va, 1e-12)), -120.0),
            z0_single_ohms=z0_single,
            z0_diff_ohms=2.0 * z0o,
            method='hammerstad-jensen',
            z0_even_ohms=z0e,
            z0_odd_ohms=z0o,
            ke=ke, km=km, kb=kb,
            next_v=next_v, fext_v=fext_v,
            lsat_mm=lsat_mm, td_ns=td_ns, er_eff=er_eff_single,
            validity='; '.join(notes),
        )
        self._results.append(result)
        return result

    def estimate_from_s_params(self, next_db: float, fext_db: float) -> CrosstalkResult:
        """Build a result directly from measured/simulated S-parameters."""
        result = CrosstalkResult(
            next_db=next_db,
            fext_db=fext_db,
            z0_single_ohms=0.0,
            z0_diff_ohms=0.0,
            method='s-parameter',
        )
        self._results.append(result)
        return result
