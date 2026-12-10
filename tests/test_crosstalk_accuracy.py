"""Accuracy battery for the Hammerstad-Jensen / Simonovich crosstalk model.

Every assertion here is tied to a published benchmark or a structural
property derived in simsuite/si/crosstalk.py:

- Single-line H-J benchmarks reproduce the worked example in LibreTexts
  "Microwave and RF Design II — Transmission Lines" §5.6 (u = 1,
  εr = 10 → Z0·√εeff = 126.4, εeff = 6.71).
- Coupled-mode ratios reproduce the read-off values of that book's
  fig. 5.6.2 (u = 1, g = 0.5, εr = 10 → Z0e/Z0 ≈ 1.21, Z0o/Z0 ≈ 0.76;
  graph read-off, ±4% tolerance).
- NEXT saturation length and linearity follow Simonovich eqs. 4/6
  (Lsat = TR·c/(2√Dkeff), Vb = Kb·Va·min(1, L/Lsat)).
- Kb magnitudes agree with Simonovich's field-solver examples
  (0.055 microstrip / 0.065 stripline for close pairs) and with the
  whitepaper eq. 8 (Young) mode-impedance form (audit §22).
- FEXT scope/normalisation regressions (audit §22): Km > Ke scoped to
  the weak-to-moderate coupling grid, strong-coupling validity flag,
  Ke-vs-Ke' sign robustness.
- Audit regressions (docs/accuracy-audit.md §5): Z0 must NOT depend on
  neighbour spacing and must stay positive at large spacing.
"""

from __future__ import annotations

import math
import unittest

from simsuite.si.crosstalk import C_MM_PER_NS, CrosstalkAnalyzer


class TestSingleLineBenchmarks(unittest.TestCase):
    def setUp(self):
        self.an = CrosstalkAnalyzer()

    def test_libretexts_worked_example(self):
        """§5.6 example: u=1, εr=10 → Z0√εeff=126.4, εeff=6.71."""
        z0, eeff = self.an._single_line(1.0, 10.0)
        self.assertAlmostEqual(z0 * math.sqrt(eeff), 126.4, delta=0.5)
        self.assertAlmostEqual(eeff, 6.71, delta=0.02)

    def test_thickness_correction_is_positive_and_small(self):
        """35 µm copper on 200 µm dielectric shifts u by a few percent."""
        du = self.an._delta_u_thickness(0.375, 0.035 / 0.2)
        self.assertGreater(du, 0.0)
        self.assertLess(du, 0.5)  # << u: perturbative, not dominant

    def test_zero_thickness_gives_no_correction(self):
        self.assertEqual(self.an._delta_u_thickness(0.375, 0.0), 0.0)


class TestCoupledModeBenchmarks(unittest.TestCase):
    def setUp(self):
        self.an = CrosstalkAnalyzer()

    def test_libretexts_fig_5_6_2(self):
        """u=1, g=0.5, εr=10: Z0e/Z0≈1.21, Z0o/Z0≈0.76 (graph ±4%)."""
        z0, eeff = self.an._single_line(1.0, 10.0)
        z0e, z0o, _, _ = self.an._coupled_modes(1.0, 0.5, 10.0, z0, eeff)
        self.assertAlmostEqual(z0e / z0, 1.21, delta=0.05)
        self.assertAlmostEqual(z0o / z0, 0.76, delta=0.05)

    def test_mode_ordering_and_diff_impedance(self):
        r = self.an.analyze_coupled_microstrip(0.3, 0.3, 0.8, 100.0)
        self.assertGreater(r.z0_even_ohms, r.z0_single_ohms)
        self.assertGreater(r.z0_single_ohms, r.z0_odd_ohms)
        self.assertGreater(r.z0_odd_ohms, 0.0)
        # Simonovich eq. 1: Zdiff = 2·Z0_odd.
        self.assertAlmostEqual(r.z0_diff_ohms, 2.0 * r.z0_odd_ohms, places=9)

    def test_decoupling_limit(self):
        """g → ∞: modes converge to the single line, coupling → 0."""
        far = self.an.analyze_coupled_microstrip(0.3, 500.0, 0.8, 100.0)
        near = self.an.analyze_coupled_microstrip(0.3, 0.3, 0.8, 100.0)
        self.assertAlmostEqual(far.z0_even_ohms, far.z0_single_ohms, delta=0.5)
        self.assertAlmostEqual(far.z0_odd_ohms, far.z0_single_ohms, delta=0.5)
        self.assertLess(far.kb, 1e-6)
        self.assertGreater(near.kb, far.kb)


class TestAuditRegressions(unittest.TestCase):
    """Regressions for the defects documented in accuracy-audit.md §5."""

    def setUp(self):
        self.an = CrosstalkAnalyzer()

    def test_z0_independent_of_spacing(self):
        """Old model: Z0_single varied with neighbour spacing and went
        negative at large S.  H-J single line must be spacing-invariant."""
        z0s = [self.an.analyze_coupled_microstrip(0.3, s, 0.8, 100.0
                                                 ).z0_single_ohms
               for s in (0.15, 0.3, 0.5, 1.0, 2.0, 5.0, 50.0)]
        self.assertLess(max(z0s) - min(z0s), 1e-9)
        for z in z0s:
            self.assertGreater(z, 50.0)  # positive, physical

    def test_z0_matches_ipc2141_within_few_percent(self):
        """Independent published formula cross-check (IPC-2141A
        microstrip, corrected denominator): demo geometry W=0.25,
        H=0.8, t=35 µm, εr=4.3."""
        w, h, t, er = 0.25, 0.8, 0.035, 4.3
        ipc = 87.0 / math.sqrt(er + 1.41) * math.log(5.98 * h / (0.8 * w + t))
        hj = self.an.analyze_coupled_microstrip(w, 0.35, h, 25.0, er=er
                                                ).z0_single_ohms
        self.assertLess(abs(hj - ipc) / ipc, 0.06)

    def test_next_not_length_independent(self):
        """Old model: NEXT flat vs length.  New: linear below Lsat,
        saturating above (Simonovich eq. 6)."""
        short = self.an.analyze_coupled_microstrip(0.3, 0.3, 0.8, 5.0,
                                                   risetime_ns=0.35)
        long_ = self.an.analyze_coupled_microstrip(0.3, 0.3, 0.8, 200.0,
                                                   risetime_ns=0.35)
        self.assertGreater(long_.next_db, short.next_db + 6.0)
        # Saturation: 10× and 100× Lsat give identical Vb.
        sat10 = self.an.analyze_coupled_microstrip(0.3, 0.3, 0.8,
                                                   10.0 * short.lsat_mm,
                                                   risetime_ns=0.35)
        sat100 = self.an.analyze_coupled_microstrip(0.3, 0.3, 0.8,
                                                    100.0 * short.lsat_mm,
                                                    risetime_ns=0.35)
        self.assertAlmostEqual(sat10.next_v, sat100.next_v, places=9)


class TestNextFextPhysics(unittest.TestCase):
    def setUp(self):
        self.an = CrosstalkAnalyzer()

    def test_next_linear_below_lsat(self):
        r5 = self.an.analyze_coupled_microstrip(0.3, 0.3, 0.8, 5.0,
                                                risetime_ns=0.35)
        r10 = self.an.analyze_coupled_microstrip(0.3, 0.3, 0.8, 10.0,
                                                 risetime_ns=0.35)
        self.assertLess(10.0, r5.lsat_mm)  # both inside the linear region
        self.assertAlmostEqual(r10.next_v / r5.next_v, 2.0, places=9)

    def test_lsat_scales_with_risetime_and_dkeff(self):
        r = self.an.analyze_coupled_microstrip(0.3, 0.3, 0.8, 100.0,
                                               risetime_ns=0.35)
        r2 = self.an.analyze_coupled_microstrip(0.3, 0.3, 0.8, 100.0,
                                                risetime_ns=0.70)
        self.assertAlmostEqual(r2.lsat_mm / r.lsat_mm, 2.0, places=9)
        # Lsat = TR·c/(2√Dkeff) — Simonovich eq. 4.
        expect = 0.35 * C_MM_PER_NS / (2.0 * math.sqrt(r.er_eff))
        self.assertAlmostEqual(r.lsat_mm, expect, places=6)

    def test_fext_negative_for_microstrip(self):
        """Km > Ke on inhomogeneous microstrip → negative-going FEXT
        pulse for a rising aggressor edge (Simonovich fig. 5)."""
        r = self.an.analyze_coupled_microstrip(0.3, 0.3, 0.8, 100.0,
                                               risetime_ns=0.35)
        self.assertGreater(r.km, r.ke)
        self.assertLess(r.fext_v, 0.0)

    def test_km_gt_ke_scoped_grid(self):
        """Km > Ke (negative FEXT) holds across er for g >= 1 — the
        weak-to-moderate coupling regime where the Kb/Kf framework is
        valid (audit §22: 540-point grid, violations only at g <= 0.5
        with u <= 2)."""
        for er in (2.2, 4.5, 10.5):
            for u in (0.2, 1.0, 4.0):
                for g in (1.0, 2.0, 4.0):
                    w = 0.2
                    h = w / u
                    r = self.an.analyze_coupled_microstrip(
                        w, g * w, h, 50.0, er=er, thickness_mm=0.05 * h,
                        risetime_ns=0.35)
                    self.assertGreater(r.km, r.ke,
                                       f'er={er} u={u} g={g}')
                    self.assertLess(r.fext_v, 0.0)

    def test_fext_sign_robust_to_normalisation(self):
        """(Ke-Km) and (Ke'-Km), Ke' = Ke/(1+Ke) = Cc/(Cg+Cc), share
        the sign across the grid — the polarity claim does not depend
        on the second-order normalisation choice; the Ke-vs-Ke'
        residual is positive and small (audit §22)."""
        for (w, s, h, er) in ((0.25, 0.35, 0.8, 4.3), (0.3, 0.3, 0.8, 4.5),
                              (0.2, 0.2, 0.2, 4.3), (0.15, 0.45, 0.2, 4.3)):
            r = self.an.analyze_coupled_microstrip(w, s, h, 100.0, er=er,
                                                   thickness_mm=0.035,
                                                   risetime_ns=0.35)
            kp = r.ke / (1.0 + r.ke)
            self.assertLess(r.ke - r.km, 0.0)       # negative FEXT
            self.assertLess(kp - r.km, 0.0)         # same sign, Ke' form
            self.assertGreater(r.ke - kp, 0.0)      # residual > 0
            self.assertLess(r.ke - kp, 0.02)        # ... and second order

    def test_fext_proportional_to_risetime_inverse_and_length(self):
        a = self.an.analyze_coupled_microstrip(0.3, 0.3, 0.8, 100.0,
                                               risetime_ns=0.1)
        b = self.an.analyze_coupled_microstrip(0.3, 0.3, 0.8, 100.0,
                                               risetime_ns=1.0)
        self.assertAlmostEqual(a.fext_v / b.fext_v, 10.0, places=6)
        c = self.an.analyze_coupled_microstrip(0.3, 0.3, 0.8, 50.0,
                                               risetime_ns=0.35)
        d = self.an.analyze_coupled_microstrip(0.3, 0.3, 0.8, 100.0,
                                               risetime_ns=0.35)
        self.assertAlmostEqual(d.fext_v / c.fext_v, 2.0, places=6)

    def test_coupling_monotonic_in_spacing(self):
        prev = -200.0
        for s in (2.0, 1.0, 0.5, 0.3, 0.15):
            r = self.an.analyze_coupled_microstrip(0.3, s, 0.8, 100.0,
                                                   risetime_ns=0.35)
            self.assertGreater(r.next_db, prev)
            prev = r.next_db

    def test_kb_magnitude_matches_published_examples(self):
        """Simonovich field-solver Kb: 0.055 (microstrip) / 0.065
        (stripline) for close pairs — same order for our model."""
        tight = self.an.analyze_coupled_microstrip(0.2, 0.2, 0.2, 50.0,
                                                   er=4.3, risetime_ns=0.1)
        self.assertGreater(tight.kb, 0.03)
        self.assertLess(tight.kb, 0.12)


class TestValidityAndDegenerate(unittest.TestCase):
    def setUp(self):
        self.an = CrosstalkAnalyzer()

    def test_zero_length_clamps(self):
        r = self.an.analyze_coupled_microstrip(0.3, 0.3, 0.8, 0.0)
        self.assertEqual(r.next_db, -120.0)
        self.assertEqual(r.fext_db, -120.0)

    def test_out_of_range_u_flagged(self):
        r = self.an.analyze_coupled_microstrip(0.005, 0.3, 0.8, 10.0)
        self.assertIn('outside', r.validity)

    def test_strong_coupling_flagged(self):
        """Low-er tight pair: the Ke = Cc/Cg normalisation flips
        Ke-Km positive while the two-mode delay picture stays negative
        (audit §22) — outside the weak-coupling framework, so the code
        must flag instead of reporting an unqualified sign."""
        r = self.an.analyze_coupled_microstrip(0.2, 0.05, 1.0, 50.0,
                                               er=2.2, risetime_ns=0.35)
        self.assertIn('strong coupling', r.validity)

    def test_invalid_dimensions_rejected(self):
        with self.assertRaises(ValueError):
            self.an.analyze_coupled_microstrip(-1.0, 0.3, 0.8, 10.0)
        with self.assertRaises(ValueError):
            self.an.analyze_coupled_microstrip(0.3, 0.3, 0.8, -10.0)

    def test_risetime_default_from_frequency(self):
        """TR ≈ 0.35/f when risetime_ns is not given."""
        r1 = self.an.analyze_coupled_microstrip(0.3, 0.3, 0.8, 100.0,
                                                freq_hz=1e9)
        r2 = self.an.analyze_coupled_microstrip(0.3, 0.3, 0.8, 100.0,
                                                risetime_ns=0.35)
        self.assertAlmostEqual(r1.lsat_mm, r2.lsat_mm, places=6)


if __name__ == '__main__':
    unittest.main()
