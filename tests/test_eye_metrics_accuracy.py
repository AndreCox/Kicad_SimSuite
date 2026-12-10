"""Accuracy battery for the eye-diagram metrics (audit §3, fix §13).

Reference conventions:
  * MathWorks ``comm.EyeDiagram`` — overlay-distribution eye metrics;
    Gaussian-tail (3σ-style) height reference.
  * Keysight/Sequel BER-referenced eye: height@BER = A − Q·(σ_hi+σ_lo)
    with Q = √2·erfcinv(2·BER); standard BER↔Q table: Q(1e-9) ≈ 6.00,
    Q(1e-12) ≈ 7.03.
  * The P5–P95 opening, the 50 % envelope width and the crossing RMS
    jitter are DISPLAY metrics — these tests pin their definitions so
    they can never again be mistaken for BER-referenced quantities.

Channel choice: a single-pole 1 GHz channel at 1 Gbps leaves a
moderately open eye with real per-level spread (no clamping), so the
four heights are strictly ordered:
    P5–P95  >  3σ  >  H@1e-9  >  H@1e-12  >  0
effective Gaussian k per side: 1.645, 3, 5.998, 7.034.
"""
import math

import numpy as np
import pytest

from simsuite.si.s_param import SParamAnalyzer, _erfcinv, _prbs_eye

# Wideband sweep: 20 MHz … 20 GHz uniform (as in test_eye_numpy.py).
F_WIDE = np.arange(1, 1001) * 20e6


def _lossy_s21(f3db: float = 1.0e9) -> np.ndarray:
    return 1.0 / (1.0 + 1j * F_WIDE / f3db)


class TestErfcinvAndQ:
    def test_matches_scipy(self):
        sp = pytest.importorskip('scipy.special',
                                  reason='scipy not installed')
        for y in (2e-9, 2e-12, 0.5, 1e-30, 1.0):
            assert _erfcinv(y) == pytest.approx(float(sp.erfcinv(y)),
                                                abs=1e-10)

    def test_domain_rejected(self):
        for bad in (0.0, -0.1, 1.5):
            with pytest.raises(ValueError):
                _erfcinv(bad)

    def test_q_factors_standard_tables(self):
        def q(ber: float) -> float:
            return math.sqrt(2.0) * _erfcinv(2.0 * ber)
        # Standard BER↔Q table anchors.
        assert q(1e-9) == pytest.approx(5.998, abs=0.01)
        assert q(1e-12) == pytest.approx(7.034, abs=0.01)
        # Round trip: BER = 0.5·erfc(Q/√2) reproduces the input.
        for ber in (1e-6, 1e-9, 1e-12):
            assert 0.5 * math.erfc(q(ber) / math.sqrt(2.0)) == \
                pytest.approx(ber, rel=1e-6)


class TestHeightDefinitions:
    def test_ordering_on_lossy_channel(self):
        _t, _v, m12 = _prbs_eye(F_WIDE, _lossy_s21(), bitrate_gbps=1.0,
                                seed=42)
        _t9, _v9, m9 = _prbs_eye(F_WIDE, _lossy_s21(), bitrate_gbps=1.0,
                                 seed=42, ber=1e-9)
        h5, h3 = m12['eye_height_v'], m12['eye_height_3sigma_v']
        h9, h12 = m9['eye_height_ber_v'], m12['eye_height_ber_v']
        assert h5 > h3 > h9 > h12 > 0.0
        # Bounded by the NRZ amplitude 2·A = 2 V.
        assert h5 <= 2.05

    def test_ideal_channel_heights_tight(self):
        # Near-zero spread: every height collapses onto 2·A.
        _t, _v, m = _prbs_eye(F_WIDE, np.ones_like(F_WIDE, dtype=complex),
                              bitrate_gbps=1.0, seed=42)
        assert m['eye_height_3sigma_v'] > 1.9
        assert m['eye_height_ber_v'] > 1.9
        assert m['eye_height_ber_v'] <= m['eye_height_v'] + 1e-9

    def test_zero_channel_all_heights_zero(self):
        _t, _v, m = _prbs_eye(F_WIDE, np.zeros_like(F_WIDE, dtype=complex),
                              seed=3)
        assert m['eye_height_3sigma_v'] == 0.0
        assert m['eye_height_ber_v'] == 0.0

    def test_metrics_dict_keys(self):
        _t, _v, m = _prbs_eye(F_WIDE, _lossy_s21(), bitrate_gbps=1.0,
                              seed=1)
        assert set(m) == {'eye_height_v', 'eye_width_ns', 'jitter_rms_ps',
                          'eye_height_3sigma_v', 'eye_height_ber_v', 'ber'}
        assert m['ber'] == 1e-12  # default

    def test_ber_validation(self):
        for bad in (0.0, 0.5, -1e-9):
            with pytest.raises(ValueError):
                _prbs_eye(F_WIDE, _lossy_s21(), ber=bad)


class TestComputeEyePassthrough:
    def _make_analyzer(self) -> SParamAnalyzer:
        rf = pytest.importorskip('skrf', reason='scikit-rf not installed')
        an = SParamAnalyzer()
        s = np.zeros((len(F_WIDE), 2, 2), dtype=complex)
        s[:, 0, 1] = s[:, 1, 0] = _lossy_s21()
        an._network = rf.Network(frequency=F_WIDE, s=s)
        return an

    def test_fields_and_ber_flow(self):
        an = self._make_analyzer()
        eye = an.compute_eye(bitrate_gbps=1.0, n_bits=100, seed=42,
                             ber=1e-6)
        assert eye is not None
        assert eye.ber == 1e-6
        _t, _v, m = _prbs_eye(F_WIDE, _lossy_s21(), bitrate_gbps=1.0,
                              n_bits=100, seed=42, ber=1e-6)
        assert eye.eye_height_3sigma_v == pytest.approx(
            m['eye_height_3sigma_v'])
        assert eye.eye_height_ber_v == pytest.approx(m['eye_height_ber_v'])
        # 1e-6 opens wider than the 1e-12 default on the same channel.
        eye12 = an.compute_eye(bitrate_gbps=1.0, n_bits=100, seed=42)
        assert eye.eye_height_ber_v > eye12.eye_height_ber_v

    def test_defaults_unchanged(self):
        an = self._make_analyzer()
        eye = an.compute_eye(bitrate_gbps=1.0, n_bits=100, seed=42)
        assert eye.ber == 1e-12
        assert eye.eye_height_v > 0.0
