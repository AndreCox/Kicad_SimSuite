"""Tests for the S21-convolved PRBS eye analysis (_prbs_eye / compute_eye).

The anchor test is the ideal channel: a flat S21 over a wide sweep must
produce a clean, wide-open eye (height ≈ 2·amplitude, width ≈ UI).  Any
implementation that integrates the signal, tiles a prefix, or ignores
the S-parameters fails this by construction.
"""
import numpy as np
import pytest

from simsuite.si.s_param import SParamAnalyzer, _prbs_eye

# Wideband sweep: 20 MHz … 20 GHz uniform.  A 20 GHz band resolves a
# 1 Gbps eye comfortably (UI = 1 ns >> 1/20 GHz impulse granularity).
F_WIDE = np.arange(1, 1001) * 20e6


def _ideal_s21(f):
    return np.ones_like(f, dtype=complex)


class TestPrbsEye:
    def test_ideal_channel_opens_eye(self):
        _t, _v, m = _prbs_eye(F_WIDE, _ideal_s21(F_WIDE), bitrate_gbps=1.0,
                              amplitude_v=1.0, seed=42)
        assert m['eye_height_v'] > 1.5          # ideal opening = 2·A
        assert m['eye_width_ns'] > 0.5          # wide horizontal opening
        assert m['jitter_rms_ps'] < 50.0        # sharp, consistent crossings

    def test_bandlimited_channel_closes_eye(self):
        f3db = 0.15e9
        s21 = 1.0 / (1.0 + 1j * F_WIDE / f3db)
        _t, _v, m = _prbs_eye(F_WIDE, s21, bitrate_gbps=1.0, seed=42)
        _t2, _v2, m_ideal = _prbs_eye(F_WIDE, _ideal_s21(F_WIDE),
                                      bitrate_gbps=1.0, seed=42)
        assert m['eye_height_v'] < 0.5 * m_ideal['eye_height_v']

    def test_delayed_channel_still_opens(self):
        # Pure 2 ns delay (linear phase) — the self-aligned polarity
        # reference must still produce an open eye.
        tau = 2e-9
        s21 = np.exp(-2j * np.pi * F_WIDE * tau)
        _t, _v, m = _prbs_eye(F_WIDE, s21, bitrate_gbps=1.0, seed=42)
        assert m['eye_height_v'] > 1.5

    def test_overlay_structure_nan_separated(self):
        n_bits, spu = 100, 32
        t, v, _m = _prbs_eye(F_WIDE, _ideal_s21(F_WIDE), bitrate_gbps=1.0,
                             n_bits=n_bits, samples_per_ui=spu, seed=1)
        n_seg = n_bits - max(2, n_bits // 10)  # transient bits skipped
        assert len(t) == n_seg * (spu + 1)
        # NaN separator at the end of every segment, data elsewhere.
        assert np.all(np.isnan(v[spu::spu + 1]))
        assert not np.any(np.isnan(v[:spu]))
        # Each segment spans exactly one UI, starting at t=0.
        ui_ns = 1.0
        seg0_t = t[:spu]
        assert seg0_t[0] == pytest.approx(0.0)
        assert seg0_t[-1] < ui_ns
        assert np.all(np.diff(seg0_t) > 0)

    def test_deterministic_with_seed(self):
        t1, v1, m1 = _prbs_eye(F_WIDE, _ideal_s21(F_WIDE), seed=7)
        t2, v2, m2 = _prbs_eye(F_WIDE, _ideal_s21(F_WIDE), seed=7)
        assert np.array_equal(t1, t2, equal_nan=True)
        assert np.array_equal(v1, v2, equal_nan=True)
        assert m1 == m2

    def test_different_seeds_differ(self):
        _t1, v1, _m1 = _prbs_eye(F_WIDE, _ideal_s21(F_WIDE), seed=1)
        _t2, v2, _m2 = _prbs_eye(F_WIDE, _ideal_s21(F_WIDE), seed=2)
        assert not np.array_equal(v1[~np.isnan(v1)], v2[~np.isnan(v2)])

    def test_zero_channel_closed_eye(self):
        _t, _v, m = _prbs_eye(F_WIDE, np.zeros_like(F_WIDE, dtype=complex),
                              seed=3)
        assert m['eye_height_v'] == 0.0
        assert m['eye_width_ns'] == 0.0
        assert m['jitter_rms_ps'] == 0.0

    def test_too_few_points_raises(self):
        with pytest.raises(ValueError):
            _prbs_eye(np.arange(4) * 1e6, np.zeros(4, dtype=complex))

    def test_non_increasing_frequency_raises(self):
        f = np.arange(8, 0, -1) * 1e6  # strictly decreasing
        with pytest.raises(ValueError):
            _prbs_eye(f, np.zeros(8, dtype=complex))

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError):
            _prbs_eye(F_WIDE[:100], np.zeros(50, dtype=complex))


class TestComputeEyeMethod:
    def _make_analyzer(self, nports: int) -> SParamAnalyzer:
        try:
            import skrf as rf
        except ImportError:
            pytest.skip('scikit-rf not installed')
        an = SParamAnalyzer()
        s = np.zeros((len(F_WIDE), nports, nports), dtype=complex)
        if nports >= 2:
            s[:, 0, 1] = 1.0
            s[:, 1, 0] = 1.0
        an._network = rf.Network(frequency=F_WIDE, s=s)
        return an

    def test_two_port_returns_eye(self):
        an = self._make_analyzer(2)
        eye = an.compute_eye(bitrate_gbps=1.0, n_bits=100, seed=5)
        assert eye is not None
        assert eye.eye_height_v > 1.0
        assert len(eye.time_ns) == len(eye.voltage)

    def test_one_port_returns_none(self):
        an = self._make_analyzer(1)
        assert an.compute_eye() is None

    def test_no_network_returns_none(self):
        assert SParamAnalyzer().compute_eye() is None
