"""Tests for the numpy band-limited TDR transform (_s11_to_tdr)."""
import numpy as np
import pytest

from simsuite.si.s_param import _s11_to_tdr

F1GHZ = np.arange(1, 1001) * 1e6  # 1 MHz … 1 GHz, uniform


def test_matched_load_is_flat_z0():
    s = np.zeros_like(F1GHZ, dtype=complex)
    _, z = _s11_to_tdr(F1GHZ, s)
    assert np.allclose(z, 50.0, atol=1.0)


def test_open_reflects_high():
    s = np.ones_like(F1GHZ, dtype=complex)
    _, z = _s11_to_tdr(F1GHZ, s)
    assert z[-1] > 5000.0


def test_short_reflects_low():
    s = -np.ones_like(F1GHZ, dtype=complex)
    _, z = _s11_to_tdr(F1GHZ, s)
    assert z[-1] < 5.0


def test_delayed_step_at_round_trip_delay():
    # Reflection step with round-trip delay 2τ (τ = 5 ns → transition at 10 ns)
    f = np.arange(1, 2001) * 1e6
    tau = 5e-9
    s = 0.5 * np.exp(-2j * np.pi * f * 2 * tau)
    t, z = _s11_to_tdr(f, s, t_rise_ns=0.2)
    early = z[(t > 1) & (t < 7)]
    late = z[(t > 13) & (t < 19)]
    assert np.mean(early) < 70.0
    assert np.mean(late) > 100.0


def test_time_axis_span_and_resolution():
    t, _ = _s11_to_tdr(F1GHZ, np.zeros_like(F1GHZ, dtype=complex))
    # span = 1/df = 1000 ns; resolution = span / n ≈ 1 ns
    assert 900.0 < t[-1] < 1100.0
    assert 0.5 < (t[1] - t[0]) < 2.0


def test_too_few_points_raises():
    with pytest.raises(ValueError):
        _s11_to_tdr(np.arange(4) * 1e6, np.zeros(4, dtype=complex))


def test_non_increasing_frequency_raises():
    f = np.arange(8, 0, -1) * 1e6  # strictly decreasing
    with pytest.raises(ValueError):
        _s11_to_tdr(f, np.zeros_like(f, dtype=complex))
