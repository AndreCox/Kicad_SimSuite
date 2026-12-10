"""Accuracy battery for the Hall-plate output estimate (audit §7, fix §14).

References:
  * V_H = I_bias·B/(n·e·t) — the standard thin-plate Hall relation
    (Hall, *Semiconductors*; Baltes & Kraus, *Hall Devices*).  The
    sensitivity 1/(n·e·t) is a PLATE property; the measured (primary)
    current never multiplies it — it only sets B via the field calc.
  * e = 1.602176634e-19 C — SI 2019 exact.
  * Plate parameters shared with scripts/render_em_sensor_figures.py:
    I_bias = 5 mA, n = 1e21 m^-3 (Si-ish), t = 50 µm.
  * Orientation honoured: B is projected onto the plate normal
    (SensorRegion.axis) — a straight trace directly below a z-normal
    plate produces an in-plane field and reads ~0 (audit §7).
  * Validity DC/low frequency: no skin/proximity correction in the
    source conductor; plate offset/spin voltage not modelled.
"""
import math

import numpy as np
import pytest

from simsuite.app.field_calculator import (
    ELECTRON_CHARGE_C,
    SensorRegion,
    compute_b_field_from_current,
    hall_output_v,
)

MU0 = 4 * math.pi * 1e-7
_DUMMY = np.zeros(1)  # mesh arrays unused by the analytical path


class TestFormula:
    def test_known_value(self):
        # V = 5e-3 A · 0.1 T / (1e21 · 1.602176634e-19 · 50e-6) = 62.415 mV
        assert hall_output_v((0.0, 0.0, 0.1)) == pytest.approx(
            0.06241509, rel=1e-6)

    def test_sensitivity_is_plate_property(self):
        # dV/dB = I_bias/(n·e·t) ≈ 0.6241509 V/T at the default parameters.
        v1 = hall_output_v((0, 0, 0.01))
        v2 = hall_output_v((0, 0, 0.02))
        assert (v2 - v1) / 0.01 == pytest.approx(0.6241509, rel=1e-5)

    def test_linearity_in_bias(self):
        v = hall_output_v((0, 0, 0.1), bias_a=10e-3)
        assert v == pytest.approx(2 * hall_output_v((0, 0, 0.1)), rel=1e-12)

    def test_charge_constant_si2019_exact(self):
        assert ELECTRON_CHARGE_C == 1.602176634e-19


class TestOrientation:
    def test_axis_projection(self):
        b = (0.0, 0.1, 0.0)  # pure in-plane By
        assert hall_output_v(b, 'z') == 0.0
        assert hall_output_v(b, 'x') == 0.0
        assert hall_output_v(b, 'y') == pytest.approx(0.06241509, rel=1e-6)

    def test_axis_case_insensitive(self):
        assert hall_output_v((0, 0, 0.1), 'Z') == \
            hall_output_v((0, 0, 0.1), 'z')

    def test_invalid_axis_raises(self):
        with pytest.raises(KeyError):
            hall_output_v((0, 0, 0.1), 'q')


class TestFieldGeometry:
    """End-to-end: calculator B-vector → hall_output_v, checked against
    closed-form finite-wire fields (the §6 Biot-Savart fix)."""

    def test_sensor_above_trace_reads_zero_on_z_plate(self):
        # Trace along x at y=0, z=0; sensor centre 5 mm above the
        # centreline — the field there is purely in-plane (By).
        sr = SensorRegion(name='s', x_min=-2, x_max=2, y_min=-2, y_max=2,
                          z_min=4.5, z_max=5.5, axis='z')
        res = compute_b_field_from_current(_DUMMY, _DUMMY, _DUMMY, 5.0,
                                           [(-15.0, 0.0), (15.0, 0.0)],
                                           0.0, 0.3, sr)
        bx, by, bz = res.b_center_vector
        assert abs(bx) < 1e-15 and abs(bz) < 1e-15
        # Finite-wire analytic: By = -mu0 I/(2 pi d) · (L/2)/sqrt((L/2)²+d²)
        d, half_l = 5e-3, 15e-3
        by_exact = -MU0 * 5.0 / (2 * math.pi * d) \
            * half_l / math.hypot(half_l, d)
        assert by == pytest.approx(by_exact, rel=1e-9)
        # z-normal plate reads ~0 (honest orientation result); a y-normal
        # plate would read the full signal.
        assert hall_output_v(res.b_center_vector, 'z') == \
            pytest.approx(0.0, abs=1e-12)
        assert abs(hall_output_v(res.b_center_vector, 'y')) > 1e-4

    def test_in_plane_lateral_sensor_sees_full_bz(self):
        # Trace along x at y=5; sensor in-plane (z=0) with 1 mm lateral
        # offset — the field there is purely out-of-plane (Bz), so the
        # fig6 sweep geometry sees |B| == Bz on a z-normal plate.
        sr = SensorRegion(name='s2', x_min=14.5, x_max=15.5, y_min=5.5,
                          y_max=6.5, z_min=-0.5, z_max=0.5, axis='z')
        res = compute_b_field_from_current(_DUMMY, _DUMMY, _DUMMY, 5.0,
                                           [(0.0, 5.0), (30.0, 5.0)],
                                           0.0, 0.0, sr)
        bx, by, bz = res.b_center_vector
        assert abs(bx) < 1e-15 and abs(by) < 1e-15
        # Finite wire: Bz = mu0 I/(2 pi d) · (L/2)/sqrt((L/2)²+d²), d = 1 mm
        d = 1e-3
        bz_exact = MU0 * 5.0 / (2 * math.pi * d) \
            * 15e-3 / math.hypot(15e-3, d)
        assert bz == pytest.approx(bz_exact, rel=1e-9)
        # The shared function and the magnitude agree in this geometry.
        assert hall_output_v(res.b_center_vector, 'z') == \
            pytest.approx(hall_output_v((0, 0, res.b_center_mt * 1e-3), 'z'),
                          rel=1e-12)
