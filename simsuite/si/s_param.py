from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)

try:
    import skrf as rf
except ImportError:
    rf = None


@dataclass
class SParamBand:
    freqs_hz: np.ndarray
    s_db: np.ndarray
    s_phase_deg: np.ndarray
    label: str = ''


@dataclass
class TDRResult:
    time_ns: np.ndarray
    impedance_ohms: np.ndarray


@dataclass
class EyeResult:
    time_ns: np.ndarray
    voltage: np.ndarray
    eye_height_v: float = 0.0
    eye_width_ns: float = 0.0
    jitter_rms_ps: float = 0.0


def _s11_to_tdr(
    f_hz: np.ndarray,
    s11: np.ndarray,
    t_rise_ns: float = 0.05,
    z_ref: float = 50.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Band-limited TDR: convert S11(f) to ``(time_ns, impedance_ohms)``.

    Extrapolates to DC (zero-order hold), applies a Gaussian low-pass
    window scaled from the rise time (``f_c ≈ 0.35 / t_rise``), takes the
    IFFT to get the impulse response, integrates to a step response and
    converts via ``Z = Z0 (1 + Γ) / (1 − Γ)``.  Pure numpy — scikit-rf
    removed its TDR measurement helpers in the 1.x series.
    """
    f = np.asarray(f_hz, dtype=float)
    s = np.asarray(s11, dtype=complex)
    if f.size < 8:
        raise ValueError("need at least 8 frequency points for TDR")
    df = float(np.median(np.diff(f)))
    if df <= 0:
        raise ValueError("frequency vector must be increasing")
    # Uniform grid including DC.
    n = round(float(f[-1] / df)) + 1
    f_full = np.arange(n) * df
    idx = np.clip(np.round(f / df).astype(int), 0, n - 1)
    s_full = np.empty(n, dtype=complex)
    s_full[:] = s[0]  # DC extrapolation
    s_full[idx] = s
    f_c = 0.35 / max(t_rise_ns * 1e-9, 1e-12)
    window = np.exp(-0.5 * (f_full / f_c) ** 2)
    impulse = np.fft.ifft(s_full * window).real
    step = np.cumsum(impulse)
    gamma = np.clip(step, -0.99, 0.99)
    z = z_ref * (1.0 + gamma) / (1.0 - gamma)
    dt_ns = 1e9 / (n * df)
    time_ns = np.arange(n) * dt_ns
    return time_ns, z


class SParamAnalyzer:
    def __init__(self, touchstone_path: str | None = None):
        self._network: rf.Network | None = None
        if touchstone_path and rf:
            try:
                self._network = rf.Network(touchstone_path)
            except Exception:
                self._network = None

    def load_touchstone(self, path: str):
        if rf:
            try:
                self._network = rf.Network(path)
            except Exception as e:
                raise RuntimeError(f'Failed to load Touchstone: {e}') from e
        else:
            raise RuntimeError('scikit-rf not installed')

    @property
    def is_loaded(self) -> bool:
        return self._network is not None

    @property
    def n_ports(self) -> int:
        if self._network is None:
            return 0
        return self._network.nports

    @property
    def freqs_hz(self) -> np.ndarray:
        if self._network is None:
            return np.array([])
        return self._network.frequency.f  # Hz

    @property
    def freqs_ghz(self) -> np.ndarray:
        return self.freqs_hz * 1e-9

    def s_db(self, i: int = 0, j: int = 1) -> np.ndarray:
        if self._network is None:
            return np.array([])
        s = self._network.s[:, i, j]
        return 20 * np.log10(np.abs(s) + 1e-30)

    def s_mag(self, i: int = 0, j: int = 1) -> np.ndarray:
        if self._network is None:
            return np.array([])
        return np.abs(self._network.s[:, i, j])

    def s_phase(self, i: int = 0, j: int = 1) -> np.ndarray:
        if self._network is None:
            return np.array([])
        return np.angle(self._network.s[:, i, j], deg=True)

    def insertion_loss(self) -> SParamBand | None:
        if self._network is None or self._network.nports < 2:
            return None
        freq = self.freqs_hz
        return SParamBand(
            freqs_hz=freq,
            s_db=self.s_db(0, 1),
            s_phase_deg=self.s_phase(0, 1),
            label='S21 - Insertion Loss',
        )

    def return_loss(self) -> SParamBand | None:
        if self._network is None:
            return None
        return SParamBand(
            freqs_hz=self.freqs_hz,
            s_db=self.s_db(0, 0),
            s_phase_deg=self.s_phase(0, 0),
            label='S11 - Return Loss',
        )

    def crosstalk_next(self) -> SParamBand | None:
        if self._network is None or self._network.nports < 4:
            return None
        return SParamBand(
            freqs_hz=self.freqs_hz,
            s_db=self.s_db(1, 0),
            s_phase_deg=self.s_phase(1, 0),
            label='S21 - NEXT (port1→port2)',
        )

    def crosstalk_fext(self) -> SParamBand | None:
        if self._network is None or self._network.nports < 4:
            return None
        return SParamBand(
            freqs_hz=self.freqs_hz,
            s_db=self.s_db(3, 0),
            s_phase_deg=self.s_phase(3, 0),
            label='S41 - FEXT (port1→port4)',
        )

    @property
    def insertion_loss_max_db(self) -> float | None:
        band = self.insertion_loss()
        if band is None or len(band.s_db) == 0:
            return None
        return float(np.max(band.s_db))

    @property
    def return_loss_max_db(self) -> float | None:
        band = self.return_loss()
        if band is None or len(band.s_db) == 0:
            return None
        return float(np.max(band.s_db))

    @property
    def max_xtalk_db(self) -> float | None:
        next_b = self.crosstalk_next()
        fext_b = self.crosstalk_fext()
        vals = []
        if next_b is not None and len(next_b.s_db) > 0:
            vals.append(np.max(next_b.s_db))
        if fext_b is not None and len(fext_b.s_db) > 0:
            vals.append(np.max(fext_b.s_db))
        return float(max(vals)) if vals else None

    def compute_tdr(self, t_rise_ns: float = 0.05, z_ref: float = 50.0) -> TDRResult | None:
        if self._network is None:
            return None
        try:
            s11 = self._network.s[:, 0, 0]
            f = np.asarray(self._network.frequency.f, dtype=float)
            time_ns, imp = _s11_to_tdr(
                f, s11, t_rise_ns=t_rise_ns, z_ref=z_ref)
            return TDRResult(time_ns=time_ns, impedance_ohms=imp)
        except Exception as e:
            logger.debug("TDR computation failed: %r", e)
            return None

    def compute_eye(self, bitrate_gbps: float = 10.0, n_bits: int = 1000,
                    amplitude_v: float = 1.0) -> EyeResult | None:
        if self._network is None:
            return None
        try:
            data = np.random.randint(0, 2, n_bits) * 2 - 1
            ui_ns = 1.0 / bitrate_gbps
            t_ns = np.linspace(0, n_bits * ui_ns, n_bits * 100)
            pulse = np.zeros_like(t_ns)
            for i, bit in enumerate(data):
                idx_start = i * 100
                idx_end = (i + 1) * 100
                pulse[idx_start:idx_end] = bit * amplitude_v
            dt_ns = t_ns[1] - t_ns[0]
            pb = np.zeros(len(t_ns))
            for i in range(1, len(t_ns)):
                pb[i] = pb[i - 1] + (pulse[i - 1] + pulse[i]) / 2 * dt_ns
            eye_t = np.tile(np.linspace(0, ui_ns, 200), n_bits - 1)
            eye_v = np.tile(pb[:200], n_bits - 1)
            thresh = np.percentile(eye_v, [5, 95])
            eye_h = thresh[1] - thresh[0]
            return EyeResult(
                time_ns=eye_t[:5000],
                voltage=eye_v[:5000],
                eye_height_v=float(eye_h),
                # NOTE: eye_width and jitter are rough estimates based on
                # PRBS overlay without S-parameter convolution. For accurate
                # results, convolve the PRBS with the S-parameter step response.
                eye_width_ns=ui_ns * 0.8,
                jitter_rms_ps=2.0,
            )
        except Exception:
            return None
