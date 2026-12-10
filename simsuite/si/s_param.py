from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)

try:
    import skrf as rf
except ImportError:
    rf = None


def _erfcinv(y: float) -> float:
    """Inverse complementary error function via bisection on ``math.erfc``.

    Matches ``scipy.special.erfcinv`` bit-for-bit for y in (0, 1]; pure
    stdlib so this module never hard-depends on scipy.  Used for the
    Q-factor at a target BER:  Q = √2 · erfcinv(2·BER)  (Q(1e-9) ≈ 6.00,
    Q(1e-12) ≈ 7.03 — standard BER/Q tables).
    """
    if not 0.0 < y <= 1.0:
        raise ValueError(f'erfcinv domain is (0, 1], got {y}')
    lo, hi = 0.0, 10.0          # erfc(10) ≈ 2e-44 covers y down to 1e-44
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if math.erfc(mid) > y:  # erfc is strictly decreasing
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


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
    """Eye-diagram overlay plus metrics.

    Definitions (industry references):
      * ``eye_height_v`` — P5–P95 percentile opening of the decision-phase
        centre samples: a display metric, NOT BER-referenced.
      * ``eye_width_ns`` — horizontal opening at 50 % of the peak P5/P95
        envelope: a display metric.
      * ``jitter_rms_ps`` — RMS deviation of mid-level crossings from
        ideal bit boundaries (includes ISI; NOT TJ@BER).
      * ``eye_height_3sigma_v`` — (μ_hi − 3σ_hi) − (μ_lo + 3σ_lo) on the
        same centre samples: the Gaussian 3σ opening (MathWorks
        ``comm.EyeDiagram`` convention).
      * ``eye_height_ber_v`` — (μ_hi − Q·σ_hi) − (μ_lo + Q·σ_lo) with
        Q = √2·erfcinv(2·BER): the BER-referenced opening (Keysight/
        Sequel convention; Q(1e-12) ≈ 7).
      * ``ber`` — target BER used for ``eye_height_ber_v``.
    """
    time_ns: np.ndarray
    voltage: np.ndarray
    eye_height_v: float = 0.0
    eye_width_ns: float = 0.0
    jitter_rms_ps: float = 0.0
    eye_height_3sigma_v: float = 0.0
    eye_height_ber_v: float = 0.0
    ber: float = 1e-12


def _band_limited_impulse(
    f_hz: np.ndarray,
    s: np.ndarray,
    t_rise_ns: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Band-limited impulse response of ``s(f)`` — ``(time_ns, impulse)``.

    Uniform frequency grid including DC (zero-order-hold extrapolation),
    Gaussian low-pass window scaled from the rise time
    (``f_c ≈ 0.35 / t_rise``), IFFT.  Pure numpy — scikit-rf removed its
    TDR measurement helpers in the 1.x series.
    """
    f = np.asarray(f_hz, dtype=float)
    s = np.asarray(s, dtype=complex)
    if f.size < 8:
        raise ValueError("need at least 8 frequency points")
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
    dt_ns = 1e9 / (n * df)
    time_ns = np.arange(n) * dt_ns
    return time_ns, impulse


def _s11_to_tdr(
    f_hz: np.ndarray,
    s11: np.ndarray,
    t_rise_ns: float = 0.05,
    z_ref: float = 50.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Band-limited TDR: convert S11(f) to ``(time_ns, impedance_ohms)``.

    Takes the band-limited impulse response (see ``_band_limited_impulse``),
    integrates it to a step response and converts via
    ``Z = Z0 (1 + Γ) / (1 − Γ)``.
    """
    time_ns, impulse = _band_limited_impulse(f_hz, s11, t_rise_ns=t_rise_ns)
    step = np.cumsum(impulse)
    gamma = np.clip(step, -0.99, 0.99)
    z = z_ref * (1.0 + gamma) / (1.0 - gamma)
    return time_ns, z


def _prbs_eye(
    f_hz: np.ndarray,
    s21: np.ndarray,
    bitrate_gbps: float = 10.0,
    n_bits: int = 300,
    amplitude_v: float = 1.0,
    samples_per_ui: int = 128,
    seed: int | None = None,
    ber: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Eye diagram: NRZ PRBS convolved with the channel transfer S21(f).

    Method
    ------
    * Upsample a seeded PRBS to ``samples_per_ui`` samples per unit
      interval (UI = 1/bitrate).
    * Multiply its zero-padded spectrum by S21 interpolated onto the
      same grid.  Below the sweep start S21 is held at its first sample
      (DC extrapolation, as in the TDR path); above the sweep end it is
      set to zero — the data carries no information there and
      fabricating bandwidth would overclaim the eye.  A raised-cosine
      taper over the top 10 % of the band softens the truncation.
    * IFFT → received waveform; discard the turn-on transient; segment
      into UIs; overlay all segments (the classic eye).  The returned
      arrays are NaN-separated per segment for line plotting.

    Metrics are measured from the overlay itself, self-aligned by the
    *received* mid-UI polarity (a channel delay cannot desynchronise
    the reference):
      * eye height — 5th/95th-percentile opening of the two polarity
        clusters at the decision phase (display metric; NOT BER-
        referenced);
      * eye height 3σ / @BER — (μ_hi − k·σ_hi) − (μ_lo + k·σ_lo) on the
        same centre samples, k = 3 (Gaussian 3σ opening, MathWorks
        convention) or k = Q(BER) = √2·erfcinv(2·BER) (Keysight/Sequel
        convention, Q(1e-12) ≈ 7);
      * eye width — contiguous phase window around the decision phase
        where that opening is ≥ 50 % of its peak;
      * jitter RMS — std-dev of mid-level crossing times at the bit
        boundaries (includes ISI; NOT TJ@BER; invariant to a constant
        channel delay).

    Resolution note: a sweep of bandwidth B implies impulse-response
    structure on ~1/B timescales; an eye is only meaningful when the UI
    is several times 1/B.  A band-starved sweep honestly reports a
    small/closed eye.

    Raises ``ValueError`` on degenerate input.
    """
    f = np.asarray(f_hz, dtype=float)
    s21 = np.asarray(s21, dtype=complex)
    if f.ndim != 1 or f.size < 8 or s21.shape != f.shape:
        raise ValueError("need >= 8 frequency points; f and S21 must be "
                         "1-D and equal length")
    df = float(np.median(np.diff(f)))
    if df <= 0:
        raise ValueError("frequency vector must be increasing")
    if samples_per_ui < 8:
        raise ValueError("samples_per_ui must be >= 8")
    if n_bits < 16:
        raise ValueError("n_bits must be >= 16")
    if not 0.0 < ber < 0.5:
        raise ValueError("ber must lie in (0, 0.5)")

    ui_ns = 1.0 / bitrate_gbps
    dt_ns = ui_ns / samples_per_ui
    dt_s = dt_ns * 1e-9

    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, n_bits) * 2.0 - 1.0  # NRZ ±1
    tx = np.repeat(bits, samples_per_ui) * amplitude_v
    n_fft = 2 * len(tx)  # zero-padding: no circular wrap-around
    f_fft = np.fft.rfftfreq(n_fft, d=dt_s)

    # S21 on the transmit grid: DC hold below the sweep, zero above.
    f_clamped = np.minimum(f_fft, f[-1])
    spec_ch = (np.interp(f_clamped, f, s21.real)
               + 1j * np.interp(f_clamped, f, s21.imag))
    spec_ch[f_fft > f[-1]] = 0.0
    # Raised-cosine taper over the top 10 % of the swept band.
    f_taper = 0.9 * f[-1]
    edge = f_fft > f_taper
    if np.any(edge):
        frac = ((f_fft[edge] - f_taper)
                / max(f[-1] - f_taper, 1e-30))
        spec_ch[edge] *= 0.5 * (1.0 + np.cos(np.pi * np.clip(frac, 0.0, 1.0)))

    y = np.fft.irfft(np.fft.rfft(tx, n_fft) * spec_ch, n_fft)

    skip_bits = max(2, n_bits // 10)  # turn-on transient
    n_seg = n_bits - skip_bits
    segs = y[skip_bits * samples_per_ui:
             (skip_bits + n_seg) * samples_per_ui].reshape(
                 n_seg, samples_per_ui)

    centers = segs[:, samples_per_ui // 2]
    hi_mask = centers > 0.0
    lo_mask = ~hi_mask
    n_hi, n_lo = int(hi_mask.sum()), int(lo_mask.sum())

    eye_h = eye_w = eye_h_3s = eye_h_ber = 0.0
    if n_hi >= 2 and n_lo >= 2:
        eye_h = max(0.0, float(np.percentile(centers[hi_mask], 5)
                               - np.percentile(centers[lo_mask], 95)))
        # Industry-referenced heights on the same centre samples:
        # Gaussian per-level tails, k = 3 (3σ) or Q(BER).
        mu_h = float(np.mean(centers[hi_mask]))
        mu_l = float(np.mean(centers[lo_mask]))
        sd_h = float(np.std(centers[hi_mask], ddof=1))
        sd_l = float(np.std(centers[lo_mask], ddof=1))
        eye_h_3s = max(0.0, (mu_h - 3.0 * sd_h) - (mu_l + 3.0 * sd_l))
        q_ber = math.sqrt(2.0) * _erfcinv(2.0 * ber)
        eye_h_ber = max(0.0, (mu_h - q_ber * sd_h) - (mu_l + q_ber * sd_l))
        open_p = (np.percentile(segs[hi_mask], 5, axis=0)
                  - np.percentile(segs[lo_mask], 95, axis=0))
        i_pk = int(np.argmax(open_p))
        peak = float(open_p[i_pk])
        if peak > 0.0:
            thr = 0.5 * peak
            i0 = i_pk
            while i0 > 0 and open_p[i0 - 1] >= thr:
                i0 -= 1
            i1 = i_pk
            while i1 < samples_per_ui - 1 and open_p[i1 + 1] >= thr:
                i1 += 1
            eye_w = (i1 - i0 + 1) * dt_ns

    # Jitter: mid-level crossings near each interior bit boundary.
    jitter_ps = 0.0
    if n_hi >= 2 and n_lo >= 2:
        mid = 0.5 * (float(np.mean(centers[hi_mask]))
                     + float(np.mean(centers[lo_mask])))
        d = segs.ravel() - mid
        half = samples_per_ui // 2
        cross_ns, ideal_ns = [], []
        for k in range(1, n_seg):
            b = k * samples_per_ui
            w = d[b - half: b + half]
            if w.size < 2:
                continue
            flips = np.nonzero(np.diff(np.sign(w)))[0]
            if flips.size == 0:
                continue
            i0 = int(flips[0])
            w0, w1 = float(w[i0]), float(w[i0 + 1])
            frac_cross = w0 / (w0 - w1) if w0 != w1 else 0.0
            cross_ns.append((b - half + i0 + frac_cross) * dt_ns)
            ideal_ns.append(b * dt_ns)
        if len(cross_ns) >= 3:
            jitter_ps = float(np.std(np.asarray(cross_ns)
                                     - np.asarray(ideal_ns)) * 1e3)

    # NaN-separated overlay for line plotting.
    t_ui = np.linspace(0.0, ui_ns, samples_per_ui, endpoint=False)
    pad_t = np.empty((n_seg, samples_per_ui + 1))
    pad_t[:, :samples_per_ui] = t_ui
    pad_t[:, samples_per_ui] = np.nan
    pad_v = np.empty((n_seg, samples_per_ui + 1))
    pad_v[:, :samples_per_ui] = segs
    pad_v[:, samples_per_ui] = np.nan

    metrics = {'eye_height_v': eye_h, 'eye_width_ns': eye_w,
               'jitter_rms_ps': jitter_ps,
               'eye_height_3sigma_v': eye_h_3s,
               'eye_height_ber_v': eye_h_ber, 'ber': ber}
    return pad_t.ravel(), pad_v.ravel(), metrics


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

    def compute_eye(self, bitrate_gbps: float = 10.0, n_bits: int = 300,
                    amplitude_v: float = 1.0, samples_per_ui: int = 128,
                    seed: int | None = None,
                    ber: float = 1e-12) -> EyeResult | None:
        """Eye diagram of the S21 transmission response (PRBS ⊛ channel).

        Needs a ≥ 2-port network (a transmission path to analyse).
        Returns ``None`` when no network is loaded or the transform
        fails — the reason is logged at debug level, never swallowed.
        ``ber`` sets the target BER for the BER-referenced height
        (default 1e-12; see :class:`EyeResult` for all definitions).
        """
        if self._network is None or self._network.nports < 2:
            return None
        try:
            f = np.asarray(self._network.frequency.f, dtype=float)
            s21 = self._network.s[:, 0, 1]
            time_ns, voltage, metrics = _prbs_eye(
                f, s21, bitrate_gbps=bitrate_gbps, n_bits=n_bits,
                amplitude_v=amplitude_v, samples_per_ui=samples_per_ui,
                seed=seed, ber=ber)
            return EyeResult(
                time_ns=time_ns,
                voltage=voltage,
                eye_height_v=metrics['eye_height_v'],
                eye_width_ns=metrics['eye_width_ns'],
                jitter_rms_ps=metrics['jitter_rms_ps'],
                eye_height_3sigma_v=metrics['eye_height_3sigma_v'],
                eye_height_ber_v=metrics['eye_height_ber_v'],
                ber=ber,
            )
        except Exception as e:
            logger.debug("Eye computation failed: %r", e, exc_info=True)
            return None
