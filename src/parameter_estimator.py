"""Physics-based Radar DSP Parameter Estimator & Telemetry Timing Module (v2.0).

Extracts physical target & EW jammer parameters from complex baseband I/Q frames
(default fs = 4096 Hz, N = 2048 -> 500 ms observation window) and STFT spectrograms:
  - Peak Doppler shift fd (Hz) via two-sided Hann-windowed FFT
  - Radial velocity v = (fd * c) / (2 * fc) in m/s and km/h + target direction
  - Drone micro-Doppler sideband spacing (Hz) & estimated rotor RPM
  - Fast Aircraft steady Doppler shift (Hz) & radial speed (km/h)
  - Sweep/Deception Jamming chirp sweep bandwidth (Hz) & sweep rate (Hz/s)
  - Barrage Noise Jamming occupied spectral bandwidth (Hz) & mean PSD (dB)
  - Real per-frame compute timing (STFT ms, ONNX inference ms, total compute ms)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.ndimage import uniform_filter1d

from src.signal_generator import CLASS_NAMES, SPEED_OF_LIGHT
from src.spectrogram import iq_to_spectrogram_with_axes

RADAR_BANDS: Dict[str, float] = {
    "X-Band (10.525 GHz)": 10.525e9,
    "S-Band (3.000 GHz)": 3.0e9,
    "K-Band (24.000 GHz)": 24.0e9,
}
DEFAULT_CARRIER_FREQ_HZ: float = 10.525e9


@dataclass
class RadarTelemetry:
    """Structured telemetry and physical parameter estimates for one radar frame."""

    predicted_class: str
    confidence: float
    probabilities: Dict[str, float]
    carrier_freq_hz: float
    fs_hz: float
    num_samples: int
    observation_window_ms: float
    peak_doppler_hz: float
    radial_velocity_mps: float
    radial_speed_kmh: float
    direction: str
    # Drone-specific
    micro_doppler_spacing_hz: Optional[float]
    estimated_rotor_rpm: Optional[float]
    # Sweep jammer-specific
    sweep_bandwidth_hz: Optional[float]
    sweep_rate_hz_per_s: Optional[float]
    # Barrage jammer-specific
    occupied_bandwidth_hz: Optional[float]
    mean_psd_db: Optional[float]
    # Human-readable secondary metric summary for UI cards
    primary_metric_label: str
    primary_metric_value: str
    # Timing metrics
    stft_compute_ms: float
    onnx_inference_ms: float
    dsp_estimate_ms: float
    total_compute_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return (exps / np.sum(exps)).astype(np.float32)


def doppler_to_velocity(
    doppler_hz: float,
    carrier_freq_hz: float = DEFAULT_CARRIER_FREQ_HZ,
) -> Tuple[float, float, str]:
    """Convert Doppler frequency (Hz) to radial velocity (m/s, km/h) and direction.

    Formula: v = (fd * c) / (2 * fc)
    """
    v_mps = (float(doppler_hz) * SPEED_OF_LIGHT) / (2.0 * float(carrier_freq_hz))
    speed_kmh = abs(v_mps) * 3.6
    if doppler_hz > 15.0:
        direction = "Approaching"
    elif doppler_hz < -15.0:
        direction = "Receding"
    else:
        direction = "Stationary/Clutter"
    return float(v_mps), float(speed_kmh), direction


def estimate_peak_doppler(iq_signal: np.ndarray, fs: float = 4096.0) -> Tuple[float, np.ndarray, np.ndarray]:
    """Estimate peak Doppler frequency (Hz) from a two-sided Hann-windowed FFT.

    Returns:
        (peak_doppler_hz, freqs_hz, power_spectrum)
    """
    sig = np.asarray(iq_signal, dtype=np.complex128)
    n = len(sig)
    win = np.hanning(n)
    win_norm = np.sum(win ** 2)
    spec = np.fft.fftshift(np.fft.fft(sig * win))
    freqs = np.fft.fftshift(np.fft.fftfreq(n, d=1.0 / fs))
    power = (np.abs(spec) ** 2) / max(win_norm * fs, 1e-12)
    peak_idx = int(np.argmax(power))
    return float(freqs[peak_idx]), freqs, power


def _estimate_drone_micro_doppler(
    iq_signal: np.ndarray,
    fs: float,
    peak_doppler_hz: float,
) -> Tuple[float, float]:
    """Estimate Drone fundamental micro-Doppler sideband spacing (Hz) and rotor RPM."""
    n = len(iq_signal)
    t = np.arange(n, dtype=np.float64) / fs
    # Demodulate main body Doppler shift to isolate rotor sideband spectrum around 0 Hz
    demod = np.asarray(iq_signal, dtype=np.complex128) * np.exp(-1j * 2.0 * np.pi * peak_doppler_hz * t)
    win = np.hanning(n)
    spec = np.fft.fftshift(np.fft.fft(demod * win))
    freqs = np.fft.fftshift(np.fft.fftfreq(n, d=1.0 / fs))
    mag_sq = np.abs(spec) ** 2

    # Build symmetric sideband power curve P_sym(f) for f >= 0
    center = n // 2
    pos_freqs = freqs[center:]
    pos_pow = mag_sq[center:]
    neg_pow = mag_sq[center::-1]
    m_len = min(len(pos_pow), len(neg_pow))
    sym_pow = pos_pow[:m_len] + neg_pow[:m_len]
    sym_freqs = pos_freqs[:m_len]

    # Harmonic Sum Spectrum (HSS) over candidate fundamental rotor frequencies [18, 62] Hz
    candidates = np.linspace(18.0, 62.0, 89)
    best_f0 = 35.0
    best_score = -1.0
    for f0 in candidates:
        score = 0.0
        for harm in (1, 2, 3, 4):
            target = harm * f0
            idx = int(np.argmin(np.abs(sym_freqs - target)))
            # Local max within +/- 2 Hz bin tolerance
            lo = max(0, idx - 1)
            hi = min(len(sym_pow), idx + 2)
            score += float(np.max(sym_pow[lo:hi])) / harm
        if score > best_score:
            best_score = score
            best_f0 = float(f0)

    rpm = best_f0 * 60.0
    return float(best_f0), float(rpm)


def _estimate_sweep_parameters(
    db_spec: np.ndarray,
    freqs_hz: np.ndarray,
    times_s: np.ndarray,
    fs: float,
) -> Tuple[float, float]:
    """Estimate chirp sweep bandwidth (Hz) and sweep rate (Hz/s) from STFT ridge tracking."""
    # Track instantaneous frequency ridge per time column
    peak_indices = np.argmax(db_spec, axis=0)
    ridge_freqs = freqs_hz[peak_indices].astype(np.float64)

    # Filter out low-SNR noise columns if clear signal peaks exist
    col_peaks = np.max(db_spec, axis=0)
    col_med = np.median(db_spec, axis=0)
    snr_margin = col_peaks - col_med
    active_mask = snr_margin >= np.percentile(snr_margin, 25)
    valid_freqs = ridge_freqs[active_mask] if np.sum(active_mask) >= 6 else ridge_freqs

    sweep_bw_hz = float(np.percentile(valid_freqs, 97) - np.percentile(valid_freqs, 3))
    sweep_bw_hz = float(np.clip(sweep_bw_hz, 0.0, fs))

    dt = float(times_s[1] - times_s[0]) if len(times_s) > 1 else 0.008
    diffs = np.abs(np.diff(ridge_freqs))
    # Exclude wrap-around discontinuities (> 35% of Nyquist band)
    non_wrap = diffs[diffs < 0.35 * fs]
    if len(non_wrap) > 0:
        # Take upper quartile / median of active chirp slope to ignore turnaround plateaus
        slope_hz_s = float(np.percentile(non_wrap, 70) / max(dt, 1e-6))
    else:
        slope_hz_s = float(sweep_bw_hz / max(times_s[-1] - times_s[0], 1e-3))

    return float(sweep_bw_hz), float(slope_hz_s)


def _estimate_barrage_parameters(
    power_spectrum: np.ndarray,
    fs: float,
) -> Tuple[float, float]:
    """Estimate occupied spectral bandwidth (Hz) and mean spectral power density (dB)."""
    smoothed = uniform_filter1d(power_spectrum.astype(np.float64), size=max(9, len(power_spectrum) // 64))
    psd_db = 10.0 * np.log10(smoothed + 1e-12)
    mean_psd_db = float(10.0 * np.log10(np.mean(power_spectrum) + 1e-12))

    # Occupied bandwidth: fraction of spectrum within 6 dB of the 90th-percentile passband level
    ref_db = float(np.percentile(psd_db, 90))
    occ_fraction = float(np.mean(psd_db >= (ref_db - 6.0)))
    occupied_bw_hz = float(occ_fraction * fs)
    return occupied_bw_hz, mean_psd_db


def estimate_radar_parameters(
    iq_signal: np.ndarray,
    fs: float = 4096.0,
    carrier_freq_hz: float = DEFAULT_CARRIER_FREQ_HZ,
    onnx_session: Optional[Any] = None,
    predicted_class_override: Optional[str] = None,
    precomputed_stft: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
) -> Tuple[RadarTelemetry, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Run full STFT extraction, optional ONNX classification, and physical parameter estimation.

    Returns:
        (RadarTelemetry, (norm_tensor, db_spec, freqs_hz, times_s))
    """
    t_total_start = time.perf_counter()
    sig = np.asarray(iq_signal)
    n_samples = len(sig)
    obs_window_ms = (n_samples / float(fs)) * 1000.0

    # 1. STFT Extraction timing
    t_stft_start = time.perf_counter()
    if precomputed_stft is None:
        stft_tuple = iq_to_spectrogram_with_axes(sig, fs=fs)
    else:
        stft_tuple = precomputed_stft
    stft_compute_ms = (time.perf_counter() - t_stft_start) * 1000.0

    norm_tensor, db_spec, freqs_hz, times_s = stft_tuple

    # 2. ONNX Runtime Inference timing
    onnx_inference_ms = 0.0
    probs_dict: Dict[str, float]
    if onnx_session is not None:
        input_np = norm_tensor[np.newaxis, :, :, :].astype(np.float32)
        t_ort_start = time.perf_counter()
        logits = onnx_session.run(["logits"], {"spectrogram": input_np})[0][0]
        onnx_inference_ms = (time.perf_counter() - t_ort_start) * 1000.0
        probs = _softmax(logits)
        pred_idx = int(np.argmax(probs))
        pred_class = predicted_class_override or CLASS_NAMES[pred_idx]
        confidence = float(probs[pred_idx])
        probs_dict = {name: float(probs[i]) for i, name in enumerate(CLASS_NAMES)}
    else:
        pred_class = predicted_class_override or "Drone"
        confidence = 1.0
        probs_dict = {name: (1.0 if name == pred_class else 0.0) for name in CLASS_NAMES}

    # 3. Physical DSP Parameter Estimation timing
    t_dsp_start = time.perf_counter()
    peak_fd_hz, _, power_spec = estimate_peak_doppler(sig, fs=fs)
    v_mps, speed_kmh, direction = doppler_to_velocity(peak_fd_hz, carrier_freq_hz=carrier_freq_hz)

    micro_spacing_hz: Optional[float] = None
    rotor_rpm: Optional[float] = None
    sweep_bw_hz: Optional[float] = None
    sweep_rate_hz_s: Optional[float] = None
    occupied_bw_hz: Optional[float] = None
    mean_psd_db: Optional[float] = None

    if pred_class == "Drone":
        micro_spacing_hz, rotor_rpm = _estimate_drone_micro_doppler(sig, fs=fs, peak_doppler_hz=peak_fd_hz)
        primary_label = "Rotor Blade-Flash / Sideband"
        primary_value = f"{rotor_rpm:,.0f} RPM ({micro_spacing_hz:.1f} Hz)"
    elif pred_class == "Fast Aircraft":
        primary_label = "Steady Doppler Shift"
        primary_value = f"{peak_fd_hz:+.1f} Hz ({speed_kmh:.1f} km/h)"
    elif pred_class == "Sweep/Deception Jamming":
        sweep_bw_hz, sweep_rate_hz_s = _estimate_sweep_parameters(db_spec, freqs_hz, times_s, fs=fs)
        primary_label = "Chirp Sweep Rate / BW"
        primary_value = f"{sweep_rate_hz_s/1000.0:.1f} kHz/s ({sweep_bw_hz:.0f} Hz)"
    else:
        occupied_bw_hz, mean_psd_db = _estimate_barrage_parameters(power_spec, fs=fs)
        primary_label = "Occupied BW / Mean PSD"
        primary_value = f"{occupied_bw_hz:.0f} Hz ({mean_psd_db:.1f} dB)"

    dsp_estimate_ms = (time.perf_counter() - t_dsp_start) * 1000.0
    total_compute_ms = (time.perf_counter() - t_total_start) * 1000.0

    telemetry = RadarTelemetry(
        predicted_class=pred_class,
        confidence=confidence,
        probabilities=probs_dict,
        carrier_freq_hz=float(carrier_freq_hz),
        fs_hz=float(fs),
        num_samples=int(n_samples),
        observation_window_ms=round(obs_window_ms, 2),
        peak_doppler_hz=round(peak_fd_hz, 2),
        radial_velocity_mps=round(v_mps, 3),
        radial_speed_kmh=round(speed_kmh, 2),
        direction=direction,
        micro_doppler_spacing_hz=round(micro_spacing_hz, 2) if micro_spacing_hz is not None else None,
        estimated_rotor_rpm=round(rotor_rpm, 1) if rotor_rpm is not None else None,
        sweep_bandwidth_hz=round(sweep_bw_hz, 1) if sweep_bw_hz is not None else None,
        sweep_rate_hz_per_s=round(sweep_rate_hz_s, 1) if sweep_rate_hz_s is not None else None,
        occupied_bandwidth_hz=round(occupied_bw_hz, 1) if occupied_bw_hz is not None else None,
        mean_psd_db=round(mean_psd_db, 2) if mean_psd_db is not None else None,
        primary_metric_label=primary_label,
        primary_metric_value=primary_value,
        stft_compute_ms=round(stft_compute_ms, 3),
        onnx_inference_ms=round(onnx_inference_ms, 3),
        dsp_estimate_ms=round(dsp_estimate_ms, 3),
        total_compute_ms=round(total_compute_ms, 3),
    )
    return telemetry, stft_tuple
