"""Synthetic Radar Micro-Doppler & Electronic Warfare (EW) IQ Signal Generator.

Synthesizes complex baseband I/Q radar return signals for four threat classes:
1. Drone (main Doppler shift + periodic micro-Doppler rotor sidebands)
2. Fast Aircraft (high constant/linear-chirp Doppler shift)
3. Barrage Noise Jamming (broadband high-variance interference)
4. Sweep/Deception Jamming (frequency-sweeping LFM/triangle chirp jamming)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Union

import numpy as np
from scipy.signal import butter, sosfilt

SEED: int = 42
SPEED_OF_LIGHT: float = 299_792_458.0

CLASS_NAMES: Tuple[str, ...] = (
    "Drone",
    "Fast Aircraft",
    "Barrage Noise Jamming",
    "Sweep/Deception Jamming",
)
CLASS_TO_IDX: Dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}


@dataclass(frozen=True)
class SignalConfig:
    """Configuration for baseband I/Q radar signal synthesis."""

    fs: float = 4096.0
    duration: float = 0.5
    carrier_freq_hz: float = 2.4e9
    seed: int = SEED

    @property
    def num_samples(self) -> int:
        return int(round(self.fs * self.duration))


def velocity_to_doppler(velocity_mps: float, carrier_freq_hz: float = 2.4e9) -> float:
    """Convert radial velocity (m/s) to monostatic Doppler shift (Hz)."""
    return (2.0 * velocity_mps * carrier_freq_hz) / SPEED_OF_LIGHT


def _normalize_power(sig: np.ndarray) -> np.ndarray:
    """Scale complex signal to unit average power."""
    power = float(np.mean(np.abs(sig) ** 2))
    if power <= 1e-18:
        return sig.astype(np.complex64)
    return (sig / np.sqrt(power)).astype(np.complex64)


def add_awgn(
    clean_signal: np.ndarray,
    snr_db: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, float]:
    """Add complex white Gaussian noise at the specified SNR (dB).

    Returns:
        Tuple of (noisy_signal, measured_snr_db_theoretical_noise_power).
    """
    sig_power = float(np.mean(np.abs(clean_signal) ** 2))
    if sig_power <= 1e-18:
        sig_power = 1.0
    snr_linear = 10.0 ** (float(snr_db) / 10.0)
    noise_power = sig_power / snr_linear
    std_per_comp = np.sqrt(noise_power / 2.0)
    noise = std_per_comp * (
        rng.standard_normal(clean_signal.shape) + 1j * rng.standard_normal(clean_signal.shape)
    )
    noisy = (clean_signal + noise).astype(np.complex64)
    return noisy, float(noise_power)


def _generate_drone(
    t: np.ndarray,
    rng: np.random.Generator,
    carrier_freq_hz: float,
    doppler_hz: Optional[float] = None,
    velocity_mps: Optional[float] = None,
    rotor_rate_hz: Optional[float] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    if doppler_hz is None:
        if velocity_mps is not None:
            doppler_hz = velocity_to_doppler(velocity_mps, carrier_freq_hz)
        else:
            sign = float(rng.choice([-1.0, 1.0]))
            doppler_hz = sign * float(rng.uniform(70.0, 480.0))

    f_rot = float(rotor_rate_hz) if rotor_rate_hz is not None else float(rng.uniform(22.0, 52.0))
    num_blades = int(rng.choice([2, 3, 4]))
    wavelength = SPEED_OF_LIGHT / carrier_freq_hz
    blade_len = float(rng.uniform(0.11, 0.24))
    aspect_cos = float(rng.uniform(0.65, 1.0))
    # Modulation index governs micro-Doppler sideband excursion
    beta = (4.0 * np.pi / wavelength) * blade_len * aspect_cos
    beta = float(np.clip(beta, 2.5, 9.5))

    phi_body = float(rng.uniform(0.0, 2.0 * np.pi))
    body = np.exp(1j * (2.0 * np.pi * doppler_hz * t + phi_body))

    rotor_sum = np.zeros_like(t, dtype=np.complex128)
    for k in range(num_blades):
        theta_k = (2.0 * np.pi * k) / num_blades + float(rng.uniform(-0.05, 0.05))
        # Periodic blade-flash amplitude envelope enhances micro-Doppler harmonics
        flash_env = 0.65 + 0.35 * np.cos(2.0 * np.pi * f_rot * t + theta_k)
        phase = 2.0 * np.pi * doppler_hz * t + beta * np.sin(2.0 * np.pi * f_rot * t + theta_k)
        rotor_sum += flash_env * np.exp(1j * (phase + phi_body))

    rotor_weight = float(rng.uniform(0.75, 1.25)) / np.sqrt(num_blades)
    clean = body + rotor_weight * rotor_sum
    meta = {
        "doppler_hz": float(doppler_hz),
        "rotor_rate_hz": float(f_rot),
        "num_blades": float(num_blades),
        "modulation_index": float(beta),
    }
    return _normalize_power(clean), meta


def _generate_fast_aircraft(
    t: np.ndarray,
    rng: np.random.Generator,
    carrier_freq_hz: float,
    doppler_hz: Optional[float] = None,
    velocity_mps: Optional[float] = None,
    accel_hz_per_s: Optional[float] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    if doppler_hz is None:
        if velocity_mps is not None:
            doppler_hz = velocity_to_doppler(velocity_mps, carrier_freq_hz)
        else:
            sign = float(rng.choice([-1.0, 1.0]))
            doppler_hz = sign * float(rng.uniform(720.0, 1780.0))

    chirp_rate = (
        float(accel_hz_per_s) if accel_hz_per_s is not None else float(rng.uniform(-160.0, 160.0))
    )
    phi_0 = float(rng.uniform(0.0, 2.0 * np.pi))

    # Subtle jet engine modulation (<5% power) with strong primary fuselage Doppler ridge
    phase = 2.0 * np.pi * doppler_hz * t + np.pi * chirp_rate * (t ** 2) + phi_0
    clean = np.exp(1j * phase)
    if rng.random() < 0.5:
        f_jem = float(rng.uniform(180.0, 360.0))
        clean = clean + 0.08 * np.exp(1j * (phase + 0.25 * np.sin(2.0 * np.pi * f_jem * t)))

    meta = {
        "doppler_hz": float(doppler_hz),
        "accel_hz_per_s": float(chirp_rate),
    }
    return _normalize_power(clean), meta


def _generate_barrage_jamming(
    t: np.ndarray,
    fs: float,
    rng: np.random.Generator,
    bandwidth_fraction: Optional[float] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    n = len(t)
    bw_frac = (
        float(bandwidth_fraction)
        if bandwidth_fraction is not None
        else float(rng.uniform(0.60, 0.92))
    )
    bw_frac = float(np.clip(bw_frac, 0.45, 0.96))

    # Synthesize complex broadband interference via spectral shaping + temporal burst texture
    raw_i = rng.standard_normal(n)
    raw_q = rng.standard_normal(n)
    raw = raw_i + 1j * raw_q

    sos = butter(4, bw_frac, btype="low", output="sos")
    filtered = sosfilt(sos, raw)

    # Random frequency shift of the wide barrage envelope and non-stationary power ripples
    center_shift = float(rng.uniform(-0.12 * fs, 0.12 * fs))
    ripple_freq = float(rng.uniform(4.0, 18.0))
    envelope = 0.70 + 0.30 * np.sin(2.0 * np.pi * ripple_freq * t + rng.uniform(0, 2 * np.pi))
    clean = filtered * envelope * np.exp(1j * 2.0 * np.pi * center_shift * t)

    meta = {
        "bandwidth_hz": float(bw_frac * fs),
        "center_shift_hz": float(center_shift),
    }
    return _normalize_power(clean), meta


def _generate_sweep_jamming(
    t: np.ndarray,
    fs: float,
    rng: np.random.Generator,
    sweep_bw_hz: Optional[float] = None,
    sweep_rate_hz: Optional[float] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    bw = float(sweep_bw_hz) if sweep_bw_hz is not None else float(rng.uniform(1400.0, 3400.0))
    bw = float(np.clip(bw, 600.0, 0.92 * fs))
    rate = float(sweep_rate_hz) if sweep_rate_hz is not None else float(rng.uniform(4.0, 14.0))
    dt = 1.0 / fs

    mode = str(rng.choice(["sawtooth", "triangle", "sinusoidal"]))
    phase_offset = float(rng.uniform(0.0, 1.0))
    center_freq = float(rng.uniform(-0.15 * fs, 0.15 * fs))

    u = (rate * t + phase_offset) % 1.0
    if mode == "sawtooth":
        f_inst = center_freq + bw * (u - 0.5)
    elif mode == "triangle":
        tri = 1.0 - 2.0 * np.abs(u - 0.5)
        f_inst = center_freq + bw * (tri - 0.5)
    else:
        f_inst = center_freq + 0.5 * bw * np.sin(2.0 * np.pi * (rate * t + phase_offset))

    # Wrap instantaneous frequency safely within Nyquist bounds [-fs/2, fs/2]
    f_inst = ((f_inst + 0.5 * fs) % fs) - 0.5 * fs
    inst_phase = 2.0 * np.pi * np.cumsum(f_inst) * dt + float(rng.uniform(0.0, 2.0 * np.pi))
    clean = np.exp(1j * inst_phase)

    meta = {
        "sweep_bw_hz": float(bw),
        "sweep_rate_hz": float(rate),
    }
    return _normalize_power(clean), meta


def generate_signal(
    target_class: Union[str, int],
    snr_db: float = 10.0,
    config: Optional[SignalConfig] = None,
    rng: Optional[np.random.Generator] = None,
    doppler_hz: Optional[float] = None,
    velocity_mps: Optional[float] = None,
    rotor_rate_hz: Optional[float] = None,
    accel_hz_per_s: Optional[float] = None,
    bandwidth_fraction: Optional[float] = None,
    sweep_bw_hz: Optional[float] = None,
    sweep_rate_hz: Optional[float] = None,
    return_meta: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, float]]]:
    """Generate a synthetic complex IQ radar signal for a given class and SNR.

    Args:
        target_class: Class name or integer index in [0, 3].
        snr_db: Signal-to-noise ratio in dB (typically -10 to +20 dB).
        config: Optional SignalConfig instance.
        rng: Optional NumPy random Generator for deterministic sampling.
        doppler_hz: Optional explicit Doppler frequency (Hz) for Drone / Fast Aircraft.
        velocity_mps: Optional radial velocity (m/s) converted using carrier_freq_hz.
        rotor_rate_hz: Optional rotor rotation frequency (Hz) for Drone.
        accel_hz_per_s: Optional chirp acceleration rate (Hz/s) for Fast Aircraft.
        bandwidth_fraction: Optional relative bandwidth (0-1) for Barrage Jamming.
        sweep_bw_hz: Optional sweep bandwidth (Hz) for Sweep Jamming.
        sweep_rate_hz: Optional sweep repetition frequency (Hz) for Sweep Jamming.
        return_meta: If True, returns (iq_signal, metadata_dict).

    Returns:
        Complex64 1D NumPy array of shape (config.num_samples,), or tuple with metadata.
    """
    cfg = config or SignalConfig()
    local_rng = rng if rng is not None else np.random.default_rng(cfg.seed)

    if isinstance(target_class, int):
        if target_class < 0 or target_class >= len(CLASS_NAMES):
            raise ValueError(f"Invalid class index {target_class}; expected 0..{len(CLASS_NAMES)-1}")
        class_name = CLASS_NAMES[target_class]
    else:
        if target_class not in CLASS_TO_IDX:
            raise ValueError(f"Unknown target class '{target_class}'. Expected one of {CLASS_NAMES}.")
        class_name = target_class

    n = cfg.num_samples
    t = np.arange(n, dtype=np.float64) / cfg.fs

    if class_name == "Drone":
        clean, meta = _generate_drone(
            t,
            local_rng,
            cfg.carrier_freq_hz,
            doppler_hz=doppler_hz,
            velocity_mps=velocity_mps,
            rotor_rate_hz=rotor_rate_hz,
        )
    elif class_name == "Fast Aircraft":
        clean, meta = _generate_fast_aircraft(
            t,
            local_rng,
            cfg.carrier_freq_hz,
            doppler_hz=doppler_hz,
            velocity_mps=velocity_mps,
            accel_hz_per_s=accel_hz_per_s,
        )
    elif class_name == "Barrage Noise Jamming":
        clean, meta = _generate_barrage_jamming(
            t,
            cfg.fs,
            local_rng,
            bandwidth_fraction=bandwidth_fraction,
        )
    else:
        clean, meta = _generate_sweep_jamming(
            t,
            cfg.fs,
            local_rng,
            sweep_bw_hz=sweep_bw_hz,
            sweep_rate_hz=sweep_rate_hz,
        )

    noisy, noise_power = add_awgn(clean, snr_db=snr_db, rng=local_rng)
    meta["snr_db"] = float(snr_db)
    meta["class_idx"] = float(CLASS_TO_IDX[class_name])
    meta["noise_power"] = float(noise_power)
    meta["signal_power"] = float(np.mean(np.abs(clean) ** 2))

    if return_meta:
        return noisy, meta
    return noisy


def generate_dataset(
    samples_per_class: int = 600,
    snr_range: Tuple[float, float] = (-10.0, 20.0),
    snr_levels: Optional[Tuple[float, ...]] = (-10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0),
    config: Optional[SignalConfig] = None,
    seed: int = SEED,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a balanced multi-class complex IQ dataset across SNR levels.

    Returns:
        Tuple (signals, labels, snrs) where:
            signals: complex64 array of shape (N, num_samples)
            labels: int64 array of shape (N,)
            snrs: float32 array of shape (N,)
    """
    cfg = config or SignalConfig(seed=seed)
    rng = np.random.default_rng(seed)

    total = samples_per_class * len(CLASS_NAMES)
    signals = np.zeros((total, cfg.num_samples), dtype=np.complex64)
    labels = np.zeros((total,), dtype=np.int64)
    snrs = np.zeros((total,), dtype=np.float32)

    idx = 0
    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        for i in range(samples_per_class):
            if snr_levels is not None and len(snr_levels) > 0:
                base_snr = snr_levels[i % len(snr_levels)]
                # Add small uniform jitter within +/-1.5 dB clamped to snr_range
                snr_val = float(
                    np.clip(base_snr + rng.uniform(-1.5, 1.5), snr_range[0], snr_range[1])
                )
            else:
                snr_val = float(rng.uniform(snr_range[0], snr_range[1]))

            sig = generate_signal(cls_name, snr_db=snr_val, config=cfg, rng=rng)
            signals[idx] = sig
            labels[idx] = cls_idx
            snrs[idx] = snr_val
            idx += 1

    # Deterministic shuffle
    perm = rng.permutation(total)
    return signals[perm], labels[perm], snrs[perm]
