"""Time-frequency STFT spectrogram feature extraction for complex I/Q radar signals."""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.ndimage import zoom
from scipy.signal import stft

TARGET_HEIGHT: int = 128
TARGET_WIDTH: int = 64


def _resize_2d(arr: np.ndarray, target_shape: Tuple[int, int]) -> np.ndarray:
    """Resize a 2D array to target_shape using bilinear interpolation."""
    if arr.shape == target_shape:
        return arr
    zoom_factors = (target_shape[0] / arr.shape[0], target_shape[1] / arr.shape[1])
    return zoom(arr, zoom_factors, order=1)


def iq_to_spectrogram_with_axes(
    iq_signal: np.ndarray,
    fs: float = 4096.0,
    nperseg: int = 128,
    noverlap: int = 96,
    target_shape: Tuple[int, int] = (TARGET_HEIGHT, TARGET_WIDTH),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute normalized STFT log-magnitude spectrogram and physical axes.

    Args:
        iq_signal: 1D complex I/Q array of shape (N,).
        fs: Sampling rate in Hz.
        nperseg: STFT window length.
        noverlap: STFT overlap length.
        target_shape: Fixed spatial shape (H, W) for the 2D CNN.

    Returns:
        Tuple of:
            norm_tensor: float32 array of shape (1, H, W), zero-mean unit-variance.
            db_spec: float32 array of shape (H, W) in dB scale (for plotting).
            freqs_hz: 1D float32 array of shifted Doppler frequencies (Hz).
            times_s: 1D float32 array of time bin centers (s).
    """
    sig = np.asarray(iq_signal)
    if sig.ndim != 1:
        raise ValueError(f"Expected 1D complex IQ signal, got shape {sig.shape}")

    freqs, times, zxx = stft(
        sig,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        return_onesided=False,
        boundary=None,
        padded=False,
    )

    freqs_shifted = np.fft.fftshift(freqs).astype(np.float32)
    zxx_shifted = np.fft.fftshift(zxx, axes=0)

    mag = np.abs(zxx_shifted)
    db_spec = 20.0 * np.log10(mag + 1e-6)
    db_spec_resized = _resize_2d(db_spec, target_shape).astype(np.float32)

    mean = float(np.mean(db_spec_resized))
    std = float(np.std(db_spec_resized))
    norm_spec = ((db_spec_resized - mean) / (std + 1e-6)).astype(np.float32)

    norm_tensor = norm_spec[np.newaxis, :, :]
    times_resized = np.linspace(
        float(times[0]) if len(times) else 0.0,
        float(times[-1]) if len(times) else len(sig) / fs,
        target_shape[1],
        dtype=np.float32,
    )
    freqs_resized = np.linspace(
        float(freqs_shifted[0]),
        float(freqs_shifted[-1]),
        target_shape[0],
        dtype=np.float32,
    )

    return norm_tensor, db_spec_resized, freqs_resized, times_resized


def iq_to_spectrogram(
    iq_signal: np.ndarray,
    fs: float = 4096.0,
    nperseg: int = 128,
    noverlap: int = 96,
    target_shape: Tuple[int, int] = (TARGET_HEIGHT, TARGET_WIDTH),
) -> np.ndarray:
    """Convert 1D or batched 2D complex IQ signals into normalized STFT tensors.

    Args:
        iq_signal: Complex array of shape (N,) or (B, N).

    Returns:
        float32 array of shape (1, H, W) for 1D input or (B, 1, H, W) for 2D input.
    """
    arr = np.asarray(iq_signal)
    if arr.ndim == 1:
        norm_tensor, _, _, _ = iq_to_spectrogram_with_axes(
            arr,
            fs=fs,
            nperseg=nperseg,
            noverlap=noverlap,
            target_shape=target_shape,
        )
        return norm_tensor

    if arr.ndim == 2:
        batch = np.empty((arr.shape[0], 1, target_shape[0], target_shape[1]), dtype=np.float32)
        for i in range(arr.shape[0]):
            batch[i] = iq_to_spectrogram_with_axes(
                arr[i],
                fs=fs,
                nperseg=nperseg,
                noverlap=noverlap,
                target_shape=target_shape,
            )[0]
        return batch

    raise ValueError(f"Expected 1D or 2D IQ array, got shape {arr.shape}")
