"""Unit tests for RadarShield AI signal generation, STFT, CNN, Grad-CAM, and ONNX parity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch

from src.model import RadarShieldCNN, count_parameters
from src.signal_generator import CLASS_NAMES, SEED, SignalConfig, generate_signal
from src.spectrogram import TARGET_HEIGHT, TARGET_WIDTH, iq_to_spectrogram


def test_signal_shapes_and_reproducibility() -> None:
    cfg = SignalConfig(fs=4096.0, duration=0.5, seed=SEED)
    for cls_name in CLASS_NAMES:
        sig1 = generate_signal(cls_name, snr_db=10.0, config=cfg, rng=np.random.default_rng(SEED))
        sig2 = generate_signal(cls_name, snr_db=10.0, config=cfg, rng=np.random.default_rng(SEED))
        assert sig1.shape == (cfg.num_samples,)
        assert np.iscomplexobj(sig1)
        assert np.all(np.isfinite(sig1))
        assert np.allclose(sig1, sig2)


def test_signal_snr_scaling() -> None:
    cfg = SignalConfig(fs=4096.0, duration=0.5, seed=SEED)
    low_snr, meta_low = generate_signal(
        "Fast Aircraft",
        snr_db=-10.0,
        config=cfg,
        rng=np.random.default_rng(123),
        return_meta=True,
    )
    high_snr, meta_high = generate_signal(
        "Fast Aircraft",
        snr_db=20.0,
        config=cfg,
        rng=np.random.default_rng(123),
        return_meta=True,
    )
    # Unit clean signal power => total power is ~ 1 + noise_power
    assert meta_low["noise_power"] > meta_high["noise_power"] * 500.0
    assert float(np.mean(np.abs(low_snr) ** 2)) > float(np.mean(np.abs(high_snr) ** 2)) * 5.0


def test_stft_dimensions_and_normalization() -> None:
    cfg = SignalConfig()
    sig = generate_signal("Drone", snr_db=5.0, config=cfg, rng=np.random.default_rng(SEED))
    spec = iq_to_spectrogram(sig, fs=cfg.fs)
    assert spec.shape == (1, TARGET_HEIGHT, TARGET_WIDTH)
    assert spec.dtype == np.float32
    assert np.all(np.isfinite(spec))
    assert abs(float(np.mean(spec))) < 1e-4
    assert abs(float(np.std(spec)) - 1.0) < 1e-2


def test_cnn_forward_and_parameter_budget() -> None:
    model = RadarShieldCNN(num_classes=len(CLASS_NAMES))
    params = count_parameters(model)
    assert params < 100_000, f"Expected <100K parameters, got {params}"

    model.eval()
    x = torch.randn(4, 1, TARGET_HEIGHT, TARGET_WIDTH)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (4, len(CLASS_NAMES))
    assert torch.all(torch.isfinite(out))


def test_gradcam_shape_and_bounds() -> None:
    model = RadarShieldCNN(num_classes=len(CLASS_NAMES))
    model.eval()
    cfg = SignalConfig()
    sig = generate_signal("Drone", snr_db=10.0, config=cfg, rng=np.random.default_rng(SEED))
    spec = iq_to_spectrogram(sig, fs=cfg.fs)
    x = torch.from_numpy(spec).unsqueeze(0)

    heatmap, logits, probs = model.compute_gradcam(x)
    assert heatmap.shape == (TARGET_HEIGHT, TARGET_WIDTH)
    assert float(heatmap.min()) >= 0.0
    assert float(heatmap.max()) <= 1.0 + 1e-6
    assert logits.shape == (len(CLASS_NAMES),)
    assert probs.shape == (len(CLASS_NAMES),)
    assert pytest.approx(float(probs.sum()), abs=1e-4) == 1.0


def test_onnx_export_and_parity(tmp_path: Path) -> None:
    model = RadarShieldCNN(num_classes=len(CLASS_NAMES))
    model.eval()

    dummy = torch.randn(1, 1, TARGET_HEIGHT, TARGET_WIDTH)
    onnx_path = tmp_path / "test_radarshield.onnx"
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["spectrogram"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
    )
    assert onnx_path.exists()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    test_inp = np.random.default_rng(SEED).standard_normal(
        (1, 1, TARGET_HEIGHT, TARGET_WIDTH)
    ).astype(np.float32)

    with torch.no_grad():
        pt_out = model(torch.from_numpy(test_inp)).numpy()
    ort_out = sess.run(["logits"], {"spectrogram": test_inp})[0]

    assert pt_out.shape == ort_out.shape == (1, len(CLASS_NAMES))
    assert np.allclose(pt_out, ort_out, atol=1e-4, rtol=1e-4)


def test_doppler_velocity_formula_and_direction() -> None:
    from src.parameter_estimator import RADAR_BANDS, doppler_to_velocity
    from src.signal_generator import SPEED_OF_LIGHT

    fc = RADAR_BANDS["X-Band (10.525 GHz)"]
    v_mps, speed_kmh, direction = doppler_to_velocity(500.0, carrier_freq_hz=fc)
    expected_v = (500.0 * SPEED_OF_LIGHT) / (2.0 * fc)
    assert pytest.approx(v_mps, rel=1e-6) == expected_v
    assert pytest.approx(speed_kmh, rel=1e-6) == abs(expected_v) * 3.6
    assert direction == "Approaching"

    v_neg, _, dir_neg = doppler_to_velocity(-500.0, carrier_freq_hz=RADAR_BANDS["S-Band (3.000 GHz)"])
    assert v_neg < 0.0
    assert dir_neg == "Receding"

    _, _, dir_stat = doppler_to_velocity(4.0, carrier_freq_hz=RADAR_BANDS["K-Band (24.000 GHz)"])
    assert dir_stat == "Stationary/Clutter"


def test_parameter_estimator_drone_micro_doppler() -> None:
    from src.parameter_estimator import DEFAULT_CARRIER_FREQ_HZ, estimate_radar_parameters

    cfg = SignalConfig(fs=4096.0, duration=0.5, carrier_freq_hz=DEFAULT_CARRIER_FREQ_HZ)
    iq = generate_signal(
        "Drone",
        snr_db=10.0,
        config=cfg,
        rng=np.random.default_rng(SEED),
        doppler_hz=320.0,
        rotor_rate_hz=36.0,
    )
    tel, _ = estimate_radar_parameters(
        iq,
        fs=cfg.fs,
        carrier_freq_hz=DEFAULT_CARRIER_FREQ_HZ,
        predicted_class_override="Drone",
    )
    assert tel.direction == "Approaching"
    assert abs(tel.peak_doppler_hz - 320.0) < 25.0
    assert tel.micro_doppler_spacing_hz is not None
    assert 15.0 <= tel.micro_doppler_spacing_hz <= 75.0
    assert tel.estimated_rotor_rpm is not None and tel.estimated_rotor_rpm > 900.0
    assert tel.observation_window_ms == 500.0
    assert tel.stft_compute_ms > 0.0
    assert tel.total_compute_ms >= tel.stft_compute_ms


def test_parameter_estimator_sweep_and_barrage() -> None:
    from src.parameter_estimator import DEFAULT_CARRIER_FREQ_HZ, estimate_radar_parameters

    cfg = SignalConfig(fs=4096.0, duration=0.5, carrier_freq_hz=DEFAULT_CARRIER_FREQ_HZ)
    sweep_iq = generate_signal(
        "Sweep/Deception Jamming",
        snr_db=12.0,
        config=cfg,
        rng=np.random.default_rng(SEED),
        sweep_bw_hz=2400.0,
        sweep_rate_hz=8.0,
    )
    sweep_tel, _ = estimate_radar_parameters(
        sweep_iq,
        fs=cfg.fs,
        carrier_freq_hz=DEFAULT_CARRIER_FREQ_HZ,
        predicted_class_override="Sweep/Deception Jamming",
    )
    assert sweep_tel.sweep_bandwidth_hz is not None
    assert sweep_tel.sweep_bandwidth_hz > 1000.0
    assert sweep_tel.sweep_rate_hz_per_s is not None
    assert sweep_tel.sweep_rate_hz_per_s > 1000.0

    barrage_iq = generate_signal(
        "Barrage Noise Jamming",
        snr_db=12.0,
        config=cfg,
        rng=np.random.default_rng(SEED),
        bandwidth_fraction=0.78,
    )
    barrage_tel, _ = estimate_radar_parameters(
        barrage_iq,
        fs=cfg.fs,
        carrier_freq_hz=DEFAULT_CARRIER_FREQ_HZ,
        predicted_class_override="Barrage Noise Jamming",
    )
    assert barrage_tel.occupied_bandwidth_hz is not None
    assert 1500.0 <= barrage_tel.occupied_bandwidth_hz <= cfg.fs
    assert barrage_tel.mean_psd_db is not None
    assert np.isfinite(barrage_tel.mean_psd_db)


def test_parameter_estimator_onnx_timing(tmp_path: Path) -> None:
    from src.parameter_estimator import DEFAULT_CARRIER_FREQ_HZ, estimate_radar_parameters

    model = RadarShieldCNN(num_classes=len(CLASS_NAMES))
    model.eval()
    onnx_path = tmp_path / "timing_test.onnx"
    torch.onnx.export(
        model,
        torch.randn(1, 1, TARGET_HEIGHT, TARGET_WIDTH),
        str(onnx_path),
        input_names=["spectrogram"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
    )
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    cfg = SignalConfig(fs=4096.0, duration=0.5, carrier_freq_hz=DEFAULT_CARRIER_FREQ_HZ)
    iq = generate_signal("Fast Aircraft", snr_db=10.0, config=cfg, rng=np.random.default_rng(SEED))
    tel, _ = estimate_radar_parameters(iq, fs=cfg.fs, carrier_freq_hz=DEFAULT_CARRIER_FREQ_HZ, onnx_session=sess)

    assert tel.observation_window_ms == 500.0
    assert tel.stft_compute_ms > 0.0
    assert tel.onnx_inference_ms > 0.0
    assert tel.total_compute_ms >= (tel.stft_compute_ms + tel.onnx_inference_ms) * 0.9
    assert pytest.approx(sum(tel.probabilities.values()), abs=1e-4) == 1.0

