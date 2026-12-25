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
