"""ONNX export, numerical parity verification, and single-frame edge latency benchmark."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import onnx
import onnxruntime as ort
import torch

from src.model import RadarShieldCNN, count_parameters
from src.signal_generator import CLASS_NAMES, SEED
from src.spectrogram import TARGET_HEIGHT, TARGET_WIDTH

OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def benchmark_onnx_deployment(
    weights_path: Path = OUTPUTS_DIR / "radarshield_cnn.pth",
    onnx_path: Path = OUTPUTS_DIR / "radarshield_cnn.onnx",
    benchmark_json_path: Path = OUTPUTS_DIR / "benchmark.json",
    num_warmup: int = 25,
    num_runs: int = 200,
) -> Dict[str, object]:
    """Export trained RadarShieldCNN to ONNX, verify parity, and benchmark latency."""
    if not weights_path.exists():
        raise FileNotFoundError(f"Trained weights not found at {weights_path}. Run src/train.py first.")

    device = torch.device("cpu")
    model = RadarShieldCNN(num_classes=len(CLASS_NAMES)).to(device)
    ckpt = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    param_count = count_parameters(model)
    dummy_input = torch.randn(1, 1, TARGET_HEIGHT, TARGET_WIDTH, device=device)

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        input_names=["spectrogram"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
    )

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    ort_session = ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )

    # Verify numerical parity between PyTorch and ONNX Runtime over 16 random frames
    rng = np.random.default_rng(SEED)
    max_abs_diff = 0.0
    for _ in range(16):
        sample = rng.standard_normal((1, 1, TARGET_HEIGHT, TARGET_WIDTH)).astype(np.float32)
        with torch.no_grad():
            pt_logits = model(torch.from_numpy(sample)).numpy()
        ort_logits = ort_session.run(["logits"], {"spectrogram": sample})[0]
        diff = float(np.max(np.abs(pt_logits - ort_logits)))
        max_abs_diff = max(max_abs_diff, diff)

    parity_ok = max_abs_diff < 1e-4
    if not parity_ok:
        raise AssertionError(f"ONNX parity check failed: max_abs_diff={max_abs_diff:.6e}")

    # Benchmark ONNX Runtime single-frame inference latency
    bench_input = rng.standard_normal((1, 1, TARGET_HEIGHT, TARGET_WIDTH)).astype(np.float32)
    for _ in range(num_warmup):
        ort_session.run(["logits"], {"spectrogram": bench_input})

    ort_latencies_ms = []
    for _ in range(num_runs):
        t0 = time.perf_counter()
        ort_session.run(["logits"], {"spectrogram": bench_input})
        ort_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    # Benchmark PyTorch CPU single-frame inference latency for comparison
    pt_tensor = torch.from_numpy(bench_input)
    with torch.no_grad():
        for _ in range(num_warmup):
            model(pt_tensor)
        pt_latencies_ms = []
        for _ in range(num_runs):
            t0 = time.perf_counter()
            model(pt_tensor)
            pt_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    ort_arr = np.array(ort_latencies_ms, dtype=np.float64)
    pt_arr = np.array(pt_latencies_ms, dtype=np.float64)

    pth_size_mb = weights_path.stat().st_size / (1024.0 * 1024.0)
    onnx_size_mb = onnx_path.stat().st_size / (1024.0 * 1024.0)

    results = {
        "model_architecture": "RadarShieldCNN",
        "parameter_count": int(param_count),
        "pth_file_size_mb": round(pth_size_mb, 4),
        "onnx_file_size_mb": round(onnx_size_mb, 4),
        "onnx_opset_version": 17,
        "parity_verified": parity_ok,
        "max_abs_diff": float(f"{max_abs_diff:.3e}"),
        "num_warmup": num_warmup,
        "num_runs": num_runs,
        "onnx_cpu_latency_ms": {
            "mean": round(float(np.mean(ort_arr)), 4),
            "median_p50": round(float(np.percentile(ort_arr, 50)), 4),
            "p95": round(float(np.percentile(ort_arr, 95)), 4),
            "p99": round(float(np.percentile(ort_arr, 99)), 4),
            "min": round(float(np.min(ort_arr)), 4),
            "max": round(float(np.max(ort_arr)), 4),
            "throughput_fps": round(float(1000.0 / np.mean(ort_arr)), 2),
        },
        "pytorch_cpu_latency_ms": {
            "mean": round(float(np.mean(pt_arr)), 4),
            "median_p50": round(float(np.percentile(pt_arr, 50)), 4),
            "p95": round(float(np.percentile(pt_arr, 95)), 4),
            "throughput_fps": round(float(1000.0 / np.mean(pt_arr)), 2),
        },
    }

    with open(benchmark_json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(
        f"[RadarShield] ONNX Export OK ({onnx_size_mb:.3f} MB) | "
        f"Params: {param_count:,} | "
        f"Max Diff: {max_abs_diff:.2e} | "
        f"Avg ONNX Latency: {results['onnx_cpu_latency_ms']['mean']:.3f} ms "
        f"({results['onnx_cpu_latency_ms']['throughput_fps']:.1f} FPS)"
    )
    return results


if __name__ == "__main__":
    benchmark_onnx_deployment()
