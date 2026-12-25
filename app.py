"""RadarShield AI — Interactive Defence-Grade Radar Micro-Doppler & EW Telemetry Workbench."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
import streamlit as st
import torch

from src.model import RadarShieldCNN, count_parameters
from src.signal_generator import (
    CLASS_NAMES,
    SEED,
    SignalConfig,
    generate_signal,
    velocity_to_doppler,
)
from src.spectrogram import iq_to_spectrogram_with_axes

BASE_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = BASE_DIR / "outputs"
WEIGHTS_PATH = OUTPUTS_DIR / "radarshield_cnn.pth"
ONNX_PATH = OUTPUTS_DIR / "radarshield_cnn.onnx"
METRICS_PATH = OUTPUTS_DIR / "metrics.json"
BENCHMARK_PATH = OUTPUTS_DIR / "benchmark.json"
CM_PNG_PATH = OUTPUTS_DIR / "confusion_matrix.png"
SNR_PNG_PATH = OUTPUTS_DIR / "accuracy_vs_snr.png"

st.set_page_config(
    page_title="RadarShield AI | EW & Micro-Doppler Telemetry",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background-color: #070B12;
        color: #E2E8F0;
    }
    section[data-testid="stSidebar"] {
        background-color: #0B121E;
        border-right: 1px solid #1E293B;
    }
    .hud-banner {
        background: linear-gradient(90deg, #0D1829 0%, #0A111D 60%, #07131E 100%);
        border: 1px solid #1E3A5F;
        border-left: 4px solid #38BDF8;
        border-radius: 8px;
        padding: 14px 20px;
        margin-bottom: 14px;
    }
    .hud-title {
        font-family: 'Courier New', monospace;
        font-size: 1.45rem;
        font-weight: 700;
        color: #38BDF8;
        letter-spacing: 0.05em;
        margin: 0;
    }
    .hud-subtitle {
        font-size: 0.88rem;
        color: #94A3B8;
        margin: 4px 0 0 0;
    }
    .telemetry-card {
        background-color: #0D1522;
        border: 1px solid #1E293B;
        border-radius: 8px;
        padding: 12px 14px;
        margin-bottom: 10px;
    }
    .telemetry-label {
        font-family: 'Courier New', monospace;
        font-size: 0.72rem;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }
    .telemetry-value {
        font-family: 'Courier New', monospace;
        font-size: 1.25rem;
        font-weight: 700;
        color: #F8FAFC;
        margin-top: 2px;
    }
    .status-match {
        color: #22C55E;
        font-weight: 700;
        font-family: 'Courier New', monospace;
    }
    .status-mismatch {
        color: #EF4444;
        font-weight: 700;
        font-family: 'Courier New', monospace;
    }
    .panel-header {
        font-family: 'Courier New', monospace;
        font-size: 0.9rem;
        font-weight: 700;
        color: #38BDF8;
        letter-spacing: 0.04em;
        border-bottom: 1px solid #1E293B;
        padding-bottom: 4px;
        margin-bottom: 8px;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource
def load_pytorch_model() -> Tuple[Optional[RadarShieldCNN], Optional[str]]:
    if not WEIGHTS_PATH.exists():
        return None, f"Weights file not found at {WEIGHTS_PATH}"
    model = RadarShieldCNN(num_classes=len(CLASS_NAMES))
    ckpt = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, None


@st.cache_resource
def load_onnx_session() -> Tuple[Optional[ort.InferenceSession], Optional[str]]:
    if not ONNX_PATH.exists():
        return None, f"ONNX model not found at {ONNX_PATH}"
    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    return sess, None


def load_json_file(path: Path) -> Optional[Dict]:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return (exps / np.sum(exps)).astype(np.float32)


def _plot_iq_waveform(iq: np.ndarray, fs: float) -> plt.Figure:
    t_ms = (np.arange(len(iq)) / fs) * 1000.0
    # Show first 150 ms (614 samples) for crisp micro-Doppler / chirp envelope visibility
    view_n = min(len(iq), int(0.15 * fs))
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=140)
    fig.patch.set_facecolor("#0A101A")
    ax.set_facecolor("#0F1724")

    ax.plot(t_ms[:view_n], np.real(iq[:view_n]), color="#38BDF8", linewidth=0.9, alpha=0.9, label="I (In-Phase)")
    ax.plot(t_ms[:view_n], np.imag(iq[:view_n]), color="#F472B6", linewidth=0.8, alpha=0.75, label="Q (Quadrature)")
    ax.plot(t_ms[:view_n], np.abs(iq[:view_n]), color="#22C55E", linewidth=1.1, alpha=0.65, linestyle="--", label="|s(t)| Envelope")

    ax.set_xlabel("Time (ms)", color="#94A3B8", fontsize=9)
    ax.set_ylabel("Amplitude (norm)", color="#94A3B8", fontsize=9)
    ax.grid(True, color="#1E293B", linewidth=0.7)
    ax.tick_params(colors="#CBD5E1", labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor("#1E293B")
    leg = ax.legend(loc="upper right", facecolor="#0A101A", edgecolor="#334155", labelcolor="#E2E8F0", fontsize=7.5, ncol=3)
    leg.get_frame().set_alpha(0.88)
    plt.tight_layout()
    return fig


def _plot_spectrogram(db_spec: np.ndarray, freqs_hz: np.ndarray, times_s: np.ndarray) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=140)
    fig.patch.set_facecolor("#0A101A")
    ax.set_facecolor("#0F1724")

    vmin = float(np.percentile(db_spec, 5))
    vmax = float(np.percentile(db_spec, 99.5))
    im = ax.imshow(
        db_spec,
        aspect="auto",
        origin="lower",
        extent=[float(times_s[0]), float(times_s[-1]), float(freqs_hz[0]), float(freqs_hz[-1])],
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
    )
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.ax.yaxis.set_tick_params(color="#CBD5E1", labelsize=7.5)
    plt.setp(cbar.ax.get_yticklabels(), color="#CBD5E1")
    cbar.set_label("Power (dB)", color="#94A3B8", fontsize=8)

    ax.set_xlabel("Time (s)", color="#94A3B8", fontsize=9)
    ax.set_ylabel("Doppler Frequency (Hz)", color="#94A3B8", fontsize=9)
    ax.tick_params(colors="#CBD5E1", labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor("#1E293B")
    plt.tight_layout()
    return fig


def _plot_gradcam_overlay(
    db_spec: np.ndarray,
    heatmap: np.ndarray,
    freqs_hz: np.ndarray,
    times_s: np.ndarray,
    predicted_label: str,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=140)
    fig.patch.set_facecolor("#0A101A")
    ax.set_facecolor("#0F1724")

    extent = [float(times_s[0]), float(times_s[-1]), float(freqs_hz[0]), float(freqs_hz[-1])]
    vmin = float(np.percentile(db_spec, 5))
    vmax = float(np.percentile(db_spec, 99.5))
    ax.imshow(
        db_spec,
        aspect="auto",
        origin="lower",
        extent=extent,
        cmap="gray",
        vmin=vmin,
        vmax=vmax,
    )
    im = ax.imshow(
        heatmap,
        aspect="auto",
        origin="lower",
        extent=extent,
        cmap="turbo",
        alpha=0.58,
        vmin=0.0,
        vmax=1.0,
    )
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.ax.yaxis.set_tick_params(color="#CBD5E1", labelsize=7.5)
    plt.setp(cbar.ax.get_yticklabels(), color="#CBD5E1")
    cbar.set_label(f"Grad-CAM ({predicted_label})", color="#94A3B8", fontsize=8)

    ax.set_xlabel("Time (s)", color="#94A3B8", fontsize=9)
    ax.set_ylabel("Doppler Frequency (Hz)", color="#94A3B8", fontsize=9)
    ax.tick_params(colors="#CBD5E1", labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor("#1E293B")
    plt.tight_layout()
    return fig


def _plot_confidence_bars(probs: np.ndarray, pred_idx: int, true_idx: int) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.4, 3.1), dpi=140)
    fig.patch.set_facecolor("#0A101A")
    ax.set_facecolor("#0F1724")

    short_names = ["Drone", "Fast Aircraft", "Barrage Jamming", "Sweep Jamming"]
    y_pos = np.arange(len(short_names))
    colors = []
    for i in range(len(short_names)):
        if i == pred_idx and i == true_idx:
            colors.append("#22C55E")
        elif i == pred_idx:
            colors.append("#F59E0B")
        else:
            colors.append("#334155")

    bars = ax.barh(y_pos, probs * 100.0, color=colors, edgecolor="#475569", height=0.58)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(short_names, color="#E2E8F0", fontsize=9.5, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0.0, 112.0)
    ax.set_xlabel("Softmax Confidence (%)", color="#94A3B8", fontsize=9)
    ax.grid(True, axis="x", color="#1E293B", linewidth=0.7)
    ax.tick_params(colors="#CBD5E1", labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_edgecolor("#1E293B")

    for bar, p in zip(bars, probs):
        ax.text(
            min(p * 100.0 + 1.8, 102.0),
            bar.get_y() + bar.get_height() / 2.0,
            f"{p * 100.0:.2f}%",
            va="center",
            ha="left",
            color="#F8FAFC",
            fontsize=8.8,
            fontweight="bold",
        )

    plt.tight_layout()
    return fig


def run_live_inference(
    target_class: str,
    snr_db: float,
    velocity_mps: float,
    rotor_rate_hz: float,
    sweep_bw_hz: float,
    sweep_rate_hz: float,
    barrage_bw_frac: float,
    engine_choice: str,
    run_counter: int,
) -> Dict:
    cfg = SignalConfig(fs=4096.0, duration=0.5, carrier_freq_hz=2.4e9, seed=SEED)
    rng = np.random.default_rng(SEED + run_counter * 97)

    doppler_hz = velocity_to_doppler(velocity_mps, cfg.carrier_freq_hz)
    iq, meta = generate_signal(
        target_class=target_class,
        snr_db=snr_db,
        config=cfg,
        rng=rng,
        doppler_hz=doppler_hz if target_class in ("Drone", "Fast Aircraft") else None,
        rotor_rate_hz=rotor_rate_hz if target_class == "Drone" else None,
        bandwidth_fraction=barrage_bw_frac if target_class == "Barrage Noise Jamming" else None,
        sweep_bw_hz=sweep_bw_hz if target_class == "Sweep/Deception Jamming" else None,
        sweep_rate_hz=sweep_rate_hz if target_class == "Sweep/Deception Jamming" else None,
        return_meta=True,
    )

    norm_tensor, db_spec, freqs_hz, times_s = iq_to_spectrogram_with_axes(iq, fs=cfg.fs)
    input_np = norm_tensor[np.newaxis, :, :, :].astype(np.float32)

    pt_model, pt_err = load_pytorch_model()
    ort_sess, ort_err = load_onnx_session()

    if pt_model is None:
        raise RuntimeError(pt_err or "PyTorch model unavailable")

    # Measure inference latency on selected engine
    if engine_choice == "ONNX Runtime (CPU)" and ort_sess is not None:
        t0 = time.perf_counter()
        logits = ort_sess.run(["logits"], {"spectrogram": input_np})[0][0]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        probs = _softmax(logits)
        # Use PyTorch hooks for Grad-CAM visual explanation
        heatmap, _, _ = pt_model.compute_gradcam(torch.from_numpy(input_np))
    else:
        t0 = time.perf_counter()
        with torch.no_grad():
            logits_t = pt_model(torch.from_numpy(input_np))
        latency_ms = (time.perf_counter() - t0) * 1000.0
        logits = logits_t[0].numpy()
        probs = _softmax(logits)
        heatmap, _, _ = pt_model.compute_gradcam(torch.from_numpy(input_np))

    pred_idx = int(np.argmax(probs))
    true_idx = CLASS_NAMES.index(target_class)

    return {
        "iq": iq,
        "fs": cfg.fs,
        "meta": meta,
        "db_spec": db_spec,
        "freqs_hz": freqs_hz,
        "times_s": times_s,
        "heatmap": heatmap,
        "probs": probs,
        "pred_idx": pred_idx,
        "true_idx": true_idx,
        "pred_label": CLASS_NAMES[pred_idx],
        "true_label": target_class,
        "confidence": float(probs[pred_idx]),
        "latency_ms": float(latency_ms),
        "engine": engine_choice if ort_sess is not None else "PyTorch (CPU)",
        "snr_db": float(snr_db),
    }


def main() -> None:
    st.markdown(
        """
        <div class="hud-banner">
            <div class="hud-title">RADARSHIELD AI // MICRO-DOPPLER &amp; EW THREAT TELEMETRY</div>
            <div class="hud-subtitle">
                100% Python Synthetic I/Q Radar Receiver &bull; STFT Time-Frequency CNN &bull; Grad-CAM XAI &bull; ONNX Edge Inference
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("### 🎛️ Signal & EW Controls")
        target_class = st.selectbox(
            "Threat Class",
            options=list(CLASS_NAMES),
            index=0,
        )
        snr_db = st.slider(
            "Signal-to-Noise Ratio (SNR, dB)",
            min_value=-10,
            max_value=20,
            value=10,
            step=1,
        )

        st.markdown("#### Kinematics / Waveform Parameters")
        if target_class == "Drone":
            velocity_mps = st.slider("Radial Velocity (m/s)", min_value=2.0, max_value=32.0, value=14.0, step=1.0)
            rotor_rate_hz = st.slider("Rotor Spin Rate (Hz)", min_value=18.0, max_value=60.0, value=36.0, step=1.0)
            sweep_bw_hz, sweep_rate_hz, barrage_bw_frac = 2400.0, 8.0, 0.78
            st.caption(f"Base Doppler Shift: `{velocity_to_doppler(velocity_mps):.1f} Hz` @ 2.4 GHz")
        elif target_class == "Fast Aircraft":
            velocity_mps = st.slider("Radial Velocity (m/s)", min_value=45.0, max_value=115.0, value=78.0, step=1.0)
            rotor_rate_hz, sweep_bw_hz, sweep_rate_hz, barrage_bw_frac = 35.0, 2400.0, 8.0, 0.78
            st.caption(f"Base Doppler Shift: `{velocity_to_doppler(velocity_mps):.1f} Hz` @ 2.4 GHz")
        elif target_class == "Barrage Noise Jamming":
            barrage_bw_frac = st.slider("Jamming Bandwidth Fraction", min_value=0.45, max_value=0.95, value=0.78, step=0.05)
            velocity_mps, rotor_rate_hz, sweep_bw_hz, sweep_rate_hz = 15.0, 35.0, 2400.0, 8.0
            st.caption(f"Occupied BW: `{barrage_bw_frac * 4096.0:.0f} Hz`")
        else:
            sweep_bw_hz = st.slider("Sweep Bandwidth (Hz)", min_value=800.0, max_value=3600.0, value=2600.0, step=100.0)
            sweep_rate_hz = st.slider("Sweep Repetition Rate (Hz)", min_value=3.0, max_value=16.0, value=8.0, step=1.0)
            velocity_mps, rotor_rate_hz, barrage_bw_frac = 15.0, 35.0, 0.78

        engine_choice = st.radio(
            "Inference Runtime",
            options=["ONNX Runtime (CPU)", "PyTorch (CPU)"],
            index=0,
        )

        if "run_counter" not in st.session_state:
            st.session_state.run_counter = 0

        generate_clicked = st.button(
            "⚡ Generate & Classify Signal",
            type="primary",
            use_container_width=True,
        )

    if generate_clicked or "last_result" not in st.session_state:
        if generate_clicked:
            st.session_state.run_counter += 1
        try:
            st.session_state.last_result = run_live_inference(
                target_class=target_class,
                snr_db=float(snr_db),
                velocity_mps=float(velocity_mps),
                rotor_rate_hz=float(rotor_rate_hz),
                sweep_bw_hz=float(sweep_bw_hz),
                sweep_rate_hz=float(sweep_rate_hz),
                barrage_bw_frac=float(barrage_bw_frac),
                engine_choice=engine_choice,
                run_counter=st.session_state.run_counter,
            )
        except Exception as exc:
            st.error(f"Inference error: {exc}. Run `python -m src.train` and `python -m src.benchmark_latency` first.")
            return

    res = st.session_state.last_result

    tab1, tab2 = st.tabs(
        ["📡 Live Radar Testing Workbench", "📊 Model Performance & Benchmarks"]
    )

    with tab1:
        # Top telemetry readout bar
        k1, k2, k3, k4 = st.columns(4)
        match = res["pred_idx"] == res["true_idx"]
        status_html = (
            '<span class="status-match">LOCKED / MATCH</span>'
            if match
            else '<span class="status-mismatch">MISMATCH</span>'
        )
        with k1:
            st.markdown(
                f"""
                <div class="telemetry-card">
                    <div class="telemetry-label">Predicted Threat</div>
                    <div class="telemetry-value">{res['pred_label']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with k2:
            st.markdown(
                f"""
                <div class="telemetry-card">
                    <div class="telemetry-label">Ground Truth &amp; Status</div>
                    <div class="telemetry-value" style="font-size:1.05rem;">{res['true_label']} &bull; {status_html}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with k3:
            st.markdown(
                f"""
                <div class="telemetry-card">
                    <div class="telemetry-label">Classifier Confidence</div>
                    <div class="telemetry-value" style="color:#38BDF8;">{res['confidence'] * 100:.2f}%</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with k4:
            st.markdown(
                f"""
                <div class="telemetry-card">
                    <div class="telemetry-label">Inference Latency ({res['engine'].split()[0]})</div>
                    <div class="telemetry-value" style="color:#22C55E;">{res['latency_ms']:.3f} ms</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # 4-panel workbench grid
        row1_col1, row1_col2 = st.columns(2)
        with row1_col1:
            st.markdown('<div class="panel-header">1. TIME-DOMAIN I/Q WAVEFORM (FIRST 150 MS)</div>', unsafe_allow_html=True)
            fig_iq = _plot_iq_waveform(res["iq"], res["fs"])
            st.pyplot(fig_iq, use_container_width=True)
            plt.close(fig_iq)

        with row1_col2:
            st.markdown('<div class="panel-header">2. STFT LOG-MAGNITUDE SPECTROGRAM (4096 HZ)</div>', unsafe_allow_html=True)
            fig_spec = _plot_spectrogram(res["db_spec"], res["freqs_hz"], res["times_s"])
            st.pyplot(fig_spec, use_container_width=True)
            plt.close(fig_spec)

        row2_col1, row2_col2 = st.columns(2)
        with row2_col1:
            st.markdown('<div class="panel-header">3. GRAD-CAM ATTENTION OVERLAY (FINAL CONV LAYER)</div>', unsafe_allow_html=True)
            fig_cam = _plot_gradcam_overlay(
                res["db_spec"],
                res["heatmap"],
                res["freqs_hz"],
                res["times_s"],
                res["pred_label"],
            )
            st.pyplot(fig_cam, use_container_width=True)
            plt.close(fig_cam)

        with row2_col2:
            st.markdown('<div class="panel-header">4. CLASS CONFIDENCE &amp; TELEMETRY READOUT</div>', unsafe_allow_html=True)
            fig_conf = _plot_confidence_bars(res["probs"], res["pred_idx"], res["true_idx"])
            st.pyplot(fig_conf, use_container_width=True)
            plt.close(fig_conf)
            st.caption(
                f"Active SNR: `{res['snr_db']:+.1f} dB` | "
                f"Frame Length: `{len(res['iq'])} IQ samples ({len(res['iq'])/res['fs']*1000:.0f} ms)` | "
                f"Engine: `{res['engine']}`"
            )

    with tab2:
        metrics = load_json_file(METRICS_PATH)
        bench = load_json_file(BENCHMARK_PATH)

        if metrics is None or bench is None:
            st.warning("Training metrics or ONNX benchmark JSONs not found in `outputs/`. Run `train.py` and `benchmark_latency.py`.")
            return

        test_m = metrics["test_metrics"]
        onnx_lat = bench["onnx_cpu_latency_ms"]

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Overall Test Accuracy", f"{test_m['overall_accuracy'] * 100:.2f}%")
        m2.metric("Accuracy (SNR >= 0 dB)", f"{test_m['accuracy_snr_ge_0db'] * 100:.2f}%")
        m3.metric("CNN Parameters", f"{bench['parameter_count']:,}")
        m4.metric("ONNX Size", f"{bench['onnx_file_size_mb']:.3f} MB")
        m5.metric("Avg ONNX Latency", f"{onnx_lat['mean']:.3f} ms", f"{onnx_lat['throughput_fps']:.0f} FPS")

        st.markdown("---")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown('<div class="panel-header">CONFUSION MATRIX (HELD-OUT TEST SET)</div>', unsafe_allow_html=True)
            if CM_PNG_PATH.exists():
                st.image(str(CM_PNG_PATH), use_container_width=True)
        with c2:
            st.markdown('<div class="panel-header">CLASSIFICATION ACCURACY VS. SNR</div>', unsafe_allow_html=True)
            if SNR_PNG_PATH.exists():
                st.image(str(SNR_PNG_PATH), use_container_width=True)

        st.markdown("---")
        t1, t2 = st.columns([1.3, 1.0])
        with t1:
            st.markdown('<div class="panel-header">PER-CLASS PRECISION, RECALL &amp; F1-SCORE</div>', unsafe_allow_html=True)
            rows = []
            for cls_name, vals in test_m["per_class"].items():
                rows.append(
                    {
                        "Threat Class": cls_name,
                        "Precision": f"{vals['precision'] * 100:.2f}%",
                        "Recall": f"{vals['recall'] * 100:.2f}%",
                        "F1-Score": f"{vals['f1_score'] * 100:.2f}%",
                        "Support": vals["support"],
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        with t2:
            st.markdown('<div class="panel-header">ONNX EDGE-DEPLOYMENT BENCHMARK (200 RUNS)</div>', unsafe_allow_html=True)
            bench_rows = [
                {"Metric": "ONNX Runtime Mean Latency", "Value": f"{onnx_lat['mean']:.4f} ms"},
                {"Metric": "ONNX Runtime Median (P50)", "Value": f"{onnx_lat['median_p50']:.4f} ms"},
                {"Metric": "ONNX Runtime P95 / P99", "Value": f"{onnx_lat['p95']:.4f} / {onnx_lat['p99']:.4f} ms"},
                {"Metric": "ONNX Runtime Throughput", "Value": f"{onnx_lat['throughput_fps']:.1f} FPS"},
                {"Metric": "PyTorch CPU Mean Latency", "Value": f"{bench['pytorch_cpu_latency_ms']['mean']:.4f} ms"},
                {"Metric": "PyTorch vs ONNX Max Diff", "Value": f"{bench['max_abs_diff']:.2e}"},
            ]
            st.dataframe(pd.DataFrame(bench_rows), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
