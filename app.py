"""RadarShield AI v2.0 — Virtual Live Radar Console & EW Telemetry Workbench."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
from matplotlib.patches import Wedge
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
import streamlit as st
import torch

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.model import RadarShieldCNN
from src.parameter_estimator import (
    RADAR_BANDS,
    RadarTelemetry,
    estimate_radar_parameters,
)
from src.signal_generator import (
    CLASS_NAMES,
    SEED,
    SignalConfig,
    generate_signal,
    velocity_to_doppler,
)

OUTPUTS_DIR = BASE_DIR / "outputs"
WEIGHTS_PATH = OUTPUTS_DIR / "radarshield_cnn.pth"
ONNX_PATH = OUTPUTS_DIR / "radarshield_cnn.onnx"
METRICS_PATH = OUTPUTS_DIR / "metrics.json"
BENCHMARK_PATH = OUTPUTS_DIR / "benchmark.json"
CM_PNG_PATH = OUTPUTS_DIR / "confusion_matrix.png"
SNR_PNG_PATH = OUTPUTS_DIR / "accuracy_vs_snr.png"

st.set_page_config(
    page_title="RadarShield AI v2.0 | Live Radar & EW Console",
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
        margin-bottom: 12px;
    }
    .hud-title {
        font-family: 'Courier New', monospace;
        font-size: 1.42rem;
        font-weight: 700;
        color: #38BDF8;
        letter-spacing: 0.05em;
        margin: 0;
    }
    .hud-subtitle {
        font-size: 0.86rem;
        color: #94A3B8;
        margin: 4px 0 0 0;
    }
    .telemetry-card {
        background-color: #0D1522;
        border: 1px solid #1E293B;
        border-top: 2px solid #1E3A5F;
        border-radius: 8px;
        padding: 12px 14px;
        margin-bottom: 10px;
        min-height: 92px;
    }
    .telemetry-label {
        font-family: 'Courier New', monospace;
        font-size: 0.70rem;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }
    .telemetry-value {
        font-family: 'Courier New', monospace;
        font-size: 1.15rem;
        font-weight: 700;
        color: #F8FAFC;
        margin-top: 4px;
    }
    .telemetry-sub {
        font-family: 'Courier New', monospace;
        font-size: 0.76rem;
        color: #94A3B8;
        margin-top: 4px;
    }
    .status-match {
        color: #22C55E;
        font-weight: 700;
    }
    .status-mismatch {
        color: #EF4444;
        font-weight: 700;
    }
    .panel-header {
        font-family: 'Courier New', monospace;
        font-size: 0.85rem;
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
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(
        str(ONNX_PATH),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )
    return sess, None


def load_json_file(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _plot_ppi_scope(
    telemetry: RadarTelemetry,
    azimuth_deg: float,
    range_m: float,
    sweep_deg: float,
) -> plt.Figure:
    """Render dark radar-green/cyan Plan Position Indicator (PPI) scope."""
    fig = plt.figure(figsize=(5.6, 4.6), dpi=140)
    fig.patch.set_facecolor("#0A101A")
    ax = fig.add_subplot(111, projection="polar")
    ax.set_facecolor("#061311")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)

    max_range = 1000.0
    ax.set_ylim(0, max_range)
    ax.set_yticks([250, 500, 750, 1000])
    ax.set_yticklabels(["250m", "500m", "750m", "1km"], color="#10B981", fontsize=7.5)
    ax.set_rlabel_position(22.5)
    ax.set_thetagrids(
        [0, 45, 90, 135, 180, 225, 270, 315],
        labels=["000° N", "045°", "090° E", "135°", "180° S", "225°", "270° W", "315°"],
        color="#34D399",
        fontsize=8,
    )
    ax.grid(color="#0F3D32", linestyle="-", linewidth=0.8, alpha=0.85)
    for spine in ax.spines.values():
        spine.set_edgecolor("#10B981")
        spine.set_linewidth(1.2)

    # Simulated rotating radar phosphor sweep trail
    sweep_rad = np.deg2rad(sweep_deg)
    for k in range(12):
        trail_start = sweep_rad - np.deg2rad(k * 3.0)
        trail_end = sweep_rad - np.deg2rad((k + 1) * 3.0)
        alpha = max(0.02, 0.22 * (1.0 - k / 12.0))
        theta_fill = np.linspace(trail_end, trail_start, 10)
        ax.fill_between(theta_fill, 0, max_range, color="#10B981", alpha=alpha)
    ax.plot([sweep_rad, sweep_rad], [0, max_range], color="#34D399", linewidth=1.8, alpha=0.95)

    az_rad = np.deg2rad(azimuth_deg)
    pred = telemetry.predicted_class

    if pred in ("Drone", "Fast Aircraft"):
        blip_color = "#38BDF8" if pred == "Drone" else "#22C55E"
        ax.scatter([az_rad], [range_m], s=140, color=blip_color, edgecolors="#F8FAFC", linewidths=1.3, zorder=6)
        ax.scatter([az_rad], [range_m], s=320, facecolors="none", edgecolors=blip_color, linewidths=1.2, alpha=0.7, zorder=5)

        # Draw radial velocity vector arrow (inward for Approaching, outward for Receding)
        vec_len = 160.0 if pred == "Drone" else 240.0
        if telemetry.direction == "Approaching":
            r_end = max(80.0, range_m - vec_len)
        elif telemetry.direction == "Receding":
            r_end = min(max_range - 40.0, range_m + vec_len)
        else:
            r_end = range_m

        if abs(r_end - range_m) > 5.0:
            ax.annotate(
                "",
                xy=(az_rad, r_end),
                xytext=(az_rad, range_m),
                arrowprops=dict(arrowstyle="->", color="#FACC15", lw=2.0),
                zorder=7,
            )

        tag = f"{pred.upper()}\n{telemetry.radial_speed_kmh:.0f} km/h ({telemetry.direction[:3].upper()})"
        label_r = min(max_range - 90.0, range_m + 115.0)
        ax.text(
            az_rad,
            label_r,
            tag,
            color="#F8FAFC",
            fontsize=7.8,
            fontweight="bold",
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#08141E", edgecolor=blip_color, alpha=0.88),
            zorder=8,
        )
    else:
        # Red/Amber jammed sector cone for Barrage or Sweep/Deception Jamming
        is_barrage = pred == "Barrage Noise Jamming"
        jam_color = "#EF4444" if is_barrage else "#F59E0B"
        half_width_deg = 24.0 if is_barrage else 12.0
        theta_cone = np.linspace(
            np.deg2rad(azimuth_deg - half_width_deg),
            np.deg2rad(azimuth_deg + half_width_deg),
            32,
        )
        ax.fill_between(theta_cone, 0, max_range, color=jam_color, alpha=0.28, zorder=4)
        ax.plot([theta_cone[0], theta_cone[0]], [0, max_range], color=jam_color, linestyle="--", linewidth=1.2, zorder=5)
        ax.plot([theta_cone[-1], theta_cone[-1]], [0, max_range], color=jam_color, linestyle="--", linewidth=1.2, zorder=5)
        # Jamming strobe dashed radial line
        ax.plot([az_rad, az_rad], [0, max_range], color=jam_color, linestyle=":", linewidth=2.0, zorder=6)

        tag = "BARRAGE JAM SECTOR" if is_barrage else "SWEEP/DECEPTION STROBE"
        ax.text(
            az_rad,
            640.0,
            f"{tag}\nAZ {azimuth_deg:.0f}°",
            color="#FEF2F2",
            fontsize=7.8,
            fontweight="bold",
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#2A0B0E", edgecolor=jam_color, alpha=0.90),
            zorder=8,
        )

    ax.set_title(
        f"PPI SCOPE // SWEEP {sweep_deg:.0f}° // {telemetry.carrier_freq_hz/1e9:.3f} GHz",
        color="#34D399",
        fontsize=9.5,
        fontweight="bold",
        pad=12,
    )
    plt.tight_layout()
    return fig


def _plot_iq_waveform(iq: np.ndarray, fs: float) -> plt.Figure:
    t_ms = (np.arange(len(iq)) / fs) * 1000.0
    view_n = min(len(iq), int(0.15 * fs))
    fig, ax = plt.subplots(figsize=(5.6, 3.2), dpi=135)
    fig.patch.set_facecolor("#0A101A")
    ax.set_facecolor("#0F1724")

    ax.plot(t_ms[:view_n], np.real(iq[:view_n]), color="#38BDF8", linewidth=0.9, alpha=0.9, label="I")
    ax.plot(t_ms[:view_n], np.imag(iq[:view_n]), color="#F472B6", linewidth=0.8, alpha=0.75, label="Q")
    ax.plot(t_ms[:view_n], np.abs(iq[:view_n]), color="#22C55E", linewidth=1.0, alpha=0.65, linestyle="--", label="|s(t)|")

    ax.set_xlabel("Time (ms)", color="#94A3B8", fontsize=8.5)
    ax.set_ylabel("Amplitude", color="#94A3B8", fontsize=8.5)
    ax.grid(True, color="#1E293B", linewidth=0.7)
    ax.tick_params(colors="#CBD5E1", labelsize=7.5)
    for spine in ax.spines.values():
        spine.set_edgecolor("#1E293B")
    leg = ax.legend(loc="upper right", facecolor="#0A101A", edgecolor="#334155", labelcolor="#E2E8F0", fontsize=7.5, ncol=3)
    leg.get_frame().set_alpha(0.88)
    plt.tight_layout()
    return fig


def _plot_spectrogram(db_spec: np.ndarray, freqs_hz: np.ndarray, times_s: np.ndarray) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5.6, 3.2), dpi=135)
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
    cbar.ax.yaxis.set_tick_params(color="#CBD5E1", labelsize=7)
    plt.setp(cbar.ax.get_yticklabels(), color="#CBD5E1")
    cbar.set_label("dB", color="#94A3B8", fontsize=8)

    ax.set_xlabel("Time (s)", color="#94A3B8", fontsize=8.5)
    ax.set_ylabel("Doppler (Hz)", color="#94A3B8", fontsize=8.5)
    ax.tick_params(colors="#CBD5E1", labelsize=7.5)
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
    fig, ax = plt.subplots(figsize=(5.6, 3.2), dpi=135)
    fig.patch.set_facecolor("#0A101A")
    ax.set_facecolor("#0F1724")

    extent = [float(times_s[0]), float(times_s[-1]), float(freqs_hz[0]), float(freqs_hz[-1])]
    vmin = float(np.percentile(db_spec, 5))
    vmax = float(np.percentile(db_spec, 99.5))
    ax.imshow(db_spec, aspect="auto", origin="lower", extent=extent, cmap="gray", vmin=vmin, vmax=vmax)
    im = ax.imshow(heatmap, aspect="auto", origin="lower", extent=extent, cmap="turbo", alpha=0.58, vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.ax.yaxis.set_tick_params(color="#CBD5E1", labelsize=7)
    plt.setp(cbar.ax.get_yticklabels(), color="#CBD5E1")
    cbar.set_label(f"XAI ({predicted_label.split()[0]})", color="#94A3B8", fontsize=7.5)

    ax.set_xlabel("Time (s)", color="#94A3B8", fontsize=8.5)
    ax.set_ylabel("Doppler (Hz)", color="#94A3B8", fontsize=8.5)
    ax.tick_params(colors="#CBD5E1", labelsize=7.5)
    for spine in ax.spines.values():
        spine.set_edgecolor("#1E293B")
    plt.tight_layout()
    return fig


def _plot_confidence_bars(probs: np.ndarray, pred_idx: int, true_idx: int) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.0, 3.1), dpi=140)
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

    bars = ax.barh(y_pos, probs * 100.0, color=colors, edgecolor="#475569", height=0.56)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(short_names, color="#E2E8F0", fontsize=9.2, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0.0, 113.0)
    ax.set_xlabel("ONNX Softmax Confidence (%)", color="#94A3B8", fontsize=8.8)
    ax.grid(True, axis="x", color="#1E293B", linewidth=0.7)
    ax.tick_params(colors="#CBD5E1", labelsize=8.2)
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
            fontsize=8.6,
            fontweight="bold",
        )

    plt.tight_layout()
    return fig


def run_live_frame(
    target_class: str,
    snr_db: float,
    carrier_freq_hz: float,
    doppler_hz: Optional[float],
    rotor_rate_hz: Optional[float],
    sweep_bw_hz: Optional[float],
    sweep_rate_hz: Optional[float],
    barrage_bw_frac: Optional[float],
    run_counter: int,
    azimuth_deg: Optional[float] = None,
    range_m: Optional[float] = None,
    sweep_deg: Optional[float] = None,
) -> Dict[str, Any]:
    """Generate a synthetic IQ frame, classify with ONNX Runtime, compute Grad-CAM with PyTorch, and estimate physics parameters."""
    cfg = SignalConfig(fs=4096.0, duration=0.5, carrier_freq_hz=carrier_freq_hz, seed=SEED)
    rng = np.random.default_rng(SEED + run_counter * 131)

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

    ort_sess, ort_err = load_onnx_session()
    pt_model, pt_err = load_pytorch_model()
    if ort_sess is None:
        raise RuntimeError(ort_err or "ONNX Runtime session unavailable")
    if pt_model is None:
        raise RuntimeError(pt_err or "PyTorch model unavailable for Grad-CAM")

    # Run ONNX classification + STFT + physical DSP parameter estimation + timing
    telemetry, (norm_tensor, db_spec, freqs_hz, times_s) = estimate_radar_parameters(
        iq_signal=iq,
        fs=cfg.fs,
        carrier_freq_hz=carrier_freq_hz,
        onnx_session=ort_sess,
    )

    # Use PyTorch ONLY for Grad-CAM visual attention overlay
    input_np = norm_tensor[np.newaxis, :, :, :].astype(np.float32)
    heatmap, _, _ = pt_model.compute_gradcam(torch.from_numpy(input_np))

    probs = np.array([telemetry.probabilities[name] for name in CLASS_NAMES], dtype=np.float32)
    pred_idx = CLASS_NAMES.index(telemetry.predicted_class)
    true_idx = CLASS_NAMES.index(target_class)

    az = azimuth_deg if azimuth_deg is not None else float((42.0 + run_counter * 53.0) % 360.0)
    rng_m = range_m if range_m is not None else float(360.0 + ((run_counter * 137) % 520))
    swp = sweep_deg if sweep_deg is not None else float((az + 12.0) % 360.0)

    return {
        "iq": iq,
        "fs": cfg.fs,
        "meta": meta,
        "telemetry": telemetry,
        "db_spec": db_spec,
        "freqs_hz": freqs_hz,
        "times_s": times_s,
        "heatmap": heatmap,
        "probs": probs,
        "pred_idx": pred_idx,
        "true_idx": true_idx,
        "true_label": target_class,
        "snr_db": float(snr_db),
        "azimuth_deg": az,
        "range_m": rng_m,
        "sweep_deg": swp,
    }


def _render_tab1_console(res: Dict[str, Any], scan_history: Optional[List[Dict[str, Any]]] = None) -> None:
    tel: RadarTelemetry = res["telemetry"]
    match = res["pred_idx"] == res["true_idx"]
    status_html = (
        '<span class="status-match">LOCKED / MATCH</span>'
        if match
        else '<span class="status-mismatch">MISMATCH</span>'
    )

    # Top-row Live Telemetry Metric Cards
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f"""
            <div class="telemetry-card">
                <div class="telemetry-label">1. Predicted Threat &amp; Confidence</div>
                <div class="telemetry-value">{tel.predicted_class} ({tel.confidence * 100:.2f}%)</div>
                <div class="telemetry-sub">Truth: {res['true_label']} &bull; {status_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        dir_color = "#38BDF8" if tel.direction == "Approaching" else ("#F59E0B" if tel.direction == "Receding" else "#94A3B8")
        st.markdown(
            f"""
            <div class="telemetry-card">
                <div class="telemetry-label">2. Radial Speed &amp; Vector</div>
                <div class="telemetry-value" style="color:{dir_color};">{tel.radial_speed_kmh:.1f} km/h &bull; {tel.direction}</div>
                <div class="telemetry-sub">Peak Doppler: {tel.peak_doppler_hz:+.1f} Hz ({tel.radial_velocity_mps:+.2f} m/s)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""
            <div class="telemetry-card">
                <div class="telemetry-label">3. {tel.primary_metric_label}</div>
                <div class="telemetry-value" style="color:#E2E8F0;font-size:1.05rem;">{tel.primary_metric_value}</div>
                <div class="telemetry-sub">SNR: {res['snr_db']:+.1f} dB &bull; Band: {tel.carrier_freq_hz/1e9:.3f} GHz</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f"""
            <div class="telemetry-card">
                <div class="telemetry-label">4. ONNX Latency &amp; Frame Window</div>
                <div class="telemetry-value" style="color:#22C55E;">{tel.onnx_inference_ms:.3f} ms &bull; {tel.observation_window_ms:.0f} ms</div>
                <div class="telemetry-sub">STFT: {tel.stft_compute_ms:.2f} ms | Total: {tel.total_compute_ms:.2f} ms</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Row 1: Virtual Radar PPI Scope + Class Confidence & Timing Breakdown
    r1_c1, r1_c2 = st.columns([1.0, 1.1])
    with r1_c1:
        st.markdown('<div class="panel-header">VIRTUAL RADAR PPI SCOPE (POLAR TACTICAL DISPLAY)</div>', unsafe_allow_html=True)
        fig_ppi = _plot_ppi_scope(tel, res["azimuth_deg"], res["range_m"], res["sweep_deg"])
        st.pyplot(fig_ppi, use_container_width=True)
        plt.close(fig_ppi)

    with r1_c2:
        st.markdown('<div class="panel-header">ONNX CLASS CONFIDENCE &amp; PIPELINE TIMING</div>', unsafe_allow_html=True)
        fig_conf = _plot_confidence_bars(res["probs"], res["pred_idx"], res["true_idx"])
        st.pyplot(fig_conf, use_container_width=True)
        plt.close(fig_conf)
        st.caption(
            f"Observation Window: `{tel.observation_window_ms:.0f} ms` ({tel.num_samples} IQ @ {tel.fs_hz:.0f} Hz) | "
            f"STFT: `{tel.stft_compute_ms:.3f} ms` | ONNX: `{tel.onnx_inference_ms:.3f} ms` | "
            f"DSP: `{tel.dsp_estimate_ms:.3f} ms` | Total: `{tel.total_compute_ms:.3f} ms`"
        )

    # Row 2: I/Q Waveform + STFT Spectrogram + Grad-CAM Overlay
    r2_c1, r2_c2, r2_c3 = st.columns(3)
    with r2_c1:
        st.markdown('<div class="panel-header">TIME-DOMAIN I/Q (150 MS)</div>', unsafe_allow_html=True)
        fig_iq = _plot_iq_waveform(res["iq"], res["fs"])
        st.pyplot(fig_iq, use_container_width=True)
        plt.close(fig_iq)

    with r2_c2:
        st.markdown('<div class="panel-header">STFT SPECTROGRAM (DB)</div>', unsafe_allow_html=True)
        fig_spec = _plot_spectrogram(res["db_spec"], res["freqs_hz"], res["times_s"])
        st.pyplot(fig_spec, use_container_width=True)
        plt.close(fig_spec)

    with r2_c3:
        st.markdown('<div class="panel-header">GRAD-CAM ATTENTION (PYTORCH XAI)</div>', unsafe_allow_html=True)
        fig_cam = _plot_gradcam_overlay(
            res["db_spec"],
            res["heatmap"],
            res["freqs_hz"],
            res["times_s"],
            tel.predicted_class,
        )
        st.pyplot(fig_cam, use_container_width=True)
        plt.close(fig_cam)

    if scan_history:
        st.markdown('<div class="panel-header">LIVE AUTO-SCAN SWEEP LOG (5 SWEEPS)</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(scan_history), use_container_width=True, hide_index=True)


def main() -> None:
    st.markdown(
        """
        <div class="hud-banner">
            <div class="hud-title">RADARSHIELD AI v2.0 // VIRTUAL LIVE RADAR &amp; EW CONSOLE</div>
            <div class="hud-subtitle">
                Complex I/Q Physics Engine &bull; Real-Time Doppler &amp; Micro-Doppler DSP &bull; Polar PPI Scope &bull; ONNX Inference + PyTorch Grad-CAM XAI
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("### 📡 Radar RF & EW Controls")
        band_label = st.selectbox(
            "Radar Band / Carrier Frequency",
            options=list(RADAR_BANDS.keys()),
            index=0,
        )
        carrier_freq_hz = RADAR_BANDS[band_label]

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

        st.markdown("#### Target Kinematics / Waveform")
        doppler_hz: Optional[float] = None
        rotor_rate_hz: Optional[float] = None
        sweep_bw_hz: Optional[float] = None
        sweep_rate_hz: Optional[float] = None
        barrage_bw_frac: Optional[float] = None

        if target_class == "Drone":
            direction_sign = st.radio("Target Vector", options=["Approaching (+fd)", "Receding (-fd)"], index=0, horizontal=True)
            speed_mps = st.slider("Radial Speed (m/s)", min_value=1.0, max_value=12.0, value=4.5, step=0.5)
            rotor_rate_hz = st.slider("Rotor Spin Rate (Hz)", min_value=20.0, max_value=60.0, value=36.0, step=1.0)
            signed_v = speed_mps if "Approaching" in direction_sign else -speed_mps
            raw_fd = velocity_to_doppler(signed_v, carrier_freq_hz)
            doppler_hz = float(np.clip(raw_fd, -480.0, 480.0))
            st.caption(f"Doppler Shift: `{doppler_hz:+.1f} Hz` @ `{carrier_freq_hz/1e9:.3f} GHz`")
        elif target_class == "Fast Aircraft":
            direction_sign = st.radio("Target Vector", options=["Approaching (+fd)", "Receding (-fd)"], index=0, horizontal=True)
            speed_mps = st.slider("Radial Speed (m/s)", min_value=10.0, max_value=75.0, value=20.0, step=1.0)
            signed_v = speed_mps if "Approaching" in direction_sign else -speed_mps
            raw_fd = velocity_to_doppler(signed_v, carrier_freq_hz)
            # Keep within unambiguous training range [720, 1780] Hz magnitude
            mag_fd = float(np.clip(abs(raw_fd), 750.0, 1750.0))
            doppler_hz = mag_fd if "Approaching" in direction_sign else -mag_fd
            st.caption(f"Doppler Shift: `{doppler_hz:+.1f} Hz` @ `{carrier_freq_hz/1e9:.3f} GHz`")
        elif target_class == "Barrage Noise Jamming":
            barrage_bw_frac = st.slider("Jamming Bandwidth Fraction", min_value=0.45, max_value=0.95, value=0.78, step=0.05)
            st.caption(f"Occupied BW: `{barrage_bw_frac * 4096.0:.0f} Hz`")
        else:
            sweep_bw_hz = st.slider("Sweep Bandwidth (Hz)", min_value=800.0, max_value=3600.0, value=2600.0, step=100.0)
            sweep_rate_hz = st.slider("Sweep Repetition Rate (Hz)", min_value=3.0, max_value=16.0, value=8.0, step=1.0)

        if "run_counter" not in st.session_state:
            st.session_state.run_counter = 0

        generate_clicked = st.button(
            "⚡ Generate & Classify Signal",
            type="primary",
            use_container_width=True,
        )

    tab1, tab2 = st.tabs(
        ["📡 Live Radar Console (PPI & Telemetry)", "📊 Model Performance & Benchmarks"]
    )

    with tab1:
        ctrl_col1, ctrl_col2 = st.columns([1.15, 2.2])
        with ctrl_col1:
            auto_scan_clicked = st.button(
                "🔄 Run Live Auto-Scan Demo (5 Sweeps)",
                use_container_width=True,
            )
        with ctrl_col2:
            st.caption(
                f"Active Carrier: `{band_label}` | Inference Engine: `ONNX Runtime (CPU)` | "
                f"XAI: `PyTorch Grad-CAM`"
            )

        live_placeholder = st.empty()

        if auto_scan_clicked:
            sweep_schedule = [
                ("Drone", 12.0, 35.0, 420.0, {"doppler_hz": 260.0, "rotor_rate_hz": 36.0}),
                ("Fast Aircraft", 10.0, 108.0, 740.0, {"doppler_hz": -1250.0}),
                ("Sweep/Deception Jamming", 6.0, 185.0, 620.0, {"sweep_bw_hz": 2600.0, "sweep_rate_hz": 9.0}),
                ("Barrage Noise Jamming", 8.0, 260.0, 580.0, {"barrage_bw_frac": 0.80}),
                ("Drone", -5.0, 325.0, 390.0, {"doppler_hz": 310.0, "rotor_rate_hz": 42.0}),
            ]
            scan_history: List[Dict[str, Any]] = []
            for sweep_idx, (s_cls, s_snr, s_az, s_rng, extra) in enumerate(sweep_schedule, start=1):
                st.session_state.run_counter += 1
                res = run_live_frame(
                    target_class=s_cls,
                    snr_db=s_snr,
                    carrier_freq_hz=carrier_freq_hz,
                    doppler_hz=extra.get("doppler_hz"),
                    rotor_rate_hz=extra.get("rotor_rate_hz"),
                    sweep_bw_hz=extra.get("sweep_bw_hz"),
                    sweep_rate_hz=extra.get("sweep_rate_hz"),
                    barrage_bw_frac=extra.get("barrage_bw_frac"),
                    run_counter=st.session_state.run_counter,
                    azimuth_deg=s_az,
                    range_m=s_rng,
                    sweep_deg=s_az,
                )
                t_m: RadarTelemetry = res["telemetry"]
                scan_history.append(
                    {
                        "Sweep": f"#{sweep_idx} ({s_az:.0f}°)",
                        "True Class": s_cls,
                        "SNR (dB)": f"{s_snr:+.0f}",
                        "Predicted": t_m.predicted_class,
                        "Confidence": f"{t_m.confidence * 100:.2f}%",
                        "Speed / Dir": f"{t_m.radial_speed_kmh:.1f} km/h ({t_m.direction})",
                        "Secondary Metric": t_m.primary_metric_value,
                        "ONNX (ms)": f"{t_m.onnx_inference_ms:.3f}",
                    }
                )
                st.session_state.last_result = res
                st.session_state.scan_history = list(scan_history)
                with live_placeholder.container():
                    _render_tab1_console(res, scan_history=scan_history)
                if sweep_idx < len(sweep_schedule):
                    time.sleep(0.35)
        else:
            if generate_clicked or "last_result" not in st.session_state:
                if generate_clicked:
                    st.session_state.run_counter += 1
                    st.session_state.scan_history = None
                try:
                    st.session_state.last_result = run_live_frame(
                        target_class=target_class,
                        snr_db=float(snr_db),
                        carrier_freq_hz=carrier_freq_hz,
                        doppler_hz=doppler_hz,
                        rotor_rate_hz=rotor_rate_hz,
                        sweep_bw_hz=sweep_bw_hz,
                        sweep_rate_hz=sweep_rate_hz,
                        barrage_bw_frac=barrage_bw_frac,
                        run_counter=st.session_state.run_counter,
                    )
                except Exception as exc:
                    st.error(f"Inference error: {exc}")
                    return

            with live_placeholder.container():
                _render_tab1_console(
                    st.session_state.last_result,
                    scan_history=st.session_state.get("scan_history"),
                )

    with tab2:
        metrics = load_json_file(METRICS_PATH)
        bench = load_json_file(BENCHMARK_PATH)

        if metrics is None or bench is None:
            st.warning("Training metrics or ONNX benchmark JSONs not found in `outputs/`.")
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
