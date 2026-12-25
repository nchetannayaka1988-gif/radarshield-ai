"""Training and evaluation pipeline for RadarShield AI."""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.model import RadarShieldCNN, count_parameters, get_device
from src.signal_generator import CLASS_NAMES, SEED, SignalConfig, generate_dataset
from src.spectrogram import iq_to_spectrogram

OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Tuple[str, ...],
    output_path: Path,
) -> None:
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(8.2, 6.8), dpi=220)
    fig.patch.set_facecolor("#0A101A")
    ax.set_facecolor("#0F1724")

    im = ax.imshow(cm_norm, interpolation="nearest", cmap="YlGnBu", vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color="#CBD5E1")
    plt.setp(cbar.ax.get_yticklabels(), color="#CBD5E1", fontsize=9)
    cbar.set_label("Normalized Recall", color="#E2E8F0", fontsize=10)

    short_labels = [
        "Drone",
        "Fast Aircraft",
        "Barrage\nJamming",
        "Sweep\nJamming",
    ]
    tick_marks = np.arange(len(class_names))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(short_labels, color="#E2E8F0", fontsize=10, fontweight="bold")
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(short_labels, color="#E2E8F0", fontsize=10, fontweight="bold")

    thresh = 0.50
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "#F8FAFC" if cm_norm[i, j] > thresh else "#0F172A"
            ax.text(
                j,
                i,
                f"{cm[i, j]}\n({cm_norm[i, j] * 100:.1f}%)",
                ha="center",
                va="center",
                color=color,
                fontsize=9.5,
                fontweight="bold",
            )

    ax.set_ylabel("True Threat Class", color="#94A3B8", fontsize=11, fontweight="bold")
    ax.set_xlabel("Predicted Threat Class", color="#94A3B8", fontsize=11, fontweight="bold")
    ax.set_title(
        "RadarShield AI — Test Confusion Matrix (All SNRs: -10 to +20 dB)",
        color="#38BDF8",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    for spine in ax.spines.values():
        spine.set_edgecolor("#1E293B")

    plt.tight_layout()
    fig.savefig(output_path, dpi=220, facecolor=fig.get_facecolor())
    plt.close(fig)


def _plot_accuracy_vs_snr(
    snr_bins: List[int],
    overall_acc: List[float],
    per_class_acc: Dict[str, List[float]],
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8.6, 5.4), dpi=220)
    fig.patch.set_facecolor("#0A101A")
    ax.set_facecolor("#0F1724")

    palette = {
        "Drone": "#38BDF8",
        "Fast Aircraft": "#34D399",
        "Barrage Noise Jamming": "#F59E0B",
        "Sweep/Deception Jamming": "#F472B6",
    }

    for cls_name, values in per_class_acc.items():
        ax.plot(
            snr_bins,
            [v * 100.0 for v in values],
            marker="o",
            markersize=5,
            linewidth=1.8,
            alpha=0.85,
            linestyle="--",
            color=palette.get(cls_name, "#CBD5E1"),
            label=cls_name,
        )

    ax.plot(
        snr_bins,
        [v * 100.0 for v in overall_acc],
        marker="D",
        markersize=7,
        linewidth=3.0,
        color="#FFFFFF",
        label="Overall Accuracy",
        zorder=5,
    )

    ax.axhline(90.0, color="#22C55E", linestyle=":", linewidth=1.4, label="90% Target Threshold")
    ax.axvline(0.0, color="#64748B", linestyle="-.", linewidth=1.1, alpha=0.7)

    ax.set_xlim(min(snr_bins) - 1, max(snr_bins) + 1)
    ax.set_ylim(45.0, 103.0)
    ax.set_xticks(snr_bins)
    ax.set_xlabel("Signal-to-Noise Ratio (SNR, dB)", color="#CBD5E1", fontsize=11, fontweight="bold")
    ax.set_ylabel("Classification Accuracy (%)", color="#CBD5E1", fontsize=11, fontweight="bold")
    ax.set_title(
        "RadarShield AI — Classification Accuracy vs. SNR (-10 dB to +20 dB)",
        color="#38BDF8",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.grid(True, color="#1E293B", linestyle="-", linewidth=0.8, alpha=0.8)
    ax.tick_params(colors="#CBD5E1", labelsize=9.5)
    for spine in ax.spines.values():
        spine.set_edgecolor("#1E293B")

    leg = ax.legend(
        loc="lower right",
        facecolor="#0A101A",
        edgecolor="#334155",
        labelcolor="#E2E8F0",
        fontsize=8.8,
        ncol=2,
    )
    leg.get_frame().set_alpha(0.92)

    plt.tight_layout()
    fig.savefig(output_path, dpi=220, facecolor=fig.get_facecolor())
    plt.close(fig)


def train_and_evaluate(
    samples_per_class: int = 600,
    epochs: int = 18,
    batch_size: int = 32,
    lr: float = 1.5e-3,
    seed: int = SEED,
    outputs_dir: Path = OUTPUTS_DIR,
) -> Dict[str, object]:
    """Generate 2,400-sample dataset, train RadarShieldCNN, evaluate, and save artifacts."""
    set_seed(seed)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()
    t0 = time.perf_counter()

    print(f"[RadarShield] Device: {device} | Generating {samples_per_class * 4} IQ samples...")
    cfg = SignalConfig(fs=4096.0, duration=0.5, carrier_freq_hz=2.4e9, seed=seed)
    signals, labels, snrs = generate_dataset(
        samples_per_class=samples_per_class,
        snr_range=(-10.0, 20.0),
        snr_levels=(-10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0),
        config=cfg,
        seed=seed,
    )

    print("[RadarShield] Extracting 2D STFT log-magnitude spectrograms...")
    specs = iq_to_spectrogram(signals, fs=cfg.fs)

    # Stratify by (class, nearest 5dB SNR bin) for balanced train/val/test splits
    snr_bins_all = (np.round(snrs / 5.0) * 5).astype(int)
    strat_key = labels * 100 + (snr_bins_all + 20)

    indices = np.arange(len(labels))
    idx_train, idx_temp = train_test_split(
        indices,
        test_size=0.30,
        random_state=seed,
        stratify=strat_key,
    )
    idx_val, idx_test = train_test_split(
        idx_temp,
        test_size=0.50,
        random_state=seed,
        stratify=strat_key[idx_temp],
    )

    train_ds = TensorDataset(
        torch.from_numpy(specs[idx_train]),
        torch.from_numpy(labels[idx_train]),
    )
    val_ds = TensorDataset(
        torch.from_numpy(specs[idx_val]),
        torch.from_numpy(labels[idx_val]),
    )
    test_ds = TensorDataset(
        torch.from_numpy(specs[idx_test]),
        torch.from_numpy(labels[idx_test]),
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = RadarShieldCNN(num_classes=len(CLASS_NAMES), dropout=0.2).to(device)
    param_count = count_parameters(model)
    print(f"[RadarShield] Model parameters: {param_count:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_weights_path = outputs_dir / "radarshield_cnn.pth"
    history: List[Dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            train_loss += float(loss.item()) * xb.size(0)
            train_correct += int((logits.argmax(dim=1) == yb).sum().item())
            train_total += xb.size(0)

        scheduler.step()

        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                loss = criterion(logits, yb)
                val_loss += float(loss.item()) * xb.size(0)
                val_correct += int((logits.argmax(dim=1) == yb).sum().item())
                val_total += xb.size(0)

        tr_loss = train_loss / train_total
        tr_acc = train_correct / train_total
        va_loss = val_loss / val_total
        va_acc = val_correct / val_total

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(tr_loss, 5),
                "train_acc": round(tr_acc, 5),
                "val_loss": round(va_loss, 5),
                "val_acc": round(va_acc, 5),
            }
        )

        if (va_acc > best_val_acc) or (va_acc == best_val_acc and va_loss < best_val_loss):
            best_val_acc = va_acc
            best_val_loss = va_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": list(CLASS_NAMES),
                    "num_parameters": param_count,
                    "input_shape": [1, 128, 64],
                    "signal_config": {
                        "fs": cfg.fs,
                        "duration": cfg.duration,
                        "carrier_freq_hz": cfg.carrier_freq_hz,
                    },
                },
                best_weights_path,
            )

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"train_loss={tr_loss:.4f} train_acc={tr_acc*100:.2f}% | "
            f"val_loss={va_loss:.4f} val_acc={va_acc*100:.2f}%"
        )

    # Evaluate best checkpoint on held-out test set
    ckpt = torch.load(best_weights_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    all_preds: List[int] = []
    all_targets: List[int] = []
    with torch.no_grad():
        for xb, yb in test_loader:
            logits = model(xb.to(device))
            all_preds.extend(logits.argmax(dim=1).cpu().numpy().tolist())
            all_targets.extend(yb.numpy().tolist())

    y_true = np.array(all_targets, dtype=np.int64)
    y_pred = np.array(all_preds, dtype=np.int64)
    test_snrs = snrs[idx_test]
    test_snr_bins = snr_bins_all[idx_test]

    overall_test_acc = float(accuracy_score(y_true, y_pred))
    mask_ge_0db = test_snrs >= 0.0
    acc_ge_0db = float(accuracy_score(y_true[mask_ge_0db], y_pred[mask_ge_0db]))

    report = classification_report(
        y_true,
        y_pred,
        target_names=list(CLASS_NAMES),
        output_dict=True,
        digits=4,
    )
    cm = confusion_matrix(y_true, y_pred)

    snr_grid = [-10, -5, 0, 5, 10, 15, 20]
    overall_by_snr: List[float] = []
    per_class_by_snr: Dict[str, List[float]] = {name: [] for name in CLASS_NAMES}

    for s_bin in snr_grid:
        mask = test_snr_bins == s_bin
        overall_by_snr.append(float(accuracy_score(y_true[mask], y_pred[mask])) if np.any(mask) else 0.0)
        for cls_idx, cls_name in enumerate(CLASS_NAMES):
            cls_mask = mask & (y_true == cls_idx)
            acc_cls = (
                float(accuracy_score(y_true[cls_mask], y_pred[cls_mask]))
                if np.any(cls_mask)
                else 0.0
            )
            per_class_by_snr[cls_name].append(acc_cls)

    _plot_confusion_matrix(cm, CLASS_NAMES, outputs_dir / "confusion_matrix.png")
    _plot_accuracy_vs_snr(
        snr_grid,
        overall_by_snr,
        per_class_by_snr,
        outputs_dir / "accuracy_vs_snr.png",
    )

    elapsed = time.perf_counter() - t0
    metrics = {
        "seed": seed,
        "device": str(device),
        "training_time_sec": round(elapsed, 2),
        "dataset": {
            "total_samples": int(len(labels)),
            "samples_per_class": samples_per_class,
            "train_samples": int(len(idx_train)),
            "val_samples": int(len(idx_val)),
            "test_samples": int(len(idx_test)),
            "snr_range_db": [-10.0, 20.0],
        },
        "model": {
            "architecture": "RadarShieldCNN",
            "total_parameters": param_count,
            "input_shape": [1, 128, 64],
            "epochs": epochs,
            "best_val_accuracy": round(best_val_acc, 5),
        },
        "test_metrics": {
            "overall_accuracy": round(overall_test_acc, 5),
            "accuracy_snr_ge_0db": round(acc_ge_0db, 5),
            "test_samples_snr_ge_0db": int(np.sum(mask_ge_0db)),
            "per_class": {
                name: {
                    "precision": round(float(report[name]["precision"]), 4),
                    "recall": round(float(report[name]["recall"]), 4),
                    "f1_score": round(float(report[name]["f1-score"]), 4),
                    "support": int(report[name]["support"]),
                }
                for name in CLASS_NAMES
            },
            "macro_avg": {
                "precision": round(float(report["macro avg"]["precision"]), 4),
                "recall": round(float(report["macro avg"]["recall"]), 4),
                "f1_score": round(float(report["macro avg"]["f1-score"]), 4),
            },
            "confusion_matrix": cm.tolist(),
            "snr_bins_db": snr_grid,
            "accuracy_by_snr": [round(v, 4) for v in overall_by_snr],
            "per_class_accuracy_by_snr": {
                name: [round(v, 4) for v in vals] for name, vals in per_class_by_snr.items()
            },
        },
        "history": history,
    }

    with open(outputs_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(
        f"[RadarShield] Test Overall Acc: {overall_test_acc*100:.2f}% | "
        f"Test Acc (SNR >= 0 dB): {acc_ge_0db*100:.2f}% | "
        f"Saved artifacts to {outputs_dir}"
    )
    return metrics


if __name__ == "__main__":
    train_and_evaluate()
