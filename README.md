# RadarShield AI — Micro-Doppler & Electronic Warfare Signal Classification System

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU%2FCUDA-EE4C2C.svg)](https://pytorch.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-0.51ms%20Latency-005CED.svg)](https://onnxruntime.ai/)
[![Test Accuracy >= 0 dB](https://img.shields.io/badge/Accuracy%20(SNR%20%E2%89%A5%200%20dB)-100.00%25-22C55E.svg)](#quantitative-results)

**RadarShield AI** is a 100% Python, zero-hardware defence telemetry and edge-AI pipeline for real-time classification of radar micro-Doppler targets and Electronic Warfare (EW) jamming waveforms from complex baseband I/Q samples.

---

## 1. Problem Statement

Modern short-range air-defence (SHORAD) and counter-UAS (C-UAS) radars must reliably discriminate between low-RCS micro-Doppler targets (e.g., multi-rotor UAVs), high-speed aerial platforms, and active Electronic Countermeasures (ECM) in contested, low-SNR electromagnetic environments—while operating within strict SWaP-C (Size, Weight, Power, and Cost) edge compute budgets.

**RadarShield AI** addresses this end-to-end without physical RF hardware by:
1. Synthesizing physically grounded complex baseband I/Q signals across **4 threat classes** (`Drone`, `Fast Aircraft`, `Barrage Noise Jamming`, `Sweep/Deception Jamming`) spanning **-10 dB to +20 dB SNR**.
2. Extracting two-sided **STFT log-magnitude time-frequency spectrograms** (`1 × 128 × 64`).
3. Classifying threats via a compact **48,756-parameter 2D CNN** (`< 100K` parameter budget) equipped with **Grad-CAM** explainability hooks.
4. Exporting to **ONNX Runtime** for deterministic sub-millisecond single-frame CPU inference (`0.514 ms`, `1,945 FPS`).
5. Delivering a dark, defence-grade **Streamlit telemetry workbench** for interactive simulation, XAI inspection, and benchmark auditing.

![RadarShield AI Telemetry Workbench](outputs/dashboard_preview.png)

---

## 2. Mathematical Formulation

### 2.1 Complex Baseband I/Q Signal Model
Let $f_s = 4096\text{ Hz}$ be the baseband sampling rate over frame duration $T = 0.5\text{ s}$ ($N = 2048$ complex samples), with radar carrier frequency $f_c = 2.4\text{ GHz}$ ($\lambda = c / f_c \approx 0.125\text{ m}$). For each class, a unit-power baseband waveform $s(t)$ is corrupted by complex Additive White Gaussian Noise (AWGN):

$$x(t) = s(t) + n(t), \quad n(t) \sim \mathcal{CN}(0, \sigma_n^2), \quad \sigma_n^2 = \frac{\mathbb{E}[|s(t)|^2]}{10^{\text{SNR}_{\text{dB}}/10}}$$

1. **Drone (Micro-Doppler Rotor Sidebands):**
   Combines main fuselage Doppler $f_d = \frac{2 v f_c}{c}$ with $N_b \in \{2, 3, 4\}$ rotating blades spinning at $f_{\text{rot}} \in [22, 52]\text{ Hz}$ and phase modulation index $\beta = \frac{4\pi}{\lambda} L_b \cos\alpha$:
   $$s_{\text{drone}}(t) = e^{j(2\pi f_d t + \phi_0)} + w_r \sum_{k=0}^{N_b-1} \left(0.65 + 0.35 \cos(2\pi f_{\text{rot}} t + \theta_k)\right) \exp\left(j\left[2\pi f_d t + \beta \sin(2\pi f_{\text{rot}} t + \theta_k) + \phi_0\right]\right)$$

2. **Fast Aircraft (High Linear / Chirped Doppler):**
   High-velocity narrowband track ($|f_d| \in [720, 1780]\text{ Hz}$) with radial acceleration chirp rate $\alpha \in [-160, +160]\text{ Hz/s}$:
   $$s_{\text{aircraft}}(t) = \exp\left(j\left[2\pi f_d t + \pi \alpha t^2 + \phi_0\right]\right)$$

3. **Barrage Noise Jamming (Broadband Interference):**
   4th-order Butterworth spectrally shaped complex Gaussian interference spanning $60\%\text{--}92\%$ of the Nyquist bandwidth with non-stationary envelope modulation.

4. **Sweep / Deception Jamming (Chirp Waveform):**
   Sawtooth, triangle, or sinusoidal FM sweep across bandwidth $B_{\text{sweep}} \in [1400, 3400]\text{ Hz}$ at repetition rate $f_{\text{sweep}} \in [4, 14]\text{ Hz}$:
   $$s_{\text{sweep}}(t) = \exp\left(j\, 2\pi \int_0^t f_{\text{inst}}(\tau)\, d\tau\right)$$

### 2.2 Time-Frequency STFT Representation
Two-sided Short-Time Fourier Transform (Hann window, `nperseg = 128`, `noverlap = 96`, FFT-shifted across $[-f_s/2, +f_s/2)$):

$$S_{\text{dB}}(f, \tau) = 20 \log_{10}\left(|\text{STFT}\{x\}(f, \tau)| + 10^{-6}\right)$$

Resampled via bilinear interpolation to `(128, 64)` and standardized per frame to zero mean and unit variance:

$$\tilde{S}(f, \tau) = \frac{S_{\text{dB}}(f, \tau) - \mu_S}{\sigma_S + 10^{-6}} \in \mathbb{R}^{1 \times 128 \times 64}$$

### 2.3 Grad-CAM Explainability
Using forward activations $A^k \in \mathbb{R}^{16 \times 8}$ and backward class-logit gradients $\frac{\partial y^c}{\partial A^k}$ hooked onto the final convolutional block (`block4`):

$$\alpha_k^c = \frac{1}{Z} \sum_{i,j} \frac{\partial y^c}{\partial A_{i,j}^k}, \qquad L_{\text{Grad-CAM}}^c = \text{ReLU}\left(\sum_k \alpha_k^c A^k\right)$$

Upsampled to `(128, 64)` and normalized to $[0, 1]$ to highlight the exact Doppler ridges, rotor sidebands, or chirp sweeps driving classification.

---

## 3. CNN Architecture (`RadarShieldCNN`)

| Layer / Block | Operations | Output Shape | Parameters |
| :--- | :--- | :--- | ---: |
| **Input** | Normalized STFT Spectrogram | `(B, 1, 128, 64)` | 0 |
| **Block 1** | `Conv2d(1→16, 3×3, pad=1, no-bias)` + `BN` + `ReLU` + `MaxPool2d(2)` | `(B, 16, 64, 32)` | 176 |
| **Block 2** | `Conv2d(16→32, 3×3, pad=1, no-bias)` + `BN` + `ReLU` + `MaxPool2d(2)` | `(B, 32, 32, 16)` | 4,672 |
| **Block 3** | `Conv2d(32→48, 3×3, pad=1, no-bias)` + `BN` + `ReLU` + `MaxPool2d(2)` | `(B, 48, 16, 8)` | 13,920 |
| **Block 4 (Grad-CAM)** | `Conv2d(48→64, 3×3, pad=1, no-bias)` + `BN` + `ReLU` | `(B, 64, 16, 8)` | 27,776 |
| **Global Pool** | `AdaptiveAvgPool2d((1, 1))` + `Flatten` | `(B, 64)` | 0 |
| **Classifier Head** | `Dropout(0.2)` + `Linear(64→32)` + `ReLU` + `Linear(32→4)` | `(B, 4)` | 2,212 |
| **Total** | | | **48,756** |

---

## 4. Quantitative Results

All metrics were measured on the held-out stratified test split (**360 samples**, from the **2,400-sample** balanced dataset spanning `-10 dB` to `+20 dB`, fixed `seed = 42`, trained for 18 epochs on CPU).

### 4.1 Classification Summary
| Metric | Measured Value | Target Requirement |
| :--- | :---: | :---: |
| **Overall Test Accuracy (-10 dB to +20 dB)** | **96.94%** | — |
| **Test Accuracy (SNR ≥ 0 dB, $n = 227$)** | **100.00%** | ≥ 90.00% |
| **Best Validation Accuracy** | **98.06%** | — |
| **Macro Avg Precision / Recall / F1** | **96.97% / 96.94% / 96.94%** | — |

### 4.2 Per-Class Test Performance
| Threat Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Drone** | 100.00% | 96.70% | 98.32% | 91 |
| **Fast Aircraft** | 96.77% | 100.00% | 98.36% | 90 |
| **Barrage Noise Jamming** | 94.57% | 96.67% | 95.60% | 90 |
| **Sweep/Deception Jamming** | 96.55% | 94.38% | 95.45% | 89 |

### 4.3 Edge-Deployment & ONNX Benchmark (`200` single-frame runs)
| Benchmark Metric | Measured Value |
| :--- | :---: |
| **Total Trainable Parameters** | **48,756** (< 100K budget) |
| **PyTorch Weights Size (`.pth`)** | **0.1969 MB** |
| **ONNX Model Size (`.onnx`, Opset 17)** | **0.1883 MB** |
| **PyTorch vs. ONNX Max Logit Diff** | **3.815 × 10⁻⁶** (Parity Verified) |
| **ONNX Runtime CPU Mean Latency** | **0.5141 ms** (**1,945.1 FPS**) |
| **ONNX Runtime P50 / P95 / P99 Latency** | **0.4759 / 0.6215 / 1.8829 ms** |
| **PyTorch CPU Mean Latency** | **2.5752 ms** (**388.3 FPS**) |

### 4.4 Diagnostic Evaluation Plots
| Confusion Matrix | Accuracy vs. SNR |
| :---: | :---: |
| ![Confusion Matrix](outputs/confusion_matrix.png) | ![Accuracy vs SNR](outputs/accuracy_vs_snr.png) |

---

## 5. Project Structure

```text
radarshield-ai/
├── app.py                        # Dark defence-grade Streamlit telemetry workbench
├── requirements.txt              # Python dependencies
├── pytest.ini                    # Pytest root pythonpath configuration
├── .streamlit/config.toml        # Streamlit dark theme configuration
├── src/
│   ├── __init__.py
│   ├── signal_generator.py       # Synthetic complex IQ radar & EW signal engine
│   ├── spectrogram.py            # Two-sided STFT log-magnitude feature extractor
│   ├── model.py                  # Compact 48.8K-param 2D CNN + Grad-CAM hooks
│   ├── train.py                  # 2,400-sample training, evaluation & Agg plotting
│   └── benchmark_latency.py      # ONNX export, numerical parity & 200-run benchmark
├── tests/
│   └── test_pipeline.py          # Automated pytest suite (6/6 passing)
└── outputs/
    ├── radarshield_cnn.pth       # Trained PyTorch checkpoint
    ├── radarshield_cnn.onnx      # Exported ONNX edge model
    ├── metrics.json              # Full training, test & SNR metrics
    ├── benchmark.json            # ONNX vs PyTorch latency & parity report
    ├── confusion_matrix.png      # High-DPI test confusion matrix
    ├── accuracy_vs_snr.png       # High-DPI SNR degradation curve
    └── dashboard_preview.png     # Verified Streamlit UI capture
```

---

## 6. Setup & Execution

```bash
# 1. Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 2. Run unit test suite (6/6 tests)
pytest -v

# 3. Train CNN and generate evaluation artifacts
python src/train.py

# 4. Export ONNX model and benchmark edge latency
python src/benchmark_latency.py

# 5. Launch interactive RadarShield AI workbench
streamlit run app.py
```
