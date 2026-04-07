# Ambient Biometric Sensing via Wi-Fi CSI

A proof-of-concept DSP pipeline that uses **Wi-Fi Channel State Information (CSI)**
to detect human respiration rates — no wearables, no cameras, just your existing
Wi-Fi signal.

---

## Overview

When a person breathes, micro-movements of the chest and abdomen create tiny
perturbations in the wireless channel between a Wi-Fi transmitter and receiver.
These perturbations show up as periodic amplitude and phase variations in the
**OFDM subcarrier CSI** stream.  This project implements the complete signal
processing chain to extract and quantify those variations.

### Signal model

For each subcarrier *k* at time *t*:

```
amplitude_k(t) = A_static_k  +  A_breath × sin(2π·f_breath·t + φ_k)  +  noise_k(t)
phase_k(t)     = P_static_k  +  P_breath × sin(2π·f_breath·t + φ_k + π/4)  +  noise_k(t)
```

The breathing component (typically **0.2 – 0.3 Hz**) is buried in Gaussian noise
at ~−20 dB SNR, requiring narrowband filtering and multi-subcarrier coherent
combining to recover.

---

## Project structure

```
Ambient-Biometric-Sensing-via-Wi-Fi-CSI/
├── requirements.txt
├── csi_pipeline/
│   ├── data/
│   │   ├── raw/               ← raw CSI CSV files (generated or hardware)
│   │   └── processed/         ← filtered CSV + diagnostic plots
│   ├── pipeline/
│   │   ├── ingestion.py       ← Stage 1: CSV → CSIFrame
│   │   ├── filters.py         ← Stage 2: Butterworth bandpass filter
│   │   ├── processor.py       ← orchestrator (Stages 1–5), PipelineResult
│   │   ├── feature_extraction.py  ← Stage 4: PCA / mean subcarrier fusion
│   │   └── respiration_estimator.py  ← Stage 5: FFT / STFT peak-picking
│   ├── scripts/
│   │   ├── generate_mock_data.py  ← synthesise realistic CSI CSV
│   │   └── run_pipeline.py        ← CLI entry point (all stages)
│   ├── utils/
│   │   ├── visualization.py       ← raw vs filtered, PSD, heatmap plots
│   │   └── visualization_extras.py  ← fused signal + rate time-track plots
│   └── tests/
│       ├── test_ingestion.py
│       ├── test_filters.py
│       ├── test_generate_mock_data.py
│       ├── test_feature_extraction.py
│       └── test_respiration_estimator.py
```

---

## Pipeline stages

| Stage | Module | Input | Output |
|-------|--------|-------|--------|
| 1 – Ingest | `ingestion.py` | raw CSV | `CSIFrame` (T × K matrices) |
| 2 – Filter | `filters.py` | `CSIFrame` | filtered `CSIFrame` |
| 3 – Export | `processor.py` | filtered `CSIFrame` | processed CSV (optional) |
| 4 – Extract | `feature_extraction.py` | filtered `CSIFrame` | `ExtractionResult` (1-D signal) |
| 5 – Estimate | `respiration_estimator.py` | 1-D signal | `RespirationEstimate` (BPM) |

---

## Quick start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the full pipeline (generates mock data automatically)

```bash
python csi_pipeline/scripts/run_pipeline.py
```

Sample output:

```
Generating mock CSI data …
[generate_mock_data] Wrote 36,000 rows → csi_pipeline/data/raw/mock_csi.csv
[Stage 1] Loading CSI data from: …/mock_csi.csv
          Loaded 1200 samples × 30 subcarriers | fs ≈ 20.0 Hz
[Stage 2] Applying Butterworth bandpass filter (0.1–0.5 Hz, order 4)
[Stage 3] Writing filtered data → …/filtered_csi.csv
[Stage 4] Extracting features via 'pca' fusion across 30 subcarriers
          PCA explained variance: 30.3%
[Stage 5] Estimating respiration rate (method='auto', band=(0.1, 0.5) Hz)
          ► Estimated rate : 15.0 BPM (0.250 Hz)
          ► Confidence    : 8.3

==================================================
  Respiration Rate : 15.0 BPM
  Frequency        : 0.250 Hz
  Confidence       : 8.3
  Estimation method: fft
==================================================
```

### 3. Generate plots (saved to `data/processed/`)

```bash
python csi_pipeline/scripts/run_pipeline.py --save-plots
```

This produces five diagnostic figures:

| File | Content |
|------|---------|
| `raw_vs_filtered.png` | Time-domain raw vs bandpass-filtered amplitude |
| `psd_filtered.png` | Welch PSD of the filtered signal with breathing band highlighted |
| `heatmap_filtered.png` | Amplitude heatmap across all subcarriers over time |
| `fused_signal.png` | PCA-fused 1-D breathing signal with reference sine overlay |
| `rate_over_time.png` | STFT time-track of instantaneous rate + confidence |

### 4. Use a longer capture for better frequency resolution

```bash
python csi_pipeline/scripts/run_pipeline.py --duration 120 --save-plots
```

### 5. Use a real hardware CSV

```bash
python csi_pipeline/scripts/run_pipeline.py \
    --no-generate \
    --input /path/to/real_csi.csv \
    --lowcut 0.1 --highcut 0.5 --order 4
```

---

## CLI reference (`run_pipeline.py`)

```
usage: run_pipeline.py [-h] [--no-generate] [--input INPUT]
                       [--duration DURATION] [--fs FS]
                       [--n-subcarriers N_SUBCARRIERS] [--seed SEED]
                       [--lowcut LOWCUT] [--highcut HIGHCUT] [--order ORDER]
                       [--extraction-method {pca,mean}]
                       [--estimation-method {fft,stft,auto}]
                       [--output OUTPUT] [--subcarriers [SUBCARRIERS ...]]
                       [--plot] [--save-plots]

Data generation:
  --no-generate         Skip mock data generation
  --input INPUT         Path to raw CSI CSV  (default: data/raw/mock_csi.csv)
  --duration DURATION   Capture duration in seconds  (default: 60)
  --fs FS               Sampling frequency in Hz  (default: 20)
  --n-subcarriers N     Number of OFDM subcarriers  (default: 30)
  --seed SEED           RNG seed  (default: 42)

Butterworth bandpass filter (Stage 2):
  --lowcut LOWCUT       Lower cutoff Hz  (default: 0.1)
  --highcut HIGHCUT     Upper cutoff Hz  (default: 0.5)
  --order ORDER         Filter order  (default: 4)

Feature extraction & rate estimation (Stages 4–5):
  --extraction-method   pca | mean  (default: pca)
  --estimation-method   fft | stft | auto  (default: auto)

Output:
  --output OUTPUT       Filtered CSV output path
  --subcarriers [...]   Subset of subcarrier indices to process
  --plot                Show interactive plots
  --save-plots          Save plots to data/processed/
```

---

## Module API

### `CSIFrame` (ingestion.py)

```python
from csi_pipeline.pipeline.ingestion import load_csv

frame = load_csv("data/raw/mock_csi.csv")
# frame.amplitude  → ndarray (T, K)
# frame.phase      → ndarray (T, K)
# frame.timestamps → ndarray (T,)
# frame.fs_hz      → float
```

### Bandpass filter (filters.py)

```python
from csi_pipeline.pipeline.filters import FilterConfig, filter_csi_frame

config = FilterConfig(lowcut_hz=0.1, highcut_hz=0.5, order=4)
filtered = filter_csi_frame(frame, config)
```

### Feature extraction (feature_extraction.py)

```python
from csi_pipeline.pipeline.feature_extraction import extract_features

result = extract_features(filtered, method="pca")
# result.signal                  → ndarray (T,) zero-mean 1-D breathing signal
# result.explained_variance_ratio → float (PCA quality metric)
```

### Respiration rate estimation (respiration_estimator.py)

```python
from csi_pipeline.pipeline.respiration_estimator import (
    estimate_fft, estimate_stft, estimate_respiration
)

# Single-number summary
est = estimate_fft(result.signal, result.fs_hz)
print(f"{est.rate_bpm:.1f} BPM  (confidence {est.confidence:.1f})")

# Time-varying track
track = estimate_stft(result.signal, result.fs_hz, window_s=20.0)
print(f"Median: {track.summary.rate_bpm:.1f} BPM")
```

### Full pipeline (processor.py)

```python
from csi_pipeline.pipeline.processor import run_pipeline

pipeline_result = run_pipeline(
    csv_path="data/raw/mock_csi.csv",
    extraction_method="pca",
    estimation_method="auto",
)
print(pipeline_result)
# PipelineResult(rate=15.0 BPM, confidence=8.3, elapsed=176 ms)
```

---

## Running the tests

```bash
pip install pytest
python -m pytest csi_pipeline/tests/ -v
```

Expected result: **76 tests pass**.

---

## DSP design choices

| Decision | Rationale |
|----------|-----------|
| Butterworth bandpass | Maximally flat passband; no amplitude ripple in the breathing band |
| `sosfiltfilt` (zero-phase) | Preserves temporal alignment of the breathing waveform |
| SOS form (not b, a) | Numerically stable for low normalised cutoff frequencies |
| PCA fusion | Extracts the coherent breathing component; suppresses independent per-subcarrier noise |
| Hann window on FFT | Reduces spectral leakage; prevents high-amplitude static-reflection bleed |
| STFT (75 % overlap) | Tracks slowly varying rates at ≈0.05 Hz resolution per window |

---

## Extending the project

The `processor.py` docstring lists the deferred stages:

- **Stage 6 (future)** – ML classification / regression: train a model on labelled
  CSI captures to distinguish breathing rates from other periodic motions
  (walking, ceiling fan, etc.).
- **Real hardware** – swap `generate_mock_data.py` for a hardware driver
  (ESP32 CSI tool, Intel 5300 NIC modified firmware, or Nexmon CSI extractor).
  The CSV schema (`timestamp_s, subcarrier_idx, amplitude, phase_rad`) is
  hardware-agnostic; only the capture script changes.

---

## License

This project is a proof-of-concept for research and educational purposes.
