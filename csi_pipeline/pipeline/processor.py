"""
processor.py
============
Main orchestrator for the Wi-Fi CSI biometric sensing pipeline.

Pipeline stages
---------------
  Stage 1 – Ingest         : load_csv → CSIFrame
  Stage 2 – Filter         : filter_csi_frame → filtered CSIFrame
  Stage 3 – Export         : (optional) write filtered CSV to disk
  Stage 4 – Feature extract: extract_features → ExtractionResult (1-D signal)
  Stage 5 – Rate estimate  : estimate_respiration → RespirationEstimate

Future stages (deferred – no ML in Phase 1)
--------------------------------------------
  Stage 6 – ML classification / regression

Design notes
------------
* The processor is intentionally thin; all heavy lifting belongs to the
  individual pipeline modules.  This makes each module independently
  testable and replaceable.
* ``run_pipeline`` returns a :class:`PipelineResult` bundle so callers
  (scripts, notebooks) can access every intermediate artefact without
  re-running the pipeline.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
import pandas as pd

from csi_pipeline.pipeline.ingestion import CSIFrame, load_csv
from csi_pipeline.pipeline.filters import (
    FilterConfig,
    CardiacFilterConfig,
    filter_csi_frame,
    filter_cardiac_csi_frame,
)
from csi_pipeline.pipeline.feature_extraction import (
    ExtractionResult,
    extract_features,
    extract_cardiac_features,
)
from csi_pipeline.pipeline.respiration_estimator import (
    RespirationEstimate,
    estimate_respiration,
    estimate_heart_rate,
)


# ---------------------------------------------------------------------------
# Public result type
# ---------------------------------------------------------------------------

@dataclass
class PipelineResult:
    """
    Bundle of all artefacts produced by :func:`run_pipeline`.

    Attributes
    ----------
    raw_frame : CSIFrame
        Un-filtered CSI data as loaded from disk.
    filtered_frame : CSIFrame
        Bandpass-filtered CSI data.
    extraction : ExtractionResult
        Fused 1-D breathing signal from Stage 4.
    estimate : RespirationEstimate
        Respiration rate estimate from Stage 5.
    elapsed_ms : float
        Wall-clock time of the full pipeline run in milliseconds.
    """

    raw_frame: CSIFrame
    filtered_frame: CSIFrame
    extraction: ExtractionResult
    estimate: RespirationEstimate
    elapsed_ms: float

    def __repr__(self) -> str:
        return (
            f"PipelineResult("
            f"rate={self.estimate.rate_bpm:.1f} BPM, "
            f"confidence={self.estimate.confidence:.1f}, "
            f"elapsed={self.elapsed_ms:.0f} ms)"
        )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_pipeline(
    csv_path: str,
    filter_config: Optional[FilterConfig] = None,
    output_path: Optional[str] = None,
    subcarrier_ids: Optional[list[int]] = None,
    extraction_method: Literal["pca", "mean"] = "pca",
    estimation_method: Literal["fft", "stft", "auto"] = "auto",
    freq_band_hz: tuple[float, float] = (0.1, 0.5),
    verbose: bool = True,
) -> PipelineResult:
    """
    Execute the full CSI processing pipeline (Stages 1–5).

    Parameters
    ----------
    csv_path : str
        Path to the raw CSI CSV file.
    filter_config : FilterConfig or None
        Butterworth bandpass filter parameters.  Defaults to the
        respiration band (0.1 – 0.5 Hz, order 4).
    output_path : str or None
        If provided, the filtered CSI data is saved here as a CSV.
    subcarrier_ids : list[int] or None
        If provided, only these subcarrier indices are processed.
    extraction_method : {'pca', 'mean'}
        Subcarrier fusion strategy for Stage 4.
    estimation_method : {'fft', 'stft', 'auto'}
        Respiration-rate estimation strategy for Stage 5.
    freq_band_hz : tuple[float, float]
        ``(low, high)`` frequency band in Hz for Stage 5 peak-picking.
    verbose : bool
        Print timing and progress information to stdout.

    Returns
    -------
    PipelineResult
        All intermediate artefacts and the final respiration estimate.
    """
    t_start = time.perf_counter()

    # ------------------------------------------------------------------ #
    # Stage 1 – Data ingestion                                             #
    # ------------------------------------------------------------------ #
    _log(f"[Stage 1] Loading CSI data from: {csv_path}", verbose)
    raw_frame = load_csv(csv_path, subcarrier_ids=subcarrier_ids)
    _log(
        f"          Loaded {raw_frame.n_samples} samples × "
        f"{raw_frame.n_subcarriers} subcarriers | "
        f"fs ≈ {raw_frame.fs_hz:.1f} Hz",
        verbose,
    )

    # ------------------------------------------------------------------ #
    # Stage 2 – Bandpass filter                                            #
    # ------------------------------------------------------------------ #
    if filter_config is None:
        filter_config = FilterConfig()

    _log(
        f"[Stage 2] Applying Butterworth bandpass filter "
        f"({filter_config.lowcut_hz}–{filter_config.highcut_hz} Hz, "
        f"order {filter_config.order})",
        verbose,
    )
    filtered_frame = filter_csi_frame(raw_frame, filter_config)

    # ------------------------------------------------------------------ #
    # Stage 3 – (Optional) export                                          #
    # ------------------------------------------------------------------ #
    if output_path is not None:
        _log(f"[Stage 3] Writing filtered data → {output_path}", verbose)
        _write_frame_csv(filtered_frame, output_path)

    # ------------------------------------------------------------------ #
    # Stage 4 – Feature extraction                                         #
    # ------------------------------------------------------------------ #
    _log(
        f"[Stage 4] Extracting features via '{extraction_method}' fusion "
        f"across {filtered_frame.n_subcarriers} subcarriers",
        verbose,
    )
    extraction = extract_features(filtered_frame, method=extraction_method)
    if extraction.explained_variance_ratio is not None:
        _log(
            f"          PCA explained variance: "
            f"{extraction.explained_variance_ratio:.1%}",
            verbose,
        )

    # ------------------------------------------------------------------ #
    # Stage 5 – Respiration rate estimation                                #
    # ------------------------------------------------------------------ #
    _log(
        f"[Stage 5] Estimating respiration rate "
        f"(method='{estimation_method}', band={freq_band_hz} Hz)",
        verbose,
    )
    estimate = estimate_respiration(
        extraction.signal,
        fs_hz=extraction.fs_hz,
        freq_band_hz=freq_band_hz,
        method=estimation_method,
    )
    _log(
        f"          ► Estimated rate : {estimate.rate_bpm:.1f} BPM "
        f"({estimate.rate_hz:.3f} Hz)",
        verbose,
    )
    _log(f"          ► Confidence    : {estimate.confidence:.1f}", verbose)

    elapsed = (time.perf_counter() - t_start) * 1000.0
    _log(f"Pipeline complete in {elapsed:.1f} ms.", verbose)

    return PipelineResult(
        raw_frame=raw_frame,
        filtered_frame=filtered_frame,
        extraction=extraction,
        estimate=estimate,
        elapsed_ms=elapsed,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _log(msg: str, verbose: bool) -> None:
    """Print a log message when verbose mode is enabled."""
    if verbose:
        print(msg)


def _write_frame_csv(frame: CSIFrame, output_path: str) -> None:
    """
    Serialise a :class:`~pipeline.ingestion.CSIFrame` back to a tidy
    long-format CSV file.

    The output schema matches the input expected by :func:`load_csv`, so
    the processed file can be round-tripped through the pipeline.

    Uses NumPy/Pandas vectorisation to avoid slow Python-level nested loops.

    Parameters
    ----------
    frame : CSIFrame
        Filtered (or any) CSIFrame to serialise.
    output_path : str
        Destination path; intermediate directories are created if absent.
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    T = frame.n_samples
    K = frame.n_subcarriers

    # Build vectorised columns in row-major (time-outer, subcarrier-inner)
    # layout: ts_col[i*K + j] = timestamps[i], sub_col[i*K + j] = sub_indices[j]
    ts_col = np.repeat(frame.timestamps, K)           # each ts repeated K times
    sub_col = np.tile(frame.subcarrier_indices, T)    # sub_indices tiled T times
    amp_col = frame.amplitude.ravel()                 # row-major: time outer
    phase_col = frame.phase.ravel()

    df = pd.DataFrame(
        {
            "timestamp_s": ts_col,
            "subcarrier_idx": sub_col,
            "amplitude": amp_col,
            "phase_rad": phase_col,
        }
    )
    df.to_csv(output_path, index=False)
    print(f"[processor] Saved {len(df):,} rows → {output_path}")


# ---------------------------------------------------------------------------
# Dual-vital pipeline (Phase 3)
# ---------------------------------------------------------------------------

@dataclass
class DualVitalResult:
    """
    Bundle of all artefacts produced by :func:`run_dual_pipeline`.

    Attributes
    ----------
    raw_frame : CSIFrame
        Un-filtered CSI data as loaded from disk.
    resp_filtered_frame : CSIFrame
        Respiratory-band filtered CSI data.
    cardiac_filtered_frame : CSIFrame
        Cardiac-band filtered CSI data (after harmonic notch suppression).
    resp_extraction : ExtractionResult
        Fused 1-D respiratory signal.
    cardiac_extraction : ExtractionResult
        Fused 1-D cardiac signal (phase-domain).
    resp_estimate : RespirationEstimate
        Respiration rate estimate (BPM).
    cardiac_estimate : RespirationEstimate
        Heart rate estimate (BPM).
    elapsed_ms : float
        Wall-clock time for the full dual pipeline run in milliseconds.
    """

    raw_frame: CSIFrame
    resp_filtered_frame: CSIFrame
    cardiac_filtered_frame: CSIFrame
    resp_extraction: ExtractionResult
    cardiac_extraction: ExtractionResult
    resp_estimate: RespirationEstimate
    cardiac_estimate: RespirationEstimate
    elapsed_ms: float

    def __repr__(self) -> str:
        return (
            f"DualVitalResult("
            f"resp={self.resp_estimate.rate_bpm:.1f} BPM, "
            f"heart={self.cardiac_estimate.rate_bpm:.1f} BPM, "
            f"elapsed={self.elapsed_ms:.0f} ms)"
        )


def run_dual_pipeline(
    csv_path: str,
    resp_filter_config: Optional[FilterConfig] = None,
    cardiac_filter_config: Optional[CardiacFilterConfig] = None,
    output_path: Optional[str] = None,
    subcarrier_ids: Optional[list[int]] = None,
    extraction_method: Literal["pca", "mean"] = "pca",
    estimation_method: Literal["fft", "stft", "auto"] = "auto",
    resp_freq_band_hz: tuple[float, float] = (0.1, 0.5),
    cardiac_freq_band_hz: tuple[float, float] = (0.8, 2.5),
    notch_harmonics: int = 4,
    verbose: bool = True,
) -> DualVitalResult:
    """
    Execute the full dual-vital CSI pipeline: respiratory + cardiac estimation.

    This extends :func:`run_pipeline` with a parallel cardiac processing branch
    that:

    1. Applies a cardiac-band Butterworth filter (0.8 – 2.5 Hz by default).
    2. Applies harmonic notch filters at the detected breathing frequency to
       suppress breathing artefacts from the cardiac band.
    3. Extracts a 1-D cardiac signal using phase-domain PCA fusion.
    4. Estimates heart rate using the same confidence-gated FFT/STFT approach.

    Parameters
    ----------
    csv_path : str
        Path to the raw CSI CSV file.
    resp_filter_config : FilterConfig or None
        Respiratory Butterworth bandpass parameters.
    cardiac_filter_config : CardiacFilterConfig or None
        Cardiac Butterworth bandpass parameters.
    output_path : str or None
        If provided, the respiratory-filtered CSI data is saved here.
    subcarrier_ids : list[int] or None
        Subset of subcarrier indices to process.
    extraction_method : {'pca', 'mean'}
        Subcarrier fusion strategy.
    estimation_method : {'fft', 'stft', 'auto'}
        Rate estimation strategy (same for both vital signs).
    resp_freq_band_hz : tuple[float, float]
        Search band for respiratory peak-picking (Hz).
    cardiac_freq_band_hz : tuple[float, float]
        Search band for cardiac peak-picking (Hz).
    notch_harmonics : int
        Number of breathing harmonics to notch from the cardiac band.
    verbose : bool
        Print progress to stdout.

    Returns
    -------
    DualVitalResult
    """
    t_start = time.perf_counter()

    # ------------------------------------------------------------------ #
    # Stage 1 – Data ingestion                                             #
    # ------------------------------------------------------------------ #
    _log(f"[Stage 1] Loading CSI data from: {csv_path}", verbose)
    raw_frame = load_csv(csv_path, subcarrier_ids=subcarrier_ids)
    _log(
        f"          Loaded {raw_frame.n_samples} samples × "
        f"{raw_frame.n_subcarriers} subcarriers | "
        f"fs ≈ {raw_frame.fs_hz:.1f} Hz",
        verbose,
    )

    # ------------------------------------------------------------------ #
    # Stage 2a – Respiratory bandpass filter                               #
    # ------------------------------------------------------------------ #
    if resp_filter_config is None:
        resp_filter_config = FilterConfig()

    _log(
        f"[Stage 2a] Respiratory bandpass filter "
        f"({resp_filter_config.lowcut_hz}–{resp_filter_config.highcut_hz} Hz, "
        f"order {resp_filter_config.order})",
        verbose,
    )
    resp_filtered = filter_csi_frame(raw_frame, resp_filter_config)

    # ------------------------------------------------------------------ #
    # Stage 3 – (Optional) export                                          #
    # ------------------------------------------------------------------ #
    if output_path is not None:
        _log(f"[Stage 3] Writing respiratory-filtered data → {output_path}", verbose)
        _write_frame_csv(resp_filtered, output_path)

    # ------------------------------------------------------------------ #
    # Stage 4a – Respiratory feature extraction                            #
    # ------------------------------------------------------------------ #
    _log(
        f"[Stage 4a] Respiratory feature extraction "
        f"via '{extraction_method}' fusion",
        verbose,
    )
    resp_extraction = extract_features(resp_filtered, method=extraction_method)
    if resp_extraction.explained_variance_ratio is not None:
        _log(
            f"           PCA EVR: {resp_extraction.explained_variance_ratio:.1%}",
            verbose,
        )

    # ------------------------------------------------------------------ #
    # Stage 5a – Respiratory rate estimation                               #
    # ------------------------------------------------------------------ #
    _log(
        f"[Stage 5a] Respiratory rate estimation "
        f"(method='{estimation_method}', band={resp_freq_band_hz} Hz)",
        verbose,
    )
    resp_estimate = estimate_respiration(
        resp_extraction.signal,
        fs_hz=resp_extraction.fs_hz,
        freq_band_hz=resp_freq_band_hz,
        method=estimation_method,
    )
    _log(
        f"           ► Resp rate : {resp_estimate.rate_bpm:.1f} BPM "
        f"(confidence {resp_estimate.confidence:.1f})",
        verbose,
    )

    # ------------------------------------------------------------------ #
    # Stage 2b – Cardiac bandpass + harmonic notch                         #
    # ------------------------------------------------------------------ #
    if cardiac_filter_config is None:
        cardiac_filter_config = CardiacFilterConfig()

    _log(
        f"[Stage 2b] Cardiac bandpass filter "
        f"({cardiac_filter_config.lowcut_hz}–{cardiac_filter_config.highcut_hz} Hz) "
        f"+ harmonic notch at {resp_estimate.rate_hz:.3f} Hz × {notch_harmonics}",
        verbose,
    )
    cardiac_filtered = filter_cardiac_csi_frame(
        raw_frame,
        cardiac_config=cardiac_filter_config,
        breathing_freq_hz=resp_estimate.rate_hz,
        notch_max_harmonic=notch_harmonics,
    )

    # ------------------------------------------------------------------ #
    # Stage 4b – Cardiac feature extraction (phase-domain PCA)             #
    # ------------------------------------------------------------------ #
    _log(
        f"[Stage 4b] Cardiac feature extraction (phase-domain "
        f"'{extraction_method}' fusion)",
        verbose,
    )
    cardiac_extraction = extract_cardiac_features(
        cardiac_filtered, method=extraction_method
    )
    if cardiac_extraction.explained_variance_ratio is not None:
        _log(
            f"           PCA EVR: {cardiac_extraction.explained_variance_ratio:.1%}",
            verbose,
        )

    # ------------------------------------------------------------------ #
    # Stage 5b – Heart rate estimation                                     #
    # ------------------------------------------------------------------ #
    _log(
        f"[Stage 5b] Heart rate estimation "
        f"(method='{estimation_method}', band={cardiac_freq_band_hz} Hz)",
        verbose,
    )
    cardiac_estimate = estimate_heart_rate(
        cardiac_extraction.signal,
        fs_hz=cardiac_extraction.fs_hz,
        freq_band_hz=cardiac_freq_band_hz,
        method=estimation_method,
    )
    _log(
        f"           ► Heart rate: {cardiac_estimate.rate_bpm:.1f} BPM "
        f"(confidence {cardiac_estimate.confidence:.1f})",
        verbose,
    )

    elapsed = (time.perf_counter() - t_start) * 1000.0
    _log(f"Dual-vital pipeline complete in {elapsed:.1f} ms.", verbose)

    return DualVitalResult(
        raw_frame=raw_frame,
        resp_filtered_frame=resp_filtered,
        cardiac_filtered_frame=cardiac_filtered,
        resp_extraction=resp_extraction,
        cardiac_extraction=cardiac_extraction,
        resp_estimate=resp_estimate,
        cardiac_estimate=cardiac_estimate,
        elapsed_ms=elapsed,
    )
