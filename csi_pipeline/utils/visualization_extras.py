"""
visualization_extras.py
=======================
Additional Matplotlib helpers for Stages 4 & 5 outputs.

Functions
---------
* :func:`plot_fused_signal` – time-domain plot of the PCA/mean-fused 1-D
  breathing signal with the estimated rate annotated.
* :func:`plot_respiration_rate_over_time` – STFT time-track of per-window
  rate estimates, showing how the rate changes during the capture.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import matplotlib.pyplot as plt

from csi_pipeline.pipeline.feature_extraction import ExtractionResult
from csi_pipeline.pipeline.respiration_estimator import RespirationEstimate, STFTTrack
from csi_pipeline.utils.visualization import _save_and_show


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def plot_fused_signal(
    extraction: ExtractionResult,
    estimate: RespirationEstimate,
    show: bool = True,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Time-domain plot of the fused 1-D breathing signal.

    Overlays a reference sine wave at the estimated rate so the match
    (or mismatch) between the extracted signal and the model is immediately
    visible.

    Parameters
    ----------
    extraction : ExtractionResult
        Output of :func:`~pipeline.feature_extraction.extract_features`.
    estimate : RespirationEstimate
        Output of any estimation function; used to draw the reference sine.
    show : bool
        Call ``plt.show()`` at the end if ``True``.
    save_path : str or None
        If provided, save the figure here.

    Returns
    -------
    plt.Figure
    """
    t = extraction.timestamps
    sig = extraction.signal

    # Reference sine at the estimated rate (scaled to match signal RMS)
    ref_amp = float(np.sqrt(np.mean(sig ** 2)) * np.sqrt(2))
    ref = ref_amp * np.sin(2 * np.pi * estimate.rate_hz * t)

    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(t, sig, color="steelblue", linewidth=0.9, alpha=0.85, label="Fused signal")
    ax.plot(
        t, ref, color="crimson", linewidth=1.5, linestyle="--",
        label=f"Reference @ {estimate.rate_bpm:.1f} BPM",
    )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude (a.u.)")
    evr_str = (
        f"  (PCA EVR: {extraction.explained_variance_ratio:.1%})"
        if extraction.explained_variance_ratio is not None
        else ""
    )
    ax.set_title(
        f"Fused breathing signal – method: {extraction.method!r}{evr_str}",
        fontsize=12,
    )
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    _save_and_show(fig, save_path, show)
    return fig


def plot_respiration_rate_over_time(
    track: STFTTrack,
    show: bool = True,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot STFT-derived respiration rate as a function of time.

    Shows both the per-window rate estimate and a shaded ±1-std envelope,
    making it easy to see whether the rate is stable throughout the capture.

    Parameters
    ----------
    track : STFTTrack
        Output of :func:`~pipeline.respiration_estimator.estimate_stft`.
    show : bool
        Call ``plt.show()`` if ``True``.
    save_path : str or None
        Save path for the figure.

    Returns
    -------
    plt.Figure
    """
    fig, axes = plt.subplots(2, 1, figsize=(13, 6), sharex=True)

    # ---- Top panel: BPM over time ----------------------------------------
    ax_bpm = axes[0]
    ax_bpm.plot(
        track.times_s, track.rates_bpm,
        color="darkorange", linewidth=1.2, marker="o", markersize=3,
        label="Instantaneous rate",
    )
    median_bpm = track.summary.rate_bpm
    ax_bpm.axhline(
        median_bpm, color="darkred", linestyle="--", linewidth=1.0,
        label=f"Median: {median_bpm:.1f} BPM",
    )
    # Normal adult breathing band
    ax_bpm.axhspan(12, 20, color="lightgreen", alpha=0.2, label="Normal band (12–20 BPM)")
    ax_bpm.set_ylabel("Rate (BPM)")
    ax_bpm.set_title("STFT time-track of respiration rate", fontsize=12)
    ax_bpm.legend(loc="upper right", fontsize=9)
    ax_bpm.grid(True, alpha=0.3)

    # ---- Bottom panel: Confidence over time --------------------------------
    ax_conf = axes[1]
    ax_conf.fill_between(
        track.times_s, 1.0, track.confidences,
        where=track.confidences >= 1.0,
        color="royalblue", alpha=0.4,
    )
    ax_conf.plot(
        track.times_s, track.confidences,
        color="royalblue", linewidth=1.0,
    )
    ax_conf.axhline(1.0, color="grey", linestyle=":", linewidth=0.8)
    ax_conf.set_xlabel("Time (s)")
    ax_conf.set_ylabel("Confidence\n(peak / mean power)")
    ax_conf.grid(True, alpha=0.3)

    fig.tight_layout()
    _save_and_show(fig, save_path, show)
    return fig
