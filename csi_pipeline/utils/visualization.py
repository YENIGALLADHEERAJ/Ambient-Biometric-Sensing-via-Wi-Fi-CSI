"""
visualization.py
================
Matplotlib-based visualisation helpers for the Phase 1 CSI DSP pipeline.

All functions are *pure display* utilities: they create figures but do
not modify any pipeline state.  Each function accepts a
:class:`~pipeline.ingestion.CSIFrame` and optional keyword arguments that
map 1:1 to the corresponding Matplotlib parameters, keeping the API
minimal and discoverable.

Usage example (from a script or notebook)::

    from csi_pipeline.pipeline.ingestion import load_csv
    from csi_pipeline.pipeline.filters import FilterConfig, filter_csi_frame
    from csi_pipeline.utils.visualization import (
        plot_raw_vs_filtered,
        plot_frequency_spectrum,
        plot_subcarrier_heatmap,
    )

    raw   = load_csv("data/raw/mock_csi.csv")
    filt  = filter_csi_frame(raw, FilterConfig())

    plot_raw_vs_filtered(raw, filt, subcarrier_idx=0)
    plot_frequency_spectrum(filt, subcarrier_idx=0)
    plot_subcarrier_heatmap(filt)
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy.signal import welch

from csi_pipeline.pipeline.ingestion import CSIFrame


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def plot_raw_vs_filtered(
    raw_frame: CSIFrame,
    filtered_frame: CSIFrame,
    subcarrier_idx: int = 0,
    signal: str = "amplitude",
    show: bool = True,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Side-by-side time-domain comparison of raw and filtered CSI signals.

    Overlays both traces on a single axis with a secondary twin-x axis for
    the filtered signal so their different scales are legible.

    Parameters
    ----------
    raw_frame : CSIFrame
        Un-filtered CSI data from ingestion stage.
    filtered_frame : CSIFrame
        Band-pass filtered CSI data from filter stage.
    subcarrier_idx : int
        Which subcarrier (column index into *_frame.subcarrier_indices*) to
        plot.  Defaults to the first subcarrier.
    signal : {'amplitude', 'phase'}
        Which signal channel to visualise.
    show : bool
        Call ``plt.show()`` at the end if ``True``.
    save_path : str or None
        If provided, save the figure to this path before (optionally) showing.

    Returns
    -------
    plt.Figure
    """
    # Resolve column position from logical subcarrier index
    col_pos = _resolve_subcarrier(raw_frame, subcarrier_idx)

    # Select the correct signal matrix
    raw_signal = _get_signal(raw_frame, signal)[:, col_pos]
    filt_signal = _get_signal(filtered_frame, signal)[:, col_pos]
    t = raw_frame.timestamps

    fig, ax1 = plt.subplots(figsize=(12, 4))
    fig.suptitle(
        f"Raw vs Filtered CSI  |  Subcarrier {subcarrier_idx}  |  {signal}",
        fontsize=12,
    )

    # Raw signal on primary y-axis
    ax1.plot(t, raw_signal, color="steelblue", alpha=0.6, linewidth=0.8, label="Raw")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel(f"Raw {signal}", color="steelblue")
    ax1.tick_params(axis="y", labelcolor="steelblue")

    # Filtered signal on secondary y-axis (scale is much smaller)
    ax2 = ax1.twinx()
    ax2.plot(
        t, filt_signal, color="darkorange", linewidth=1.2, label="Filtered"
    )
    ax2.set_ylabel(f"Filtered {signal}", color="darkorange")
    ax2.tick_params(axis="y", labelcolor="darkorange")

    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

    fig.tight_layout()
    _save_and_show(fig, save_path, show)
    return fig


def plot_frequency_spectrum(
    frame: CSIFrame,
    subcarrier_idx: int = 0,
    signal: str = "amplitude",
    freq_xlim: tuple[float, float] = (0.0, 2.0),
    show: bool = True,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Welch power-spectral-density plot for a single subcarrier channel.

    Uses Welch's method (averaged periodogram) rather than a bare FFT to
    reduce spectral variance, making the respiration peak stand out more
    clearly against the noise floor.

    Parameters
    ----------
    frame : CSIFrame
        CSI data (ideally the *filtered* frame so the breathing peak is
        visible above the noise floor).
    subcarrier_idx : int
        Subcarrier column index to analyse.
    signal : {'amplitude', 'phase'}
        Which channel to analyse.
    freq_xlim : tuple[float, float]
        Frequency axis limits in Hz.  Default shows up to 2 Hz which
        comfortably covers the breathing band.
    show : bool
        Call ``plt.show()`` at the end if ``True``.
    save_path : str or None
        If provided, save the figure to this path.

    Returns
    -------
    plt.Figure
    """
    col_pos = _resolve_subcarrier(frame, subcarrier_idx)
    sig = _get_signal(frame, signal)[:, col_pos]

    # Welch PSD – nperseg chosen to give ~0.01 Hz frequency resolution
    nperseg = min(len(sig), max(256, int(frame.fs_hz / 0.01)))
    freqs, psd = welch(sig, fs=frame.fs_hz, nperseg=nperseg)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.semilogy(freqs, psd, color="royalblue", linewidth=1.0)
    ax.axvspan(0.2, 0.3, color="salmon", alpha=0.3, label="Breathing band (0.2–0.3 Hz)")
    ax.set_xlim(*freq_xlim)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Power Spectral Density")
    ax.set_title(
        f"Welch PSD  |  Subcarrier {subcarrier_idx}  |  {signal}", fontsize=12
    )
    ax.legend()
    ax.xaxis.set_minor_locator(mticker.MultipleLocator(0.05))
    ax.grid(True, which="both", alpha=0.3)

    fig.tight_layout()
    _save_and_show(fig, save_path, show)
    return fig


def plot_subcarrier_heatmap(
    frame: CSIFrame,
    signal: str = "amplitude",
    show: bool = True,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Heatmap of the filtered CSI signal across all subcarriers over time.

    The colour axis uses a symmetric colour map centred at zero so that
    positive and negative deviations from baseline are equally visible.

    Parameters
    ----------
    frame : CSIFrame
        CSI data to visualise (usually the filtered frame).
    signal : {'amplitude', 'phase'}
        Which channel to display.
    show : bool
        Call ``plt.show()`` if ``True``.
    save_path : str or None
        Save path for the figure.

    Returns
    -------
    plt.Figure
    """
    matrix = _get_signal(frame, signal)  # shape (T, K)
    t = frame.timestamps
    sub_labels = frame.subcarrier_indices

    # Symmetric colour scale: max absolute value across the matrix
    vmax = np.nanpercentile(np.abs(matrix), 99)

    fig, ax = plt.subplots(figsize=(14, 5))
    img = ax.imshow(
        matrix.T,                  # transpose → rows=subcarriers, cols=time
        aspect="auto",
        origin="lower",
        extent=[t[0], t[-1], sub_labels[0] - 0.5, sub_labels[-1] + 0.5],
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
    )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Subcarrier index")
    ax.set_title(f"CSI {signal} heatmap (all subcarriers)", fontsize=12)
    plt.colorbar(img, ax=ax, label=signal)

    fig.tight_layout()
    _save_and_show(fig, save_path, show)
    return fig


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _resolve_subcarrier(frame: CSIFrame, subcarrier_idx: int) -> int:
    """
    Map a logical subcarrier index to a column position in the matrix.

    Parameters
    ----------
    frame : CSIFrame
    subcarrier_idx : int
        The *value* in ``frame.subcarrier_indices`` (not the positional index).

    Returns
    -------
    int
        Column position.

    Raises
    ------
    ValueError
        If ``subcarrier_idx`` is not present in the frame.
    """
    positions = np.where(frame.subcarrier_indices == subcarrier_idx)[0]
    if len(positions) == 0:
        raise ValueError(
            f"Subcarrier {subcarrier_idx} not found in frame.  "
            f"Available: {list(frame.subcarrier_indices)}"
        )
    return int(positions[0])


def _get_signal(frame: CSIFrame, signal: str) -> np.ndarray:
    """Return the amplitude or phase matrix from a CSIFrame."""
    if signal == "amplitude":
        return frame.amplitude
    if signal == "phase":
        return frame.phase
    raise ValueError(f"signal must be 'amplitude' or 'phase', got '{signal}'.")


def _save_and_show(
    fig: plt.Figure, save_path: Optional[str], show: bool
) -> None:
    """Save figure to disk and/or call plt.show()."""
    if save_path is not None:
        import os
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[visualization] Figure saved → {save_path}")
    if show:
        plt.show()
