"""
filters.py
==========
DSP filter implementations for the Wi-Fi CSI biometric sensing pipeline.

Responsibilities
----------------
* Design and apply a Butterworth bandpass filter tuned to the human
  respiration band (0.1 – 0.5 Hz by default; configurable).
* Operate on 2-D NumPy arrays (time × subcarrier) so the same filter
  logic is applied identically to every subcarrier without looping.
* Expose thin wrappers that accept/return :class:`~pipeline.ingestion.CSIFrame`
  objects so the processor module only has to deal with high-level types.

Why Butterworth?
----------------
A Butterworth filter has a *maximally flat* passband (no ripple) at the
cost of a slower roll-off compared to Chebyshev or elliptic designs.
For respiration-rate estimation we care more about minimal passband
distortion than steep rejection, making Butterworth the natural choice.

Filter design choices
---------------------
* We use ``sosfilt`` (second-order sections) rather than the older
  ``lfilter`` / ``filtfilt`` API to improve numerical stability for
  high-order filters.
* ``filtfilt`` (zero-phase, bidirectional) is used so that the breathing
  waveform is not phase-shifted relative to the original timestamps.
  This is safe because Phase 1 is offline (batch) processing.
* The Nyquist check raises a clear error rather than silently clipping
  cutoffs, because a mis-specified filter is one of the most common DSP
  bugs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.signal import butter, sosfiltfilt

from csi_pipeline.pipeline.ingestion import CSIFrame


# ---------------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------------

@dataclass
class FilterConfig:
    """
    Parameters that fully specify the Butterworth bandpass filter.

    Attributes
    ----------
    lowcut_hz : float
        Lower −3 dB cutoff frequency (Hz).  Must be > 0.
    highcut_hz : float
        Upper −3 dB cutoff frequency (Hz).  Must be < Nyquist.
    order : int
        Filter order.  Higher order → steeper roll-off but more ringing
        and numerical sensitivity.  4–6 is a good range for this task.
    """

    lowcut_hz: float = 0.1   # below normal breathing range
    highcut_hz: float = 0.5  # above normal breathing range
    order: int = 4


# ---------------------------------------------------------------------------
# Filter design
# ---------------------------------------------------------------------------

def design_bandpass_filter(config: FilterConfig, fs_hz: float) -> np.ndarray:
    """
    Design a Butterworth bandpass filter and return its SOS representation.

    Using the second-order sections (SOS) form avoids the numerical
    instability that can arise when converting to polynomial (b, a) form
    for filters with order > ~8 or with very low normalised cutoff
    frequencies.

    Parameters
    ----------
    config : FilterConfig
        Cutoff frequencies and filter order.
    fs_hz : float
        Sampling frequency of the signal to be filtered (Hz).

    Returns
    -------
    np.ndarray
        SOS matrix (shape ``[n_sections, 6]``) ready for use with
        :func:`scipy.signal.sosfiltfilt`.

    Raises
    ------
    ValueError
        If the cutoff frequencies are outside the valid range
        ``(0, Nyquist)`` or if ``lowcut_hz >= highcut_hz``.
    """
    nyquist = fs_hz / 2.0

    if config.lowcut_hz <= 0:
        raise ValueError(
            f"lowcut_hz must be > 0 Hz, got {config.lowcut_hz}."
        )
    if config.highcut_hz >= nyquist:
        raise ValueError(
            f"highcut_hz ({config.highcut_hz} Hz) must be < Nyquist "
            f"({nyquist} Hz) for fs={fs_hz} Hz."
        )
    if config.lowcut_hz >= config.highcut_hz:
        raise ValueError(
            f"lowcut_hz ({config.lowcut_hz}) must be < highcut_hz "
            f"({config.highcut_hz})."
        )

    # Normalise cutoffs to [0, 1] where 1.0 == Nyquist
    low_norm = config.lowcut_hz / nyquist
    high_norm = config.highcut_hz / nyquist

    # butter() with output='sos' returns second-order sections directly
    sos = butter(config.order, [low_norm, high_norm], btype="bandpass", output="sos")
    return sos


# ---------------------------------------------------------------------------
# Signal filtering
# ---------------------------------------------------------------------------

def apply_bandpass_filter(
    signal_matrix: np.ndarray,
    sos: np.ndarray,
) -> np.ndarray:
    """
    Apply a pre-designed SOS bandpass filter to a 2-D signal matrix.

    The filter is applied independently to each column (subcarrier) using
    ``sosfiltfilt``, which performs zero-phase (bidirectional) filtering.
    Zero-phase filtering preserves the temporal alignment of the breathing
    waveform, which is critical for any downstream frequency estimation.

    Parameters
    ----------
    signal_matrix : np.ndarray, shape (T, K)
        2-D array where rows are time samples and columns are subcarriers.
    sos : np.ndarray
        Second-order sections matrix from :func:`design_bandpass_filter`.

    Returns
    -------
    np.ndarray, shape (T, K)
        Filtered signal matrix.  NaN columns (all-NaN subcarriers) are
        returned as-is rather than raising.

    Notes
    -----
    ``sosfiltfilt`` requires the signal length to be at least
    ``3 * (2 * order + 1)`` samples.  For very short captures the
    function will raise a ``ValueError``; the caller should ensure
    sufficient data.
    """
    filtered = np.empty_like(signal_matrix)

    for col_idx in range(signal_matrix.shape[1]):
        column = signal_matrix[:, col_idx]

        # Skip entirely-NaN columns (can appear in sparse captures)
        if np.all(np.isnan(column)):
            filtered[:, col_idx] = column
            continue

        # sosfiltfilt applies the filter forwards then backwards to
        # achieve zero phase shift and double the effective filter order.
        filtered[:, col_idx] = sosfiltfilt(sos, column)

    return filtered


# ---------------------------------------------------------------------------
# High-level convenience wrapper
# ---------------------------------------------------------------------------

def filter_csi_frame(
    frame: CSIFrame,
    config: Optional[FilterConfig] = None,
) -> CSIFrame:
    """
    Apply a Butterworth bandpass filter to both amplitude and phase of a
    :class:`~pipeline.ingestion.CSIFrame` and return a new filtered frame.

    This is the primary entry point used by
    :mod:`~pipeline.processor`.

    Parameters
    ----------
    frame : CSIFrame
        Loaded CSI data (output of :func:`~pipeline.ingestion.load_csv`).
    config : FilterConfig or None
        Filter parameters.  Defaults to ``FilterConfig()`` (0.1 – 0.5 Hz,
        order 4) if not provided.

    Returns
    -------
    CSIFrame
        New :class:`CSIFrame` with filtered ``amplitude`` and ``phase``
        arrays.  All other fields are copied from the input frame.
    """
    if config is None:
        config = FilterConfig()

    # Design once, apply to both amplitude and phase matrices
    sos = design_bandpass_filter(config, frame.fs_hz)

    filtered_amplitude = apply_bandpass_filter(frame.amplitude, sos)
    filtered_phase = apply_bandpass_filter(frame.phase, sos)

    return CSIFrame(
        timestamps=frame.timestamps.copy(),
        subcarrier_indices=frame.subcarrier_indices.copy(),
        amplitude=filtered_amplitude,
        phase=filtered_phase,
        fs_hz=frame.fs_hz,
        source_path=frame.source_path,
    )
