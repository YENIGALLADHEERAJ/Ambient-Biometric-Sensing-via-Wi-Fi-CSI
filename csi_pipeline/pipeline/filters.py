"""
filters.py
==========
DSP filter implementations for the Wi-Fi CSI biometric sensing pipeline.

Responsibilities
----------------
* Design and apply a Butterworth bandpass filter tuned to the human
  respiration band (0.1 – 0.5 Hz by default; configurable).
* Design and apply a Butterworth bandpass filter tuned to the cardiac
  (heartbeat) band (0.8 – 2.5 Hz by default; configurable).
* Apply comb notch filters at breathing harmonics before cardiac extraction
  to suppress breathing artefacts that bleed into the cardiac band.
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

Harmonic suppression
--------------------
Breathing at f_b generates harmonics at 2·f_b, 3·f_b, … that can overlap
the cardiac band (0.8 – 2.5 Hz for f_b = 0.25 Hz: harmonic at 0.75 Hz is
just below, but for f_b approaching 0.4 Hz, the 2nd harmonic at 0.8 Hz
falls inside the cardiac band).  :func:`apply_harmonic_notch_filter` places
narrow IIR notch filters (``iirnotch``) at each detected harmonic up to a
configurable maximum harmonic order, removing the breathing artefacts before
cardiac estimation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from scipy.signal import butter, iirnotch, sosfiltfilt, sosfilt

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


@dataclass
class CardiacFilterConfig:
    """
    Parameters for the cardiac (heartbeat) bandpass filter.

    Attributes
    ----------
    lowcut_hz : float
        Lower −3 dB cutoff frequency (Hz).  Default 0.8 Hz (48 BPM).
    highcut_hz : float
        Upper −3 dB cutoff frequency (Hz).  Default 2.5 Hz (150 BPM).
    order : int
        Filter order.  4 is recommended to balance roll-off and stability.
    """

    lowcut_hz: float = 0.8   # 48 BPM minimum
    highcut_hz: float = 2.5  # 150 BPM maximum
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


def design_cardiac_bandpass_filter(
    config: CardiacFilterConfig, fs_hz: float
) -> np.ndarray:
    """
    Design a Butterworth bandpass filter for the cardiac band and return SOS.

    This is the cardiac-specific analogue of :func:`design_bandpass_filter`.

    Parameters
    ----------
    config : CardiacFilterConfig
        Cardiac band cutoff frequencies and filter order.
    fs_hz : float
        Sampling frequency of the signal to be filtered (Hz).

    Returns
    -------
    np.ndarray
        SOS matrix ready for use with :func:`scipy.signal.sosfiltfilt`.

    Raises
    ------
    ValueError
        If the cutoff frequencies are outside the valid range or inverted.
    """
    # Re-use the respiratory FilterConfig validation logic
    proxy = FilterConfig(
        lowcut_hz=config.lowcut_hz,
        highcut_hz=config.highcut_hz,
        order=config.order,
    )
    return design_bandpass_filter(proxy, fs_hz)


def design_harmonic_notch_filters(
    fundamental_hz: float,
    fs_hz: float,
    max_harmonic: int = 4,
    quality_factor: float = 30.0,
) -> List[np.ndarray]:
    """
    Design a series of IIR notch filters at harmonics of a fundamental frequency.

    Used to suppress breathing harmonics (f_b, 2·f_b, 3·f_b, …) from the
    cardiac-band signal before estimating heart rate.

    Parameters
    ----------
    fundamental_hz : float
        Fundamental frequency whose harmonics should be notched (Hz).
        This is the estimated breathing frequency.
    fs_hz : float
        Sampling frequency (Hz).
    max_harmonic : int
        Highest harmonic to notch.  For fundamental = 0.25 Hz and
        max_harmonic = 4, notches are placed at 0.25, 0.5, 0.75, 1.0 Hz.
        Only harmonics below Nyquist are included.
    quality_factor : float
        Quality factor Q = f_notch / Δf of each notch filter.  Higher Q
        means narrower notch (less distortion of nearby frequencies).
        Default 30 gives a very narrow notch (~0.03 Hz wide at 1 Hz).

    Returns
    -------
    list[np.ndarray]
        One SOS matrix per harmonic that falls below Nyquist.

    Notes
    -----
    Each notch is applied sequentially in :func:`apply_harmonic_notch_filter`.
    The filters are designed using ``scipy.signal.iirnotch`` which returns
    (b, a) polynomial coefficients; we convert to SOS via
    ``scipy.signal.tf2sos`` for numerical stability.
    """
    from scipy.signal import tf2sos

    nyquist = fs_hz / 2.0
    sos_list: List[np.ndarray] = []

    for n in range(1, max_harmonic + 1):
        f_notch = n * fundamental_hz
        if f_notch >= nyquist:
            break
        b, a = iirnotch(f_notch, quality_factor, fs=fs_hz)
        sos_list.append(tf2sos(b, a))

    return sos_list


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


def apply_harmonic_notch_filter(
    signal_matrix: np.ndarray,
    sos_list: List[np.ndarray],
) -> np.ndarray:
    """
    Apply a sequence of notch filters to a 2-D signal matrix.

    Each notch SOS in ``sos_list`` is applied sequentially (forward-backward)
    to every column.  The order of notches does not matter for the final
    frequency response because notch filters are approximately linear-phase
    and non-overlapping.

    Parameters
    ----------
    signal_matrix : np.ndarray, shape (T, K)
        Signal to be notch-filtered (typically the cardiac-band filtered
        output of the full-band filter).
    sos_list : list[np.ndarray]
        Sequence of SOS notch filter matrices as returned by
        :func:`design_harmonic_notch_filters`.

    Returns
    -------
    np.ndarray, shape (T, K)
        Signal with breathing harmonics suppressed.
    """
    if not sos_list:
        return signal_matrix.copy()

    result = signal_matrix.copy()
    for sos in sos_list:
        for col_idx in range(result.shape[1]):
            column = result[:, col_idx]
            if np.all(np.isnan(column)):
                continue
            result[:, col_idx] = sosfiltfilt(sos, column)
    return result


# ---------------------------------------------------------------------------
# High-level convenience wrappers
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


def filter_cardiac_csi_frame(
    frame: CSIFrame,
    cardiac_config: Optional[CardiacFilterConfig] = None,
    breathing_freq_hz: Optional[float] = None,
    notch_max_harmonic: int = 4,
    notch_quality_factor: float = 30.0,
) -> CSIFrame:
    """
    Apply cardiac-band Butterworth + optional breathing harmonic notch filters.

    Produces a :class:`CSIFrame` whose amplitude and phase contain only
    the cardiac-frequency content, with breathing harmonics suppressed.

    The processing chain is::

        raw frame
          → Butterworth bandpass (cardiac band)
          → harmonic notch (breathing f_b, 2·f_b, 3·f_b, …)  [if breathing_freq_hz given]
          → cardiac CSIFrame

    Parameters
    ----------
    frame : CSIFrame
        Raw or minimally processed CSI frame.
    cardiac_config : CardiacFilterConfig or None
        Cardiac band specification.  Defaults to 0.8 – 2.5 Hz, order 4.
    breathing_freq_hz : float or None
        Estimated breathing fundamental frequency (Hz).  When provided,
        notch filters are placed at its harmonics to suppress artefacts.
        When ``None``, no notch filtering is performed.
    notch_max_harmonic : int
        Highest harmonic order to notch (passed to
        :func:`design_harmonic_notch_filters`).
    notch_quality_factor : float
        Quality factor Q of each notch filter (higher = narrower notch).

    Returns
    -------
    CSIFrame
        New :class:`CSIFrame` with cardiac-band filtered amplitude/phase.
    """
    if cardiac_config is None:
        cardiac_config = CardiacFilterConfig()

    # Step 1: cardiac Butterworth bandpass
    sos_cardiac = design_cardiac_bandpass_filter(cardiac_config, frame.fs_hz)
    cardiac_amplitude = apply_bandpass_filter(frame.amplitude, sos_cardiac)
    cardiac_phase = apply_bandpass_filter(frame.phase, sos_cardiac)

    # Step 2: harmonic notch suppression of breathing artefacts
    if breathing_freq_hz is not None and breathing_freq_hz > 0.0:
        sos_notches = design_harmonic_notch_filters(
            fundamental_hz=breathing_freq_hz,
            fs_hz=frame.fs_hz,
            max_harmonic=notch_max_harmonic,
            quality_factor=notch_quality_factor,
        )
        cardiac_amplitude = apply_harmonic_notch_filter(cardiac_amplitude, sos_notches)
        cardiac_phase = apply_harmonic_notch_filter(cardiac_phase, sos_notches)

    return CSIFrame(
        timestamps=frame.timestamps.copy(),
        subcarrier_indices=frame.subcarrier_indices.copy(),
        amplitude=cardiac_amplitude,
        phase=cardiac_phase,
        fs_hz=frame.fs_hz,
        source_path=frame.source_path,
    )
