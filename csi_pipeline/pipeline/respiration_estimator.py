"""
respiration_estimator.py
========================
Stage 5 of the Wi-Fi CSI biometric sensing pipeline: respiration-rate
estimation.

Responsibilities
----------------
* Accept the fused 1-D breathing signal produced by the feature-extraction
  stage and return an estimated respiration rate in both Hz and breaths per
  minute (BPM).
* Provide two complementary estimation approaches:
    1. **FFT peak-picking** – fast, accurate for stationary (constant-rate)
       breathing.  Finds the dominant spectral peak within the physiological
       breathing band (default 0.1 – 0.5 Hz).
    2. **STFT sliding-window** – tracks slowly varying rates over time.
       Returns a time-indexed sequence of instantaneous rate estimates,
       which can be averaged for a single summary value.
* Compute a confidence score (peak-to-mean ratio in the breathing band)
  that indicates how clearly a single rate dominates the spectrum.

Physiological reference
-----------------------
Normal adult respiration rate:  12 – 20 breaths per minute (0.20 – 0.33 Hz).
Slow / deep breathing:           6 – 12 bpm  (0.10 – 0.20 Hz).
Elevated rate (light exercise):  20 – 30 bpm (0.33 – 0.50 Hz).

Design notes
------------
* Only NumPy and SciPy are required; no external ML libraries.
* The STFT uses ``scipy.signal.stft`` with a Hann window.  Overlap is set to
  75 % to provide dense temporal tracking while still averaging over several
  breathing cycles per window.
* Both methods operate solely within the specified ``freq_band_hz`` so that
  out-of-band artefacts (e.g. heart-rate harmonics above 0.5 Hz) cannot
  contaminate the estimate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.signal import stft


# ---------------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------------

@dataclass
class RespirationEstimate:
    """
    Single-number summary of an estimated respiration rate.

    Attributes
    ----------
    rate_hz : float
        Dominant respiration frequency in Hz.
    rate_bpm : float
        Respiration rate in breaths per minute (= rate_hz × 60).
    confidence : float
        Ratio of the peak spectral power to the mean spectral power within
        ``freq_band_hz``.  Higher is better; values > 5 indicate a clear
        dominant peak.
    method : str
        Estimation method used: ``'fft'`` or ``'stft'``.
    freq_band_hz : tuple[float, float]
        The (lowcut, highcut) search band in Hz.
    """

    rate_hz: float
    rate_bpm: float
    confidence: float
    method: str
    freq_band_hz: tuple[float, float]

    def __repr__(self) -> str:
        return (
            f"RespirationEstimate("
            f"rate={self.rate_bpm:.1f} BPM / {self.rate_hz:.3f} Hz, "
            f"confidence={self.confidence:.1f}, "
            f"method={self.method!r})"
        )


@dataclass
class STFTTrack:
    """
    Time-resolved respiration-rate estimates from the STFT method.

    Attributes
    ----------
    times_s : np.ndarray, shape (M,)
        Centre time of each analysis window (seconds).
    rates_hz : np.ndarray, shape (M,)
        Instantaneous respiration-rate estimate per window (Hz).
    rates_bpm : np.ndarray, shape (M,)
        Same estimates in breaths per minute.
    confidences : np.ndarray, shape (M,)
        Per-window peak-to-mean ratio.
    summary : RespirationEstimate
        Aggregate summary computed from the median of ``rates_hz``.
    """

    times_s: np.ndarray
    rates_hz: np.ndarray
    rates_bpm: np.ndarray
    confidences: np.ndarray
    summary: RespirationEstimate = field(init=False)

    def __post_init__(self) -> None:
        median_hz = float(np.median(self.rates_hz))
        median_conf = float(np.median(self.confidences))
        self.summary = RespirationEstimate(
            rate_hz=median_hz,
            rate_bpm=median_hz * 60.0,
            confidence=median_conf,
            method="stft",
            freq_band_hz=(float(self.rates_hz.min()), float(self.rates_hz.max())),
        )

    def __repr__(self) -> str:
        return (
            f"STFTTrack(n_windows={len(self.times_s)}, "
            f"median_rate={self.summary.rate_bpm:.1f} BPM)"
        )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def estimate_fft(
    signal: np.ndarray,
    fs_hz: float,
    freq_band_hz: tuple[float, float] = (0.1, 0.5),
) -> RespirationEstimate:
    """
    Estimate respiration rate via FFT peak-picking.

    Computes the one-sided power spectrum of the (zero-padded) input signal
    and returns the frequency bin with the highest power within
    ``freq_band_hz``.

    Parameters
    ----------
    signal : np.ndarray, shape (T,)
        Zero-mean 1-D breathing signal (output of feature extraction).
    fs_hz : float
        Sampling frequency in Hz.
    freq_band_hz : tuple[float, float]
        ``(low, high)`` search band in Hz.  Only bins within this range are
        considered during peak-picking.

    Returns
    -------
    RespirationEstimate

    Raises
    ------
    ValueError
        If the signal is too short to resolve the target breathing band.
    """
    low_hz, high_hz = freq_band_hz
    n = len(signal)

    # Minimum length: at least one full cycle at the lowest frequency in the
    # search band.  This guarantees at least one FFT bin within the band.
    min_samples = int(fs_hz / low_hz)
    if n < min_samples:
        raise ValueError(
            f"Signal length ({n} samples = {n / fs_hz:.1f} s) is too short to "
            f"resolve the breathing band ({low_hz}–{high_hz} Hz).  "
            f"Need ≥ {min_samples} samples ({min_samples / fs_hz:.0f} s at {fs_hz} Hz)."
        )

    # Zero-pad to the next power of 2 for faster FFT (optional but common)
    nfft = _next_pow2(n)

    # Apply a Hann window to reduce spectral leakage
    window = np.hanning(n)
    windowed = signal * window

    # One-sided power spectrum
    fft_vals = np.abs(np.fft.rfft(windowed, n=nfft)) ** 2
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs_hz)

    # Restrict to the breathing band
    band_mask = (freqs >= low_hz) & (freqs <= high_hz)
    if not np.any(band_mask):
        raise ValueError(
            f"No FFT bins fall within the specified band "
            f"{low_hz}–{high_hz} Hz for fs={fs_hz} Hz."
        )

    band_power = fft_vals[band_mask]
    band_freqs = freqs[band_mask]

    # Peak frequency
    peak_idx = int(np.argmax(band_power))
    peak_hz = float(band_freqs[peak_idx])

    # Confidence: peak power / mean band power
    confidence = float(band_power[peak_idx] / (band_power.mean() + 1e-12))

    return RespirationEstimate(
        rate_hz=peak_hz,
        rate_bpm=peak_hz * 60.0,
        confidence=confidence,
        method="fft",
        freq_band_hz=freq_band_hz,
    )


def estimate_stft(
    signal: np.ndarray,
    fs_hz: float,
    freq_band_hz: tuple[float, float] = (0.1, 0.5),
    window_s: float = 20.0,
    overlap_fraction: float = 0.75,
) -> STFTTrack:
    """
    Track time-varying respiration rate via STFT peak-picking.

    Divides the signal into overlapping windows, computes the power
    spectrum of each window, and picks the peak frequency within the
    breathing band.  This captures slowly varying breathing rates (e.g.
    a subject transitioning from rest to light activity).

    Parameters
    ----------
    signal : np.ndarray, shape (T,)
        Zero-mean 1-D breathing signal.
    fs_hz : float
        Sampling frequency (Hz).
    freq_band_hz : tuple[float, float]
        Frequency search band (Hz).
    window_s : float
        STFT analysis window duration in seconds.  Longer windows give
        better frequency resolution at the cost of temporal resolution.
        Default 20 s resolves ≈ 0.05 Hz, which is sufficient to distinguish
        individual breaths.
    overlap_fraction : float
        Fraction of the window that overlaps between consecutive frames
        (0 = no overlap, 1 = full overlap).  Default 0.75 gives 4 output
        frames per window length.

    Returns
    -------
    STFTTrack
        Per-window rate estimates and an aggregate summary.

    Raises
    ------
    ValueError
        If the window is longer than the signal or if no STFT frames fall
        within the breathing band.
    """
    low_hz, high_hz = freq_band_hz
    nperseg = int(window_s * fs_hz)

    if nperseg > len(signal):
        raise ValueError(
            f"STFT window ({window_s} s = {nperseg} samples) is longer than "
            f"the signal ({len(signal)} samples = {len(signal) / fs_hz:.1f} s)."
        )

    noverlap = int(nperseg * overlap_fraction)

    # Compute STFT; f = frequency bins, t = frame centre times, Zxx = complex
    f, t, Zxx = stft(
        signal,
        fs=fs_hz,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
    )

    # Power spectrum per frame  (shape: n_freq × n_frames)
    power = np.abs(Zxx) ** 2

    # Restrict to breathing band
    band_mask = (f >= low_hz) & (f <= high_hz)
    if not np.any(band_mask):
        raise ValueError(
            f"No STFT frequency bins fall within {low_hz}–{high_hz} Hz."
        )

    band_power = power[band_mask, :]   # shape (n_band_bins, n_frames)
    band_freqs = f[band_mask]           # shape (n_band_bins,)

    # Per-frame peak-picking
    n_frames = band_power.shape[1]
    rates_hz = np.empty(n_frames)
    confidences = np.empty(n_frames)

    for i in range(n_frames):
        frame_power = band_power[:, i]
        peak_idx = int(np.argmax(frame_power))
        rates_hz[i] = band_freqs[peak_idx]
        confidences[i] = float(
            frame_power[peak_idx] / (frame_power.mean() + 1e-12)
        )

    return STFTTrack(
        times_s=t,
        rates_hz=rates_hz,
        rates_bpm=rates_hz * 60.0,
        confidences=confidences,
    )


# ---------------------------------------------------------------------------
# Convenience: run both methods and return the higher-confidence result
# ---------------------------------------------------------------------------

def estimate_respiration(
    signal: np.ndarray,
    fs_hz: float,
    freq_band_hz: tuple[float, float] = (0.1, 0.5),
    method: Literal["fft", "stft", "auto"] = "auto",
) -> RespirationEstimate:
    """
    Estimate respiration rate using the specified (or best-available) method.

    Parameters
    ----------
    signal : np.ndarray, shape (T,)
        Zero-mean 1-D breathing signal.
    fs_hz : float
        Sampling frequency (Hz).
    freq_band_hz : tuple[float, float]
        Frequency search band (Hz).
    method : {'fft', 'stft', 'auto'}
        * ``'fft'``  – always use FFT peak-picking.
        * ``'stft'`` – always use STFT tracking (returns the median summary).
        * ``'auto'`` – try both; return the one with higher confidence.

    Returns
    -------
    RespirationEstimate
    """
    if method == "fft":
        return estimate_fft(signal, fs_hz, freq_band_hz)

    if method == "stft":
        return estimate_stft(signal, fs_hz, freq_band_hz).summary

    # 'auto': run both and pick the higher-confidence result
    fft_result = estimate_fft(signal, fs_hz, freq_band_hz)
    try:
        stft_result = estimate_stft(signal, fs_hz, freq_band_hz).summary
    except ValueError:
        # STFT may fail if signal is too short for the default window
        return fft_result

    return fft_result if fft_result.confidence >= stft_result.confidence else stft_result


# ---------------------------------------------------------------------------
# Heart-rate estimation (cardiac band: 0.8 – 2.5 Hz)
# ---------------------------------------------------------------------------

def estimate_heart_rate(
    signal: np.ndarray,
    fs_hz: float,
    freq_band_hz: tuple[float, float] = (0.8, 2.5),
    method: Literal["fft", "stft", "auto"] = "auto",
) -> RespirationEstimate:
    """
    Estimate heart rate from a cardiac-band 1-D signal.

    This is a convenience wrapper around :func:`estimate_respiration` with
    the default ``freq_band_hz`` set to the cardiac range (0.8 – 2.5 Hz,
    corresponding to 48 – 150 BPM).

    The returned :class:`RespirationEstimate` uses the same data structure as
    the respiratory estimator, with ``rate_bpm`` expressing heart rate in
    beats per minute.

    Parameters
    ----------
    signal : np.ndarray, shape (T,)
        Zero-mean 1-D cardiac signal (output of
        :func:`~pipeline.feature_extraction.extract_cardiac_features`).
    fs_hz : float
        Sampling frequency (Hz).  Must be at least ``2 × 2.5 = 5 Hz``.
    freq_band_hz : tuple[float, float]
        ``(low, high)`` Hz search band.  Default (0.8, 2.5) covers the
        full physiological heart-rate range.
    method : {'fft', 'stft', 'auto'}
        Estimation strategy (same semantics as :func:`estimate_respiration`).

    Returns
    -------
    RespirationEstimate
        ``rate_bpm`` is the estimated heart rate in BPM;
        ``method`` will be prefixed with ``'cardiac_'``.

    Raises
    ------
    ValueError
        If ``fs_hz < 2 × freq_band_hz[1]`` (signal too low-rate for cardiac).
    """
    nyquist = fs_hz / 2.0
    if freq_band_hz[1] >= nyquist:
        raise ValueError(
            f"Cardiac upper band ({freq_band_hz[1]} Hz) must be < Nyquist "
            f"({nyquist} Hz).  Increase sampling rate or lower the band."
        )

    estimate = estimate_respiration(signal, fs_hz, freq_band_hz, method)
    # Tag the method string so callers can distinguish cardiac from respiratory
    return RespirationEstimate(
        rate_hz=estimate.rate_hz,
        rate_bpm=estimate.rate_bpm,
        confidence=estimate.confidence,
        method=f"cardiac_{estimate.method}",
        freq_band_hz=estimate.freq_band_hz,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _next_pow2(n: int) -> int:
    """Return the smallest power of 2 that is >= n.

    Uses bit-length arithmetic: ``(n-1).bit_length()`` equals
    ``ceil(log2(n))`` for n > 1, so ``1 << k`` gives the next power of 2.
    Examples: _next_pow2(5) → 8,  _next_pow2(8) → 8,  _next_pow2(9) → 16.
    """
    if n <= 0:
        return 1
    return 1 << (n - 1).bit_length()
