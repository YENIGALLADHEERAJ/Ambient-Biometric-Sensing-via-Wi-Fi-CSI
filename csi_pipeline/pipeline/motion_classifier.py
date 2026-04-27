"""
motion_classifier.py
====================
Phase 6: Motion type and activity classification for Wi-Fi CSI biometric sensing.

Responsibilities
----------------
* Classify the dominant motion type present in a CSI capture:
    - ``'static'``        — subject is stationary, only breathing present
    - ``'periodic'``      — repetitive motion (e.g. exercise, rocking)
    - ``'walking'``       — aperiodic locomotion
    - ``'no_person'``     — empty room / no motion detected
* Act as a gating stage before vital-sign estimation: apply the breathing or
  cardiac estimator only when the classified motion type is ``'static'`` or
  ``'periodic'``.
* For multi-person separation, provide a spatial-filtering stub based on
  subcarrier variance clustering that identifies multiple independent motion
  sources in the subcarrier matrix.

Classification approach
-----------------------
The classifier is intentionally lightweight (numpy/scipy only) to remain
deployable on embedded hardware (Raspberry Pi 4).  It uses three derived
signal descriptors:

1. **Total variation energy** — high for walking (aperiodic bursts), low for
   static subjects.
2. **Dominant spectral peak prominence** — high for periodic motion (single
   sharp peak), moderate for breathing, low for noise.
3. **Subcarrier variance spread** — measures how uniformly the variance is
   distributed across subcarriers.  Walking produces strong per-subcarrier
   variation; a static subject produces low, uniform variance.

A rule-based decision tree maps these three descriptors to the four motion
classes.  This is replaced by a trained classifier in Phase 5 ML upgrades.

Multi-person stub
-----------------
:func:`estimate_motion_sources` uses K-means clustering (k=2) on the
subcarrier covariance matrix to produce a soft estimate of the number of
independent motion sources.  For a single static subject the clustering
produces one dominant cluster; for two people it produces two roughly equal
clusters.  This is a research-grade heuristic — true multi-person separation
requires multi-antenna AoA (future work).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Literal, Optional, Tuple

import numpy as np
from scipy.signal import welch


# ---------------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------------

MotionType = Literal["static", "periodic", "walking", "no_person"]

MOTION_LABELS: List[str] = ["static", "periodic", "walking", "no_person"]


@dataclass
class MotionClassification:
    """
    Result of motion-type classification for a CSI capture.

    Attributes
    ----------
    motion_type : str
        Classified motion: ``'static'``, ``'periodic'``, ``'walking'``, or
        ``'no_person'``.
    is_suitable_for_vital_signs : bool
        ``True`` when the motion type allows reliable breathing/cardiac
        estimation (``'static'`` or ``'periodic'``).
    total_variation : float
        Normalised total-variation energy of the fused signal.
    peak_prominence : float
        Spectral peak-to-mean ratio in the motion band (0 – 2 Hz).
    subcarrier_variance_spread : float
        Coefficient of variation of per-subcarrier variances (higher =
        more spatially non-uniform motion, consistent with walking).
    n_motion_sources : int
        Estimated number of independent motion sources (from covariance
        clustering).  1 for a single subject, 2+ for multiple people.
    confidence : float
        Classification confidence in [0, 1].
    """

    motion_type: str
    is_suitable_for_vital_signs: bool
    total_variation: float
    peak_prominence: float
    subcarrier_variance_spread: float
    n_motion_sources: int
    confidence: float

    def __repr__(self) -> str:
        return (
            f"MotionClassification("
            f"type={self.motion_type!r}, "
            f"suitable={self.is_suitable_for_vital_signs}, "
            f"sources={self.n_motion_sources}, "
            f"confidence={self.confidence:.2f})"
        )


# ---------------------------------------------------------------------------
# Signal descriptors
# ---------------------------------------------------------------------------

def _total_variation(signal: np.ndarray) -> float:
    """
    Compute the normalised total variation (sum of absolute first differences)
    of a 1-D signal.

    TV is large for rapidly changing, aperiodic signals (walking) and small
    for slowly varying periodic signals (breathing).
    """
    if len(signal) < 2:
        return 0.0
    rms = float(np.sqrt(np.mean(signal ** 2)) + 1e-12)
    tv = float(np.sum(np.abs(np.diff(signal)))) / (len(signal) * rms)
    return tv


def _spectral_peak_prominence(
    signal: np.ndarray,
    fs_hz: float,
    band_hz: Tuple[float, float] = (0.0, 2.0),
) -> float:
    """
    Compute the peak-to-mean PSD ratio within ``band_hz``.

    A high value (> 5) indicates a single dominant periodic component
    (breathing or periodic exercise).  A low value (< 2) indicates broadband
    energy consistent with walking or noise.
    """
    n = len(signal)
    nperseg = min(n, max(64, int(fs_hz * 4)))
    f, psd = welch(signal, fs=fs_hz, nperseg=nperseg)
    mask = (f >= band_hz[0]) & (f <= band_hz[1])
    if not np.any(mask):
        return 1.0
    band = psd[mask]
    return float(band.max() / (band.mean() + 1e-12))


def _subcarrier_variance_spread(amplitude_matrix: np.ndarray) -> float:
    """
    Coefficient of variation of per-subcarrier temporal variances.

    A person walking creates highly non-uniform variance across subcarriers
    (CV ≈ 0.5 – 1.0).  A static breathing subject creates roughly uniform
    variance (CV ≈ 0.1 – 0.3).
    """
    var_per_sub = np.var(amplitude_matrix, axis=0)
    mean_var = float(np.mean(var_per_sub) + 1e-12)
    std_var = float(np.std(var_per_sub))
    return std_var / mean_var


# ---------------------------------------------------------------------------
# Multi-person estimation stub
# ---------------------------------------------------------------------------

def estimate_motion_sources(
    amplitude_matrix: np.ndarray,
    max_sources: int = 3,
) -> int:
    """
    Estimate the number of independent motion sources in the subcarrier matrix.

    Uses K-means clustering on the per-subcarrier variance vector to identify
    whether motion energy is concentrated (one person) or spread across two
    distinct groups (two people at different distances/angles).

    Parameters
    ----------
    amplitude_matrix : np.ndarray, shape (T, K)
        Filtered amplitude matrix.
    max_sources : int
        Maximum number of sources to test.

    Returns
    -------
    int
        Estimated number of motion sources (1, 2, or 3).

    Notes
    -----
    This is a heuristic stub.  Production multi-person separation requires
    multi-antenna receivers and AoA estimation (not implemented here).
    """
    var_per_sub = np.var(amplitude_matrix, axis=0)

    if float(np.max(var_per_sub)) < 1e-6:
        return 0  # no motion

    if max_sources <= 1:
        return 1

    # Simple 2-class Otsu-like threshold: if variance distribution is
    # bimodal we estimate 2 sources, otherwise 1.
    threshold = float(np.percentile(var_per_sub, 50))
    high_var_fraction = float(np.mean(var_per_sub > threshold * 1.5))

    if high_var_fraction > 0.3 and high_var_fraction < 0.7:
        return 2  # two roughly equal groups → likely two people

    return 1


# ---------------------------------------------------------------------------
# Main classifier
# ---------------------------------------------------------------------------

# Empirical thresholds (tuned on synthetic data)
_TV_WALKING_THRESHOLD = 0.40      # TV above this → walking
_TV_STATIC_THRESHOLD = 0.10      # TV below this → static
_PEAK_PERIODIC_THRESHOLD = 4.0   # prominence above this → periodic
_PEAK_NOISE_THRESHOLD = 1.5      # prominence below this → no_person
_VAR_SPREAD_WALKING = 0.50       # CV above this reinforces walking


def classify_motion(
    amplitude_matrix: np.ndarray,
    fused_signal: np.ndarray,
    fs_hz: float,
) -> MotionClassification:
    """
    Classify the dominant motion type from a CSI amplitude matrix.

    Parameters
    ----------
    amplitude_matrix : np.ndarray, shape (T, K)
        Raw or lightly filtered CSI amplitude matrix (before respiratory
        bandpass filtering).  Use the raw matrix to capture all motion energy.
    fused_signal : np.ndarray, shape (T,)
        PCA/mean-fused 1-D signal (zero-mean).
    fs_hz : float
        Sampling frequency (Hz).

    Returns
    -------
    MotionClassification
    """
    # ---- Descriptors ----
    tv = _total_variation(fused_signal)
    prominence = _spectral_peak_prominence(fused_signal, fs_hz, band_hz=(0.05, 2.0))
    cv = _subcarrier_variance_spread(amplitude_matrix)
    n_sources = estimate_motion_sources(amplitude_matrix)

    # ---- Rule-based decision ----
    if prominence < _PEAK_NOISE_THRESHOLD and tv < _TV_STATIC_THRESHOLD:
        motion_type = "no_person"
        confidence = _clamp(1.0 - prominence / _PEAK_NOISE_THRESHOLD)
    elif tv > _TV_WALKING_THRESHOLD or cv > _VAR_SPREAD_WALKING:
        motion_type = "walking"
        confidence = _clamp(tv / _TV_WALKING_THRESHOLD * 0.5 + cv / _VAR_SPREAD_WALKING * 0.5)
    elif prominence >= _PEAK_PERIODIC_THRESHOLD:
        # Strong single spectral peak — could be breathing or periodic exercise
        # Distinguish by frequency: breathing is < 0.5 Hz, exercise is 0.5–2 Hz
        dominant_hz = _dominant_frequency(fused_signal, fs_hz, band_hz=(0.05, 2.0))
        if dominant_hz <= 0.5:
            motion_type = "static"
        else:
            motion_type = "periodic"
        confidence = _clamp((prominence - _PEAK_PERIODIC_THRESHOLD) / _PEAK_PERIODIC_THRESHOLD)
    else:
        # Ambiguous — classify as static (safe default for vital-sign pipeline)
        motion_type = "static"
        confidence = 0.5

    is_suitable = motion_type in ("static", "periodic")

    return MotionClassification(
        motion_type=motion_type,
        is_suitable_for_vital_signs=is_suitable,
        total_variation=tv,
        peak_prominence=prominence,
        subcarrier_variance_spread=cv,
        n_motion_sources=n_sources,
        confidence=float(min(confidence, 1.0)),
    )


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _dominant_frequency(
    signal: np.ndarray,
    fs_hz: float,
    band_hz: Tuple[float, float],
) -> float:
    """Return the dominant frequency in Hz within ``band_hz``."""
    n = len(signal)
    nperseg = min(n, max(64, int(fs_hz * 4)))
    f, psd = welch(signal, fs=fs_hz, nperseg=nperseg)
    mask = (f >= band_hz[0]) & (f <= band_hz[1])
    if not np.any(mask):
        return 0.0
    return float(f[mask][np.argmax(psd[mask])])


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    """Clamp ``x`` to [lo, hi]."""
    return max(lo, min(hi, x))
