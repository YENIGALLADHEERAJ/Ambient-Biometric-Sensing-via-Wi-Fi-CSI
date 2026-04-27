"""
feature_extraction.py
=====================
Stage 4 of the Wi-Fi CSI biometric sensing pipeline: feature extraction.

Responsibilities
----------------
* Fuse information from all subcarriers into a single, high-SNR 1-D signal
  suitable for respiration-rate estimation.
* Provide two complementary fusion strategies:
    1. **PCA fusion** – projects the multi-subcarrier matrix onto its first
       principal component.  Because all subcarriers observe the same
       breathing event (with different gains and delays), the dominant PC
       captures the shared respiratory variation while suppressing
       independent noise.
    2. **Mean fusion** – simple arithmetic mean across subcarriers after
       z-score normalisation.  Faster than PCA; useful as a baseline or when
       the number of subcarriers is small.
* Remove the DC component (mean-centre) from the fused signal to eliminate
  any residual static baseline.
* Expose a :class:`ExtractionResult` dataclass so downstream modules can
  carry both the fused signal and provenance metadata.

Why PCA?
--------
Each OFDM subcarrier samples a different frequency-domain projection of the
wireless channel.  Static reflectors produce a fixed per-subcarrier offset;
breathing induces a coherent (correlated) micro-variation across all
subcarriers.  PCA finds the direction of maximum variance, which — after
bandpass filtering — corresponds overwhelmingly to the breathing component.
The first PC explained variance can also serve as a rough quality metric:
a high explained-variance ratio indicates that the breathing signal is
strong and consistent across subcarriers.

Design notes
------------
* PCA is implemented using ``numpy.linalg.svd`` on the centred matrix
  rather than ``sklearn.decomposition.PCA`` to keep the dependency list
  minimal (no scikit-learn required for Phase 1).
* Both strategies return a signal of length T (one value per time sample),
  which is the same shape expected by the respiration estimator.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from csi_pipeline.pipeline.ingestion import CSIFrame


# ---------------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------------

@dataclass
class ExtractionResult:
    """
    Output of the feature-extraction stage.

    Attributes
    ----------
    signal : np.ndarray, shape (T,)
        Fused 1-D signal (zero-mean) representing the dominant breathing
        component extracted from all subcarriers.
    timestamps : np.ndarray, shape (T,)
        Timestamps matching each sample in ``signal`` (seconds).
    fs_hz : float
        Sampling frequency (Hz).
    method : str
        Fusion method used: ``'pca'`` or ``'mean'``.
    explained_variance_ratio : float or None
        For PCA fusion: fraction of total variance captured by the first
        principal component.  ``None`` for mean fusion.
    n_subcarriers : int
        Number of subcarriers fused.
    """

    signal: np.ndarray
    timestamps: np.ndarray
    fs_hz: float
    method: str
    explained_variance_ratio: float | None
    n_subcarriers: int

    def __repr__(self) -> str:
        evr = (
            f"{self.explained_variance_ratio:.1%}"
            if self.explained_variance_ratio is not None
            else "N/A"
        )
        return (
            f"ExtractionResult(method={self.method!r}, "
            f"n_samples={len(self.signal)}, "
            f"n_subcarriers={self.n_subcarriers}, "
            f"explained_variance={evr})"
        )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_features(
    frame: CSIFrame,
    signal: Literal["amplitude", "phase"] = "amplitude",
    method: Literal["pca", "mean"] = "pca",
) -> ExtractionResult:
    """
    Fuse all subcarriers in a :class:`~pipeline.ingestion.CSIFrame` into
    a single 1-D breathing signal.

    Parameters
    ----------
    frame : CSIFrame
        Bandpass-filtered CSI data (output of Stage 2 in the pipeline).
        Passing the *raw* frame will work but the breathing signal will be
        buried in noise; always filter first.
    signal : {'amplitude', 'phase'}
        Which channel to extract features from.  Amplitude is the default;
        phase can provide complementary information when amplitude SNR is low.
    method : {'pca', 'mean'}
        Fusion strategy:
        * ``'pca'``  – first principal component (recommended).
        * ``'mean'`` – z-score normalise each subcarrier, then average.

    Returns
    -------
    ExtractionResult
        Fused 1-D signal and metadata.

    Raises
    ------
    ValueError
        If ``signal`` or ``method`` is not one of the accepted values.
    """
    if signal == "amplitude":
        matrix = frame.amplitude  # shape (T, K)
    elif signal == "phase":
        matrix = frame.phase
    else:
        raise ValueError(f"signal must be 'amplitude' or 'phase', got {signal!r}.")

    if method == "pca":
        fused, evr = _pca_fuse(matrix)
    elif method == "mean":
        fused = _mean_fuse(matrix)
        evr = None
    else:
        raise ValueError(f"method must be 'pca' or 'mean', got {method!r}.")

    # Mean-centre (remove residual DC bias)
    fused = fused - fused.mean()

    return ExtractionResult(
        signal=fused,
        timestamps=frame.timestamps.copy(),
        fs_hz=frame.fs_hz,
        method=method,
        explained_variance_ratio=evr,
        n_subcarriers=frame.n_subcarriers,
    )


def extract_cardiac_features(
    frame: CSIFrame,
    method: Literal["pca", "mean"] = "pca",
) -> "ExtractionResult":
    """
    Fuse all subcarriers of a cardiac-band filtered :class:`CSIFrame` into
    a single 1-D heart-rate signal.

    Phase-domain features are used by default because chest wall displacement
    from heartbeats is ~10× smaller than from breathing, making the phase
    channel (more sensitive to small path-length changes) superior to amplitude
    for cardiac detection.

    Parameters
    ----------
    frame : CSIFrame
        Cardiac-band filtered CSI data (output of
        :func:`~pipeline.filters.filter_cardiac_csi_frame`).
    method : {'pca', 'mean'}
        Fusion strategy applied to the **phase** matrix.

    Returns
    -------
    ExtractionResult
        Fused 1-D cardiac signal and metadata.  The ``method`` field has the
        prefix ``'cardiac_'`` appended so it is distinguishable from the
        respiratory ``ExtractionResult``.
    """
    # Phase domain is preferred for cardiac — see module docstring
    matrix = frame.phase   # shape (T, K)

    if method == "pca":
        fused, evr = _pca_fuse(matrix)
    elif method == "mean":
        fused = _mean_fuse(matrix)
        evr = None
    else:
        raise ValueError(f"method must be 'pca' or 'mean', got {method!r}.")

    fused = fused - fused.mean()

    return ExtractionResult(
        signal=fused,
        timestamps=frame.timestamps.copy(),
        fs_hz=frame.fs_hz,
        method=f"cardiac_{method}",
        explained_variance_ratio=evr,
        n_subcarriers=frame.n_subcarriers,
    )


# ---------------------------------------------------------------------------
# Fusion strategies
# ---------------------------------------------------------------------------

def _pca_fuse(matrix: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Project the (T × K) subcarrier matrix onto its first principal component.

    Steps
    -----
    1. Centre each subcarrier (subtract its time-mean) → X_centred.
    2. Compute the compact (economy) SVD:  X_centred = U Σ Vᵀ.
    3. The first column of U (scaled by σ₁) is the projection onto PC1.
    4. Flip the sign so that the component is positively correlated with
       the mean across subcarriers (removes the sign ambiguity of SVD).

    Parameters
    ----------
    matrix : np.ndarray, shape (T, K)
        Multi-subcarrier signal matrix.

    Returns
    -------
    fused : np.ndarray, shape (T,)
        Time series of scores on the first PC.
    explained_variance_ratio : float
        Fraction of total variance captured by the first PC.
    """
    T, K = matrix.shape

    # 1. Mean-centre each subcarrier column
    X = matrix - matrix.mean(axis=0, keepdims=True)

    # 2. Economy SVD  (only the first min(T,K) components)
    #    U  : (T, min(T,K))   – left singular vectors (time scores)
    #    sv : (min(T,K),)     – singular values
    #    Vt : (min(T,K), K)   – right singular vectors (subcarrier loadings)
    U, sv, _Vt = np.linalg.svd(X, full_matrices=False)

    # 3. First PC score vector = U[:,0] * sv[0]
    pc1 = U[:, 0] * sv[0]

    # 4. Resolve sign ambiguity: ensure positive correlation with row mean
    mean_signal = X.mean(axis=1)
    if np.dot(pc1, mean_signal) < 0:
        pc1 = -pc1

    # 5. Explained variance ratio
    variance_explained = float((sv[0] ** 2) / np.sum(sv ** 2))

    return pc1, variance_explained


def _mean_fuse(matrix: np.ndarray) -> np.ndarray:
    """
    Fuse subcarriers by z-score normalisation then arithmetic mean.

    Z-score normalisation ensures that subcarriers with very different
    absolute amplitudes (due to varying multipath gains) contribute
    equally to the fused output.

    Parameters
    ----------
    matrix : np.ndarray, shape (T, K)
        Multi-subcarrier signal matrix.

    Returns
    -------
    np.ndarray, shape (T,)
        Normalised mean across subcarriers.
    """
    # Compute per-subcarrier statistics along the time axis
    col_mean = matrix.mean(axis=0, keepdims=True)
    col_std = matrix.std(axis=0, keepdims=True)

    # Replace zero-std columns with 1.0 to avoid division by zero
    col_std = np.where(col_std == 0, 1.0, col_std)

    # Z-score normalise then average
    normalised = (matrix - col_mean) / col_std
    return normalised.mean(axis=1)
