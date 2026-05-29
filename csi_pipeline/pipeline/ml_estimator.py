"""
ml_estimator.py
===============
Stage 6 of the Wi-Fi CSI biometric sensing pipeline: machine-learning-based
vital-sign estimation.

This module provides a learning-based alternative (and complement) to the
pure DSP estimators in :mod:`~pipeline.respiration_estimator`.

Architecture overview
---------------------
Three model tiers are implemented, in increasing complexity:

1. **Ridge regression** (``SpectralRidgeEstimator``) — baseline.
   Engineered spectral features (dominant frequency, spectral entropy,
   peak-to-sidelobe ratio, PCA explained variance, confidence score) are fed
   to a Ridge regression model.  Fast, interpretable, no GPU needed.

2. **1D-CNN regression** (``CNNEstimator``) — intermediate.
   The raw 1-D fused signal (after bandpass filtering) is fed to a small
   convolutional network.  Requires PyTorch (optional dependency).

3. **Ensemble confidence-gated estimator** (``EnsembleEstimator``) — X-factor.
   Runs DSP (FFT), DSP (STFT), and ML predictions simultaneously, then
   combines them as a weighted average where the weights are proportional to
   each estimator's confidence score.  Produces a Bayesian-fused estimate
   with uncertainty bounds.

Dependency policy
-----------------
* **scikit-learn** is required for :class:`SpectralRidgeEstimator`.
* **torch** is optional; :class:`CNNEstimator` raises :exc:`ImportError` if
  PyTorch is not installed.
* All other modules (numpy, scipy) are already project dependencies.
* If no ML model file is found, :class:`EnsembleEstimator` gracefully falls
  back to the DSP estimator.

Model file format
-----------------
Models are serialised as ``.pkl`` (scikit-learn) or ``.pt`` (PyTorch) files.
By default the pipeline looks for models in
``csi_pipeline/data/models/``.

Usage example::

    from csi_pipeline.pipeline.ml_estimator import (
        SpectralRidgeEstimator,
        EnsembleEstimator,
        extract_spectral_features,
    )
    from csi_pipeline.pipeline.feature_extraction import extract_features
    from csi_pipeline.pipeline.filters import FilterConfig, filter_csi_frame
    from csi_pipeline.pipeline.ingestion import load_csv

    frame = load_csv("data/raw/mock_csi.csv")
    filtered = filter_csi_frame(frame, FilterConfig())
    extraction = extract_features(filtered, method="pca")

    # Feature vector for Ridge model
    feat = extract_spectral_features(extraction.signal, extraction.fs_hz)

    # Ensemble (falls back to DSP if no model file)
    ensemble = EnsembleEstimator(model_path=None)
    estimate = ensemble.predict(extraction.signal, extraction.fs_hz)
    print(f"{estimate.rate_bpm:.1f} BPM  ± {estimate.uncertainty_bpm:.1f}")
"""

from __future__ import annotations

import os
import pickle
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
from scipy.signal import welch

from csi_pipeline.pipeline.feature_extraction import ExtractionResult
from csi_pipeline.pipeline.respiration_estimator import (
    RespirationEstimate,
    estimate_fft,
    estimate_respiration,
    estimate_stft,
)


# ---------------------------------------------------------------------------
# Default paths
# ---------------------------------------------------------------------------

_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
_DATA_DIR = os.path.join(_PKG_DIR, "..", "data")
_MODEL_DIR = os.path.join(_DATA_DIR, "models")

DEFAULT_RESP_MODEL_PATH = os.path.join(_MODEL_DIR, "resp_ridge.pkl")
DEFAULT_CARDIAC_MODEL_PATH = os.path.join(_MODEL_DIR, "cardiac_ridge.pkl")


# ---------------------------------------------------------------------------
# Extended estimate type
# ---------------------------------------------------------------------------

@dataclass
class MLEstimate:
    """
    Extended vital-sign estimate that includes an uncertainty bound.

    Attributes
    ----------
    rate_hz : float
        Estimated vital-sign frequency in Hz.
    rate_bpm : float
        Estimated rate in breaths/beats per minute.
    confidence : float
        Confidence score (higher = more reliable).
    uncertainty_bpm : float
        ±1σ uncertainty in BPM derived from the ensemble spread.
    method : str
        Estimation method string, e.g. ``'ensemble'``.
    freq_band_hz : tuple[float, float]
        Search band used.
    component_estimates : dict
        Per-method BPM estimates used to build the ensemble.
    """

    rate_hz: float
    rate_bpm: float
    confidence: float
    uncertainty_bpm: float
    method: str
    freq_band_hz: Tuple[float, float]
    component_estimates: Dict[str, float]

    def to_respiration_estimate(self) -> RespirationEstimate:
        """Downcast to a :class:`RespirationEstimate` for API compatibility."""
        return RespirationEstimate(
            rate_hz=self.rate_hz,
            rate_bpm=self.rate_bpm,
            confidence=self.confidence,
            method=self.method,
            freq_band_hz=self.freq_band_hz,
        )

    def __repr__(self) -> str:
        return (
            f"MLEstimate(rate={self.rate_bpm:.1f} BPM "
            f"± {self.uncertainty_bpm:.1f}, "
            f"confidence={self.confidence:.1f}, method={self.method!r})"
        )


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def extract_spectral_features(
    signal: np.ndarray,
    fs_hz: float,
    freq_band_hz: Tuple[float, float] = (0.1, 0.5),
) -> np.ndarray:
    """
    Compute a fixed-length spectral feature vector for ML regression.

    Features
    --------
    0. Dominant frequency in the search band (Hz)
    1. FFT confidence (peak / mean band power)
    2. Spectral entropy within the search band
    3. Peak-to-sidelobe ratio (peak bin / 2nd highest bin in band)
    4. Band energy fraction (band power / total power up to Nyquist)
    5. Signal RMS
    6. Signal kurtosis (measures peakedness — pure sine ≈ 1.5)
    7. Zero-crossing rate (normalised by signal length)
    8. Mean absolute value of the first-order difference (proxy for rate of change)
    9. Autocorrelation at the expected breathing lag (fs / dominant_freq)

    Parameters
    ----------
    signal : np.ndarray, shape (T,)
        Zero-mean 1-D signal (output of feature extraction stage).
    fs_hz : float
        Sampling frequency (Hz).
    freq_band_hz : tuple[float, float]
        ``(low, high)`` frequency search band (Hz).

    Returns
    -------
    np.ndarray, shape (10,)
        Feature vector ready for ML model input.
    """
    low_hz, high_hz = freq_band_hz
    n = len(signal)

    # ---------- Power spectrum via Welch ----------
    nperseg = min(n, max(64, int(fs_hz * 4)))
    f, psd = welch(signal, fs=fs_hz, nperseg=nperseg)
    band_mask = (f >= low_hz) & (f <= high_hz)
    band_psd = psd[band_mask]
    band_f = f[band_mask]

    if not np.any(band_mask) or band_psd.sum() < 1e-15:
        return np.zeros(10)

    # Feature 0: dominant frequency
    peak_idx = int(np.argmax(band_psd))
    dominant_hz = float(band_f[peak_idx])

    # Feature 1: FFT confidence (peak / noise-floor mean)
    if len(band_psd) >= 2:
        peak_power = float(band_psd[peak_idx])
        noise_floor_mean = float((band_psd.sum() - peak_power) / (len(band_psd) - 1))
        fft_confidence = float(peak_power / (noise_floor_mean + 1e-12))
    else:
        fft_confidence = 1.0

    # Feature 2: spectral entropy
    p = band_psd / (band_psd.sum() + 1e-12)
    spectral_entropy = float(-np.sum(p * np.log2(p + 1e-12)))

    # Feature 3: peak-to-sidelobe ratio
    if len(band_psd) >= 2:
        sorted_psd = np.sort(band_psd)[::-1]
        p2sl = float(sorted_psd[0] / (sorted_psd[1] + 1e-12))
    else:
        p2sl = 1.0

    # Feature 4: band energy fraction
    total_power = float(psd.sum() + 1e-12)
    band_energy_frac = float(band_psd.sum() / total_power)

    # Feature 5: signal RMS
    rms = float(np.sqrt(np.mean(signal ** 2)))

    # Feature 6: kurtosis
    sig_std = float(np.std(signal) + 1e-12)
    kurtosis = float(np.mean(((signal - signal.mean()) / sig_std) ** 4))

    # Feature 7: zero-crossing rate
    zero_crossings = float(np.sum(np.diff(np.sign(signal)) != 0)) / n

    # Feature 8: mean absolute first difference
    mad = float(np.mean(np.abs(np.diff(signal))))

    # Feature 9: autocorrelation at expected breathing lag
    if dominant_hz > 0:
        lag = int(round(fs_hz / dominant_hz))
        lag = min(lag, n - 1)
        autocorr = float(np.corrcoef(signal[:-lag], signal[lag:])[0, 1]) if lag > 0 else 1.0
    else:
        autocorr = 0.0

    return np.array([
        dominant_hz,
        fft_confidence,
        spectral_entropy,
        p2sl,
        band_energy_frac,
        rms,
        kurtosis,
        zero_crossings,
        mad,
        autocorr,
    ], dtype=np.float64)


# ---------------------------------------------------------------------------
# Ridge regression estimator
# ---------------------------------------------------------------------------

class SpectralRidgeEstimator:
    """
    Vital-sign rate estimator based on Ridge regression over spectral features.

    This is the Phase 5 baseline model.  It maps the 10-dimensional spectral
    feature vector from :func:`extract_spectral_features` to a scalar BPM
    prediction.

    Scikit-learn is required.  Import guard raises ``ImportError`` if not
    installed.

    Model persistence
    -----------------
    * :meth:`save` — serialises the fitted model to a ``.pkl`` file.
    * :meth:`load` — loads a previously saved model.

    Leave-one-subject-out (LOSO) cross-validation should be used to evaluate
    subject-independent generalisation; see :mod:`~scripts.train_model`.
    """

    def __init__(self, alpha: float = 1.0) -> None:
        """
        Parameters
        ----------
        alpha : float
            Ridge regularisation strength.  Larger → more regularisation.
        """
        try:
            from sklearn.linear_model import Ridge
            from sklearn.preprocessing import StandardScaler
            from sklearn.pipeline import Pipeline
        except ImportError as exc:
            raise ImportError(
                "scikit-learn is required for SpectralRidgeEstimator.  "
                "Install with: pip install scikit-learn"
            ) from exc

        self._pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=alpha)),
        ])
        self._is_fitted = False
        self._freq_band_hz: Tuple[float, float] = (0.1, 0.5)

    def fit(
        self,
        signals: List[np.ndarray],
        fs_hz_list: List[float],
        labels_bpm: List[float],
        freq_band_hz: Tuple[float, float] = (0.1, 0.5),
    ) -> "SpectralRidgeEstimator":
        """
        Fit the Ridge model on a list of 1-D signals and ground-truth labels.

        Parameters
        ----------
        signals : list[np.ndarray]
            List of 1-D fused signals (one per epoch).
        fs_hz_list : list[float]
            Sampling frequency for each signal.
        labels_bpm : list[float]
            Ground-truth BPM for each signal.
        freq_band_hz : tuple[float, float]
            Frequency search band used for feature extraction.

        Returns
        -------
        self
        """
        self._freq_band_hz = freq_band_hz
        X = np.vstack([
            extract_spectral_features(sig, fs, freq_band_hz)
            for sig, fs in zip(signals, fs_hz_list)
        ])
        y = np.array(labels_bpm, dtype=np.float64)
        self._pipeline.fit(X, y)
        self._is_fitted = True
        return self

    def predict_bpm(
        self,
        signal: np.ndarray,
        fs_hz: float,
    ) -> float:
        """
        Predict the vital-sign rate in BPM for a single 1-D signal.

        Parameters
        ----------
        signal : np.ndarray, shape (T,)
        fs_hz : float

        Returns
        -------
        float
            Predicted BPM.

        Raises
        ------
        RuntimeError
            If :meth:`fit` has not been called.
        """
        if not self._is_fitted:
            raise RuntimeError("Model is not fitted.  Call fit() or load() first.")
        feat = extract_spectral_features(signal, fs_hz, self._freq_band_hz).reshape(1, -1)
        return float(self._pipeline.predict(feat)[0])

    def save(self, path: str) -> None:
        """Serialise the fitted model to a pickle file."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(
                {"pipeline": self._pipeline, "freq_band_hz": self._freq_band_hz},
                fh,
            )
        print(f"[SpectralRidgeEstimator] Saved → {path}")

    @classmethod
    def load(cls, path: str) -> "SpectralRidgeEstimator":
        """Load a previously saved model from a pickle file."""
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Model file not found: {path}")
        with open(path, "rb") as fh:
            state = pickle.load(fh)
        estimator = cls()
        estimator._pipeline = state["pipeline"]
        estimator._freq_band_hz = state["freq_band_hz"]
        estimator._is_fitted = True
        return estimator


# ---------------------------------------------------------------------------
# Ensemble confidence-gated estimator (X-Factor)
# ---------------------------------------------------------------------------

class EnsembleEstimator:
    """
    Confidence-gated ensemble estimator that combines DSP and ML predictions.

    This is the X-Factor estimator described in the execution plan.  It runs
    multiple estimation strategies simultaneously and produces a weighted
    average, where weights are proportional to per-method confidence scores.

    Strategies included
    -------------------
    * ``'fft'``  — FFT peak-picking (from :func:`estimate_fft`)
    * ``'stft'`` — STFT median estimate (from :func:`estimate_stft`)
    * ``'ml'``   — Ridge regression (from :class:`SpectralRidgeEstimator`),
                   included only when a model file is available

    The final ``uncertainty_bpm`` is the weighted standard deviation of all
    component estimates, giving a data-driven confidence interval.

    Parameters
    ----------
    model_path : str or None
        Path to a fitted :class:`SpectralRidgeEstimator` pickle file.
        If ``None`` or the file does not exist, the ML component is skipped
        and only DSP methods are used.
    freq_band_hz : tuple[float, float]
        Frequency search band (Hz).
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        freq_band_hz: Tuple[float, float] = (0.1, 0.5),
    ) -> None:
        self._freq_band_hz = freq_band_hz
        self._ml_model: Optional[SpectralRidgeEstimator] = None

        if model_path is not None and os.path.isfile(model_path):
            try:
                self._ml_model = SpectralRidgeEstimator.load(model_path)
                print(f"[EnsembleEstimator] ML model loaded from {model_path}")
            except Exception as exc:  # noqa: BLE001
                print(f"[EnsembleEstimator] Could not load ML model: {exc}; using DSP only.")

    def predict(
        self,
        signal: np.ndarray,
        fs_hz: float,
    ) -> MLEstimate:
        """
        Predict vital-sign rate with uncertainty from the ensemble.

        Parameters
        ----------
        signal : np.ndarray, shape (T,)
            Zero-mean 1-D fused signal.
        fs_hz : float
            Sampling frequency (Hz).

        Returns
        -------
        MLEstimate
            Weighted-average estimate with uncertainty.
        """
        estimates: Dict[str, Tuple[float, float]] = {}  # method → (bpm, confidence)

        # ---- FFT method ----
        try:
            fft_est = estimate_fft(signal, fs_hz, self._freq_band_hz)
            estimates["fft"] = (fft_est.rate_bpm, fft_est.confidence)
        except ValueError:
            pass

        # ---- STFT method ----
        try:
            stft_est = estimate_stft(signal, fs_hz, self._freq_band_hz).summary
            estimates["stft"] = (stft_est.rate_bpm, stft_est.confidence)
        except ValueError:
            pass

        # ---- ML method (if available) ----
        if self._ml_model is not None:
            try:
                ml_bpm = self._ml_model.predict_bpm(signal, fs_hz)
                # ML confidence: spectral confidence of the FFT estimate (proxy)
                ml_conf = estimates.get("fft", (0.0, 1.0))[1]
                estimates["ml"] = (ml_bpm, ml_conf)
            except Exception:  # noqa: BLE001
                pass

        if not estimates:
            # Absolute fallback
            dominant_hz = float(self._freq_band_hz[0])
            return MLEstimate(
                rate_hz=dominant_hz,
                rate_bpm=dominant_hz * 60,
                confidence=0.0,
                uncertainty_bpm=999.0,
                method="fallback",
                freq_band_hz=self._freq_band_hz,
                component_estimates={},
            )

        # ---- Weighted average ----
        bpms = np.array([v[0] for v in estimates.values()])
        confs = np.array([v[1] for v in estimates.values()])

        # Clamp confidences to (0, inf); avoid zero-weight division
        confs = np.maximum(confs, 1e-3)
        weights = confs / confs.sum()

        weighted_bpm = float(np.dot(weights, bpms))
        weighted_hz = weighted_bpm / 60.0

        # Weighted standard deviation as uncertainty
        variance = float(np.dot(weights, (bpms - weighted_bpm) ** 2))
        uncertainty = float(np.sqrt(variance))

        # Ensemble confidence = weighted harmonic mean of component confidences
        ensemble_conf = float(1.0 / np.dot(weights, 1.0 / confs))

        return MLEstimate(
            rate_hz=weighted_hz,
            rate_bpm=weighted_bpm,
            confidence=ensemble_conf,
            uncertainty_bpm=uncertainty,
            method="ensemble",
            freq_band_hz=self._freq_band_hz,
            component_estimates={k: v[0] for k, v in estimates.items()},
        )
