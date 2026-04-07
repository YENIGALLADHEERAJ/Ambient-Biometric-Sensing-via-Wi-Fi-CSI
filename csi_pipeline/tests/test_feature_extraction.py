"""
test_feature_extraction.py
==========================
Unit tests for :mod:`csi_pipeline.pipeline.feature_extraction`.

Tests cover:
* PCA fusion returns a 1-D signal of the correct length.
* Mean fusion also returns the correct length.
* PCA explained-variance ratio is in (0, 1].
* The fused signal is zero-mean (DC removed).
* An invalid ``signal`` or ``method`` argument raises ValueError.
* Both methods recover the breathing component from a noisy multi-subcarrier
  frame: the dominant FFT frequency must fall in the breathing band.
"""

import unittest

import numpy as np

from csi_pipeline.pipeline.feature_extraction import (
    ExtractionResult,
    extract_features,
    _pca_fuse,
    _mean_fuse,
)
from csi_pipeline.pipeline.ingestion import CSIFrame


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_frame(
    n_samples: int = 400,
    n_subcarriers: int = 10,
    fs_hz: float = 20.0,
    breath_freq: float = 0.25,
    noise_std: float = 0.3,
    amp_breath: float = 0.05,
    seed: int = 0,
) -> CSIFrame:
    """Return a bandpass-filtered-like CSIFrame with an embedded sine wave."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples) / fs_hz

    amplitude = np.zeros((n_samples, n_subcarriers))
    phase = np.zeros((n_samples, n_subcarriers))

    for k in range(n_subcarriers):
        phi = rng.uniform(0, 2 * np.pi)
        sine = amp_breath * np.sin(2 * np.pi * breath_freq * t + phi)
        amplitude[:, k] = sine + rng.normal(0, noise_std, n_samples)
        phase[:, k] = sine * 1.5 + rng.normal(0, noise_std * 0.8, n_samples)

    return CSIFrame(
        timestamps=t,
        subcarrier_indices=np.arange(n_subcarriers, dtype=np.int32),
        amplitude=amplitude,
        phase=phase,
        fs_hz=fs_hz,
    )


# ---------------------------------------------------------------------------
# ExtractionResult tests
# ---------------------------------------------------------------------------

class TestExtractFeatures(unittest.TestCase):

    def test_pca_output_length(self):
        frame = _make_frame(n_samples=400, n_subcarriers=8)
        result = extract_features(frame, method="pca")
        self.assertIsInstance(result, ExtractionResult)
        self.assertEqual(len(result.signal), frame.n_samples)

    def test_mean_output_length(self):
        frame = _make_frame(n_samples=300, n_subcarriers=5)
        result = extract_features(frame, method="mean")
        self.assertEqual(len(result.signal), frame.n_samples)

    def test_timestamps_preserved(self):
        frame = _make_frame()
        result = extract_features(frame)
        np.testing.assert_array_equal(result.timestamps, frame.timestamps)

    def test_fs_preserved(self):
        frame = _make_frame(fs_hz=25.0)
        result = extract_features(frame)
        self.assertEqual(result.fs_hz, 25.0)

    def test_signal_is_zero_mean(self):
        """extract_features must remove the DC component."""
        frame = _make_frame()
        result = extract_features(frame)
        self.assertAlmostEqual(float(result.signal.mean()), 0.0, places=10)

    def test_pca_explained_variance_in_range(self):
        frame = _make_frame()
        result = extract_features(frame, method="pca")
        self.assertIsNotNone(result.explained_variance_ratio)
        self.assertGreater(result.explained_variance_ratio, 0.0)
        self.assertLessEqual(result.explained_variance_ratio, 1.0)

    def test_mean_explained_variance_is_none(self):
        frame = _make_frame()
        result = extract_features(frame, method="mean")
        self.assertIsNone(result.explained_variance_ratio)

    def test_n_subcarriers_field(self):
        frame = _make_frame(n_subcarriers=12)
        result = extract_features(frame)
        self.assertEqual(result.n_subcarriers, 12)

    def test_invalid_signal_raises(self):
        frame = _make_frame()
        with self.assertRaises(ValueError):
            extract_features(frame, signal="power")

    def test_invalid_method_raises(self):
        frame = _make_frame()
        with self.assertRaises(ValueError):
            extract_features(frame, method="wavelet")

    def test_phase_channel(self):
        """Passing signal='phase' should use frame.phase, not amplitude."""
        frame = _make_frame()
        result_amp = extract_features(frame, signal="amplitude", method="mean")
        result_phs = extract_features(frame, signal="phase", method="mean")
        # The two signals come from different data, so must differ
        self.assertFalse(np.allclose(result_amp.signal, result_phs.signal))

    def test_breathing_recoverable_pca(self):
        """
        PCA-fused signal should have a dominant FFT peak in the breathing band.
        Use a long capture (40 s) for sufficient frequency resolution.
        """
        breath_freq = 0.25
        frame = _make_frame(n_samples=800, n_subcarriers=10,
                            breath_freq=breath_freq, noise_std=0.2)
        result = extract_features(frame, method="pca")

        freqs = np.fft.rfftfreq(len(result.signal), d=1.0 / frame.fs_hz)
        power = np.abs(np.fft.rfft(result.signal)) ** 2
        mask = (freqs >= 0.15) & (freqs <= 0.35)
        peak_freq = freqs[mask][np.argmax(power[mask])]
        self.assertAlmostEqual(peak_freq, breath_freq, delta=0.05)

    def test_breathing_recoverable_mean(self):
        """Mean fusion should also surface the breathing peak."""
        breath_freq = 0.25
        frame = _make_frame(n_samples=800, n_subcarriers=10,
                            breath_freq=breath_freq, noise_std=0.2)
        result = extract_features(frame, method="mean")

        freqs = np.fft.rfftfreq(len(result.signal), d=1.0 / frame.fs_hz)
        power = np.abs(np.fft.rfft(result.signal)) ** 2
        mask = (freqs >= 0.15) & (freqs <= 0.35)
        peak_freq = freqs[mask][np.argmax(power[mask])]
        self.assertAlmostEqual(peak_freq, breath_freq, delta=0.05)


# ---------------------------------------------------------------------------
# Low-level helper tests
# ---------------------------------------------------------------------------

class TestPcaFuse(unittest.TestCase):

    def test_output_shape(self):
        X = np.random.randn(200, 8)
        fused, evr = _pca_fuse(X)
        self.assertEqual(fused.shape, (200,))

    def test_explained_variance_ratio_in_range(self):
        X = np.random.randn(200, 8)
        _, evr = _pca_fuse(X)
        self.assertGreater(evr, 0.0)
        self.assertLessEqual(evr, 1.0)

    def test_single_column_evr_is_one(self):
        """With one subcarrier, PC1 explains 100 % of variance."""
        X = np.random.randn(100, 1)
        _, evr = _pca_fuse(X)
        self.assertAlmostEqual(evr, 1.0, places=10)


class TestMeanFuse(unittest.TestCase):

    def test_output_shape(self):
        X = np.random.randn(200, 8)
        fused = _mean_fuse(X)
        self.assertEqual(fused.shape, (200,))

    def test_constant_column_handled(self):
        """A column with zero std must not cause a division-by-zero error."""
        X = np.random.randn(100, 4)
        X[:, 2] = 5.0  # constant column
        fused = _mean_fuse(X)
        self.assertFalse(np.any(np.isnan(fused)))


if __name__ == "__main__":
    unittest.main()
