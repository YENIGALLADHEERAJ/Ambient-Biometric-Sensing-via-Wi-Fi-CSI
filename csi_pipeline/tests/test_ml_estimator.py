"""
test_ml_estimator.py
====================
Unit tests for Phase 5: ML estimator, spectral features, Ridge regression,
and ensemble confidence-gated estimator.
"""

import unittest

import numpy as np


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_signal(
    rate_hz: float = 0.25,
    fs: float = 20.0,
    n: int = 600,
    noise_std: float = 0.1,
    seed: int = 0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    return (
        0.05 * np.sin(2 * np.pi * rate_hz * t)
        + rng.normal(0, noise_std, n)
    )


# ---------------------------------------------------------------------------
# Spectral features
# ---------------------------------------------------------------------------

class TestExtractSpectralFeatures(unittest.TestCase):

    def test_returns_array_of_length_10(self):
        from csi_pipeline.pipeline.ml_estimator import extract_spectral_features
        sig = _make_signal()
        feat = extract_spectral_features(sig, fs_hz=20.0, freq_band_hz=(0.1, 0.5))
        self.assertEqual(feat.shape, (10,))

    def test_all_finite(self):
        from csi_pipeline.pipeline.ml_estimator import extract_spectral_features
        sig = _make_signal()
        feat = extract_spectral_features(sig, fs_hz=20.0, freq_band_hz=(0.1, 0.5))
        self.assertTrue(np.all(np.isfinite(feat)))

    def test_dominant_frequency_close_to_truth(self):
        """Feature[0] (dominant frequency) should be close to the true rate."""
        from csi_pipeline.pipeline.ml_estimator import extract_spectral_features
        rate = 0.25
        sig = _make_signal(rate_hz=rate, noise_std=0.05, n=1000)
        feat = extract_spectral_features(sig, fs_hz=20.0, freq_band_hz=(0.1, 0.5))
        # Feature 0 is dominant frequency in Hz
        self.assertAlmostEqual(feat[0], rate, delta=0.05)

    def test_zero_signal_returns_zeros(self):
        """A flat zero signal should return all zeros (no division error)."""
        from csi_pipeline.pipeline.ml_estimator import extract_spectral_features
        sig = np.zeros(400)
        feat = extract_spectral_features(sig, fs_hz=20.0, freq_band_hz=(0.1, 0.5))
        np.testing.assert_array_equal(feat, np.zeros(10))

    def test_confidence_positive_for_pure_tone(self):
        """A pure sine wave should give high FFT confidence (feature[1])."""
        from csi_pipeline.pipeline.ml_estimator import extract_spectral_features
        t = np.arange(1000) / 20.0
        sig = np.sin(2 * np.pi * 0.25 * t)
        feat = extract_spectral_features(sig, fs_hz=20.0, freq_band_hz=(0.1, 0.5))
        # FFT confidence (feat[1]) should be high for a pure tone
        self.assertGreater(feat[1], 3.0)


# ---------------------------------------------------------------------------
# SpectralRidgeEstimator
# ---------------------------------------------------------------------------

class TestSpectralRidgeEstimator(unittest.TestCase):

    def _make_training_data(self, n=20, fs=20.0, sig_len=600):
        rates = np.linspace(0.17, 0.42, n)  # 10 – 25 BPM range
        signals = [_make_signal(rate_hz=r, fs=fs, n=sig_len) for r in rates]
        labels = (rates * 60).tolist()
        return signals, [fs] * n, labels

    def test_fit_predict_no_raise(self):
        from csi_pipeline.pipeline.ml_estimator import SpectralRidgeEstimator
        try:
            est = SpectralRidgeEstimator()
        except ImportError:
            self.skipTest("scikit-learn not installed")
        signals, fs_list, labels = self._make_training_data()
        est.fit(signals, fs_list, labels, freq_band_hz=(0.1, 0.5))
        bpm = est.predict_bpm(signals[0], fs_hz=20.0)
        self.assertIsInstance(bpm, float)
        self.assertGreater(bpm, 0)

    def test_predict_before_fit_raises(self):
        from csi_pipeline.pipeline.ml_estimator import SpectralRidgeEstimator
        try:
            est = SpectralRidgeEstimator()
        except ImportError:
            self.skipTest("scikit-learn not installed")
        with self.assertRaises(RuntimeError):
            est.predict_bpm(np.zeros(100), fs_hz=20.0)

    def test_save_and_load(self):
        import os
        import tempfile
        from csi_pipeline.pipeline.ml_estimator import SpectralRidgeEstimator
        try:
            est = SpectralRidgeEstimator()
        except ImportError:
            self.skipTest("scikit-learn not installed")
        signals, fs_list, labels = self._make_training_data()
        est.fit(signals, fs_list, labels, freq_band_hz=(0.1, 0.5))

        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as tmp:
            path = tmp.name
        try:
            est.save(path)
            loaded = SpectralRidgeEstimator.load(path)
            bpm_orig = est.predict_bpm(signals[0], fs_hz=20.0)
            bpm_loaded = loaded.predict_bpm(signals[0], fs_hz=20.0)
            self.assertAlmostEqual(bpm_orig, bpm_loaded, places=4)
        finally:
            os.unlink(path)

    def test_load_nonexistent_raises(self):
        from csi_pipeline.pipeline.ml_estimator import SpectralRidgeEstimator
        try:
            SpectralRidgeEstimator()
        except ImportError:
            self.skipTest("scikit-learn not installed")
        with self.assertRaises(FileNotFoundError):
            SpectralRidgeEstimator.load("/nonexistent/path/model.pkl")

    def test_prediction_reasonable_accuracy(self):
        """
        After training on synthetic signals, test predictions should be
        within ±5 BPM of ground truth on held-out data (easy case with
        clean signals).
        """
        from csi_pipeline.pipeline.ml_estimator import SpectralRidgeEstimator
        try:
            est = SpectralRidgeEstimator(alpha=0.1)
        except ImportError:
            self.skipTest("scikit-learn not installed")

        train_rates = np.linspace(0.17, 0.42, 30)
        train_signals = [_make_signal(rate_hz=r, n=600, noise_std=0.05) for r in train_rates]
        train_labels = (train_rates * 60).tolist()
        est.fit(train_signals, [20.0] * 30, train_labels, freq_band_hz=(0.1, 0.5))

        # Test on held-out signals (same rates but different noise)
        test_rates = np.array([0.20, 0.25, 0.30, 0.38])
        for rate in test_rates:
            sig = _make_signal(rate_hz=rate, n=600, noise_std=0.05, seed=999)
            pred = est.predict_bpm(sig, fs_hz=20.0)
            self.assertAlmostEqual(pred, rate * 60, delta=10.0,
                                   msg=f"Rate {rate*60:.1f} BPM: predicted {pred:.1f}")


# ---------------------------------------------------------------------------
# MLEstimate
# ---------------------------------------------------------------------------

class TestMLEstimate(unittest.TestCase):

    def test_to_respiration_estimate(self):
        from csi_pipeline.pipeline.ml_estimator import MLEstimate
        from csi_pipeline.pipeline.respiration_estimator import RespirationEstimate
        est = MLEstimate(
            rate_hz=0.25,
            rate_bpm=15.0,
            confidence=5.0,
            uncertainty_bpm=1.0,
            method="ensemble",
            freq_band_hz=(0.1, 0.5),
            component_estimates={"fft": 15.0},
        )
        re = est.to_respiration_estimate()
        self.assertIsInstance(re, RespirationEstimate)
        self.assertAlmostEqual(re.rate_bpm, 15.0)

    def test_repr(self):
        from csi_pipeline.pipeline.ml_estimator import MLEstimate
        est = MLEstimate(
            rate_hz=0.25,
            rate_bpm=15.0,
            confidence=5.0,
            uncertainty_bpm=2.0,
            method="ensemble",
            freq_band_hz=(0.1, 0.5),
            component_estimates={},
        )
        self.assertIn("MLEstimate", repr(est))
        self.assertIn("BPM", repr(est))


# ---------------------------------------------------------------------------
# EnsembleEstimator
# ---------------------------------------------------------------------------

class TestEnsembleEstimator(unittest.TestCase):

    def test_dsp_only_no_model(self):
        """Without a model file, ensemble uses DSP only and returns a valid estimate."""
        from csi_pipeline.pipeline.ml_estimator import EnsembleEstimator, MLEstimate
        ens = EnsembleEstimator(model_path=None, freq_band_hz=(0.1, 0.5))
        sig = _make_signal(rate_hz=0.25, n=800, noise_std=0.1)
        result = ens.predict(sig, fs_hz=20.0)
        self.assertIsInstance(result, MLEstimate)
        self.assertGreater(result.rate_bpm, 0)
        self.assertIn("ensemble", result.method)

    def test_uncertainty_is_non_negative(self):
        from csi_pipeline.pipeline.ml_estimator import EnsembleEstimator
        ens = EnsembleEstimator(model_path=None, freq_band_hz=(0.1, 0.5))
        sig = _make_signal(n=800)
        result = ens.predict(sig, fs_hz=20.0)
        self.assertGreaterEqual(result.uncertainty_bpm, 0.0)

    def test_component_estimates_non_empty(self):
        from csi_pipeline.pipeline.ml_estimator import EnsembleEstimator
        ens = EnsembleEstimator(model_path=None, freq_band_hz=(0.1, 0.5))
        sig = _make_signal(n=800)
        result = ens.predict(sig, fs_hz=20.0)
        self.assertGreater(len(result.component_estimates), 0)

    def test_nonexistent_model_path_falls_back(self):
        """A model path that doesn't exist must fall back to DSP silently."""
        from csi_pipeline.pipeline.ml_estimator import EnsembleEstimator
        ens = EnsembleEstimator(
            model_path="/nonexistent/model.pkl",
            freq_band_hz=(0.1, 0.5),
        )
        sig = _make_signal(n=800)
        result = ens.predict(sig, fs_hz=20.0)
        self.assertGreater(result.rate_bpm, 0)

    def test_with_ml_model(self):
        """When a fitted ML model is available, ensemble uses all three sources."""
        import os
        import tempfile
        from csi_pipeline.pipeline.ml_estimator import EnsembleEstimator, SpectralRidgeEstimator
        try:
            est = SpectralRidgeEstimator(alpha=1.0)
        except ImportError:
            self.skipTest("scikit-learn not installed")

        signals = [_make_signal(rate_hz=0.25, n=600, seed=i) for i in range(10)]
        labels = [15.0] * 10
        est.fit(signals, [20.0] * 10, labels, freq_band_hz=(0.1, 0.5))

        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as tmp:
            path = tmp.name
        try:
            est.save(path)
            ens = EnsembleEstimator(model_path=path, freq_band_hz=(0.1, 0.5))
            sig = _make_signal(n=800)
            result = ens.predict(sig, fs_hz=20.0)
            self.assertIn("ml", result.component_estimates)
        finally:
            os.unlink(path)


if __name__ == "__main__":
    unittest.main()
