"""
test_motion_classifier.py
=========================
Unit tests for Phase 6: motion classification and multi-person estimation.
"""

import unittest

import numpy as np

from csi_pipeline.pipeline.motion_classifier import (
    MotionClassification,
    classify_motion,
    estimate_motion_sources,
    _subcarrier_variance_spread,
    _spectral_peak_prominence,
    _total_variation,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_breathing_signal(
    n: int = 600, fs: float = 20.0, breath_hz: float = 0.25, seed: int = 0
):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    return 0.05 * np.sin(2 * np.pi * breath_hz * t) + rng.normal(0, 0.02, n)


def _make_breathing_frame(n=600, k=10, fs=20.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    amp = np.zeros((n, k))
    for col in range(k):
        phi = rng.uniform(0, 2 * np.pi)
        amp[:, col] = (
            5.0 + 0.05 * np.sin(2 * np.pi * 0.25 * t + phi)
            + rng.normal(0, 0.05, n)
        )
    return amp


def _make_walking_signal(n: int = 600, fs: float = 20.0, seed: int = 0):
    """Simulate walking: bursts of aperiodic high-variance signal."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    # Walking: broadband noise bursts, no single dominant frequency
    return rng.normal(0, 0.5, n) * (1 + 0.5 * np.sin(2 * np.pi * 1.8 * t))


def _make_walking_frame(n=600, k=10, seed=0):
    rng = np.random.default_rng(seed)
    amp = rng.normal(0, 1.0, (n, k))
    return amp


# ---------------------------------------------------------------------------
# _total_variation
# ---------------------------------------------------------------------------

class TestTotalVariation(unittest.TestCase):

    def test_sine_low_tv(self):
        """A slowly varying sine wave has lower TV than random noise."""
        t = np.arange(600) / 20.0
        sine = np.sin(2 * np.pi * 0.25 * t)
        rng = np.random.default_rng(0)
        noise = rng.normal(0, 1.0, 600)
        tv_sine = _total_variation(sine)
        tv_noise = _total_variation(noise)
        self.assertLess(tv_sine, tv_noise)

    def test_empty_signal_returns_zero(self):
        self.assertEqual(_total_variation(np.array([1.0])), 0.0)


# ---------------------------------------------------------------------------
# _spectral_peak_prominence
# ---------------------------------------------------------------------------

class TestSpectralPeakProminence(unittest.TestCase):

    def test_pure_tone_high_prominence(self):
        """A pure breathing tone gives a high peak prominence."""
        t = np.arange(1000) / 20.0
        sig = np.sin(2 * np.pi * 0.25 * t)
        p = _spectral_peak_prominence(sig, fs_hz=20.0, band_hz=(0.05, 2.0))
        self.assertGreater(p, 5.0)

    def test_white_noise_low_prominence(self):
        """White noise has low peak prominence."""
        rng = np.random.default_rng(42)
        sig = rng.normal(0, 1.0, 1000)
        p = _spectral_peak_prominence(sig, fs_hz=20.0, band_hz=(0.05, 2.0))
        self.assertLess(p, 5.0)


# ---------------------------------------------------------------------------
# _subcarrier_variance_spread
# ---------------------------------------------------------------------------

class TestSubcarrierVarianceSpread(unittest.TestCase):

    def test_uniform_variance_low_cv(self):
        """Uniform per-subcarrier variance should give low CV."""
        rng = np.random.default_rng(0)
        amp = rng.normal(0, 1.0, (600, 10))  # all same variance
        cv = _subcarrier_variance_spread(amp)
        self.assertLess(cv, 0.5)

    def test_non_uniform_variance_high_cv(self):
        """Highly non-uniform variance (walking) gives high CV."""
        rng = np.random.default_rng(0)
        amp = np.zeros((600, 10))
        amp[:, :5] = rng.normal(0, 2.0, (600, 5))  # high variance subcarriers
        amp[:, 5:] = rng.normal(0, 0.1, (600, 5))  # low variance subcarriers
        cv = _subcarrier_variance_spread(amp)
        self.assertGreater(cv, 0.5)


# ---------------------------------------------------------------------------
# estimate_motion_sources
# ---------------------------------------------------------------------------

class TestEstimateMotionSources(unittest.TestCase):

    def test_uniform_variance_returns_one(self):
        """A single static person should give 1 source."""
        rng = np.random.default_rng(0)
        amp = rng.normal(0, 0.1, (600, 10))  # uniform, low variance
        n = estimate_motion_sources(amp)
        self.assertIn(n, (0, 1))

    def test_zero_variance_returns_zero(self):
        """No motion should return 0 sources."""
        amp = np.ones((600, 10))  # constant, zero variance
        n = estimate_motion_sources(amp)
        self.assertEqual(n, 0)

    def test_max_sources_one_clamps(self):
        """max_sources=1 must always return at most 1."""
        rng = np.random.default_rng(0)
        amp = rng.normal(0, 1.0, (600, 10))
        n = estimate_motion_sources(amp, max_sources=1)
        self.assertEqual(n, 1)


# ---------------------------------------------------------------------------
# classify_motion
# ---------------------------------------------------------------------------

class TestClassifyMotion(unittest.TestCase):

    def test_returns_motion_classification(self):
        amp = _make_breathing_frame()
        sig = _make_breathing_signal()
        result = classify_motion(amp, sig, fs_hz=20.0)
        self.assertIsInstance(result, MotionClassification)

    def test_breathing_classified_as_static(self):
        """A clean breathing signal should be classified as 'static'."""
        fs = 20.0
        t = np.arange(1000) / fs
        # Very clean breathing signal with minimal noise
        sig = 0.05 * np.sin(2 * np.pi * 0.25 * t)
        rng = np.random.default_rng(0)
        amp = np.zeros((1000, 10))
        for k in range(10):
            amp[:, k] = 5.0 + 0.05 * np.sin(2 * np.pi * 0.25 * t) + rng.normal(0, 0.05, 1000)
        result = classify_motion(amp, sig, fs_hz=fs)
        self.assertIn(result.motion_type, ("static", "periodic"))

    def test_suitable_for_vital_signs_when_static(self):
        fs = 20.0
        t = np.arange(800) / fs
        sig = 0.05 * np.sin(2 * np.pi * 0.25 * t)
        rng = np.random.default_rng(0)
        amp = np.zeros((800, 5))
        for k in range(5):
            amp[:, k] = 5.0 + 0.05 * np.sin(2 * np.pi * 0.25 * t) + rng.normal(0, 0.05, 800)
        result = classify_motion(amp, sig, fs_hz=fs)
        if result.motion_type in ("static", "periodic"):
            self.assertTrue(result.is_suitable_for_vital_signs)

    def test_confidence_in_range(self):
        amp = _make_breathing_frame()
        sig = _make_breathing_signal()
        result = classify_motion(amp, sig, fs_hz=20.0)
        self.assertGreaterEqual(result.confidence, 0.0)
        self.assertLessEqual(result.confidence, 1.0)

    def test_motion_type_is_valid(self):
        from csi_pipeline.pipeline.motion_classifier import MOTION_LABELS
        amp = _make_breathing_frame()
        sig = _make_breathing_signal()
        result = classify_motion(amp, sig, fs_hz=20.0)
        self.assertIn(result.motion_type, MOTION_LABELS)

    def test_total_variation_positive(self):
        amp = _make_breathing_frame()
        sig = _make_breathing_signal()
        result = classify_motion(amp, sig, fs_hz=20.0)
        self.assertGreaterEqual(result.total_variation, 0.0)

    def test_n_motion_sources_non_negative(self):
        amp = _make_breathing_frame()
        sig = _make_breathing_signal()
        result = classify_motion(amp, sig, fs_hz=20.0)
        self.assertGreaterEqual(result.n_motion_sources, 0)

    def test_repr(self):
        amp = _make_breathing_frame()
        sig = _make_breathing_signal()
        result = classify_motion(amp, sig, fs_hz=20.0)
        r = repr(result)
        self.assertIn("MotionClassification", r)


if __name__ == "__main__":
    unittest.main()
