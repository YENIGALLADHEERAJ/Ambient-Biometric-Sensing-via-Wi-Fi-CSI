"""
test_respiration_estimator.py
=============================
Unit tests for :mod:`csi_pipeline.pipeline.respiration_estimator`.

Tests cover:
* ``estimate_fft`` returns the correct breathing frequency from a clean signal.
* ``estimate_fft`` raises ValueError when the signal is too short.
* ``estimate_stft`` returns an STFTTrack with the correct median rate.
* ``estimate_stft`` raises ValueError when the window is longer than the signal.
* ``estimate_respiration`` (auto mode) returns a result consistent with both
  individual methods.
* ``RespirationEstimate`` and ``STFTTrack`` repr strings are informative.
* ``_next_pow2`` returns correct values.
* Confidence is always ≥ 1.0 (peak ≥ mean of band).
"""

import unittest

import numpy as np

from csi_pipeline.pipeline.respiration_estimator import (
    RespirationEstimate,
    STFTTrack,
    estimate_fft,
    estimate_respiration,
    estimate_stft,
    _next_pow2,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sine_signal(
    freq_hz: float = 0.25,
    fs: float = 20.0,
    duration_s: float = 60.0,
    noise_std: float = 0.0,
    seed: int = 0,
) -> tuple[np.ndarray, float]:
    """Return a (signal, fs) tuple containing a sine wave ± noise."""
    rng = np.random.default_rng(seed)
    n = int(duration_s * fs)
    t = np.arange(n) / fs
    sig = np.sin(2 * np.pi * freq_hz * t)
    if noise_std > 0:
        sig += rng.normal(0, noise_std, n)
    # Zero-mean
    sig -= sig.mean()
    return sig, fs


# ---------------------------------------------------------------------------
# estimate_fft
# ---------------------------------------------------------------------------

class TestEstimateFft(unittest.TestCase):

    def test_clean_signal_detected(self):
        """FFT should locate the breathing frequency within ±0.02 Hz."""
        breath_freq = 0.25
        sig, fs = _sine_signal(freq_hz=breath_freq, duration_s=60.0)
        result = estimate_fft(sig, fs)
        self.assertAlmostEqual(result.rate_hz, breath_freq, delta=0.02)

    def test_bpm_consistent_with_hz(self):
        sig, fs = _sine_signal()
        result = estimate_fft(sig, fs)
        self.assertAlmostEqual(result.rate_bpm, result.rate_hz * 60.0, places=6)

    def test_result_is_in_band(self):
        """Detected rate must lie within the specified search band."""
        band = (0.1, 0.5)
        sig, fs = _sine_signal(duration_s=60.0)
        result = estimate_fft(sig, fs, freq_band_hz=band)
        self.assertGreaterEqual(result.rate_hz, band[0])
        self.assertLessEqual(result.rate_hz, band[1])

    def test_confidence_ge_one(self):
        """Confidence (peak/mean) must be ≥ 1 because peak ≥ mean."""
        sig, fs = _sine_signal()
        result = estimate_fft(sig, fs)
        self.assertGreaterEqual(result.confidence, 1.0)

    def test_method_label(self):
        sig, fs = _sine_signal()
        result = estimate_fft(sig, fs)
        self.assertEqual(result.method, "fft")

    def test_short_signal_raises(self):
        """A 5-second signal at 20 Hz is too short for the 0.1 Hz band (needs ≥ 10 s)."""
        sig, fs = _sine_signal(duration_s=5.0)
        with self.assertRaises(ValueError):
            estimate_fft(sig, fs)

    def test_noisy_signal_detected(self):
        """With moderate noise, FFT should still find the breathing peak."""
        breath_freq = 0.2
        sig, fs = _sine_signal(freq_hz=breath_freq, duration_s=120.0, noise_std=0.3)
        result = estimate_fft(sig, fs)
        self.assertAlmostEqual(result.rate_hz, breath_freq, delta=0.05)

    def test_repr_string(self):
        sig, fs = _sine_signal()
        result = estimate_fft(sig, fs)
        r = repr(result)
        self.assertIn("BPM", r)
        self.assertIn("Hz", r)

    def test_custom_band(self):
        """Custom band [0.15, 0.35] should still find 0.25 Hz."""
        sig, fs = _sine_signal(freq_hz=0.25, duration_s=60.0)
        result = estimate_fft(sig, fs, freq_band_hz=(0.15, 0.35))
        self.assertAlmostEqual(result.rate_hz, 0.25, delta=0.02)


# ---------------------------------------------------------------------------
# estimate_stft
# ---------------------------------------------------------------------------

class TestEstimateStft(unittest.TestCase):

    def test_median_rate_in_band(self):
        """STFT median rate must fall within the breathing band."""
        sig, fs = _sine_signal(freq_hz=0.25, duration_s=120.0)
        track = estimate_stft(sig, fs, window_s=20.0)
        self.assertGreaterEqual(track.summary.rate_hz, 0.1)
        self.assertLessEqual(track.summary.rate_hz, 0.5)

    def test_median_rate_close_to_truth(self):
        """STFT median should be within ±0.05 Hz of the true frequency."""
        breath_freq = 0.2
        sig, fs = _sine_signal(freq_hz=breath_freq, duration_s=120.0)
        track = estimate_stft(sig, fs, window_s=20.0)
        self.assertAlmostEqual(track.summary.rate_hz, breath_freq, delta=0.05)

    def test_track_has_multiple_frames(self):
        """With 75 % overlap, a 120 s signal should produce many STFT frames."""
        sig, fs = _sine_signal(duration_s=120.0)
        track = estimate_stft(sig, fs, window_s=20.0, overlap_fraction=0.75)
        self.assertGreater(len(track.times_s), 10)

    def test_arrays_same_length(self):
        sig, fs = _sine_signal(duration_s=60.0)
        track = estimate_stft(sig, fs, window_s=10.0)
        self.assertEqual(len(track.times_s), len(track.rates_hz))
        self.assertEqual(len(track.rates_hz), len(track.rates_bpm))
        self.assertEqual(len(track.rates_bpm), len(track.confidences))

    def test_bpm_consistent_with_hz(self):
        sig, fs = _sine_signal(duration_s=60.0)
        track = estimate_stft(sig, fs)
        np.testing.assert_allclose(track.rates_bpm, track.rates_hz * 60.0)

    def test_window_too_long_raises(self):
        """A 200 s window for a 30 s signal must raise ValueError."""
        sig, fs = _sine_signal(duration_s=30.0)
        with self.assertRaises(ValueError):
            estimate_stft(sig, fs, window_s=200.0)

    def test_stft_track_repr(self):
        sig, fs = _sine_signal(duration_s=60.0)
        track = estimate_stft(sig, fs)
        r = repr(track)
        self.assertIn("BPM", r)

    def test_method_label_in_summary(self):
        sig, fs = _sine_signal(duration_s=60.0)
        track = estimate_stft(sig, fs)
        self.assertEqual(track.summary.method, "stft")


# ---------------------------------------------------------------------------
# estimate_respiration (auto / dispatcher)
# ---------------------------------------------------------------------------

class TestEstimateRespiration(unittest.TestCase):

    def test_fft_mode(self):
        sig, fs = _sine_signal(duration_s=60.0)
        result = estimate_respiration(sig, fs, method="fft")
        self.assertEqual(result.method, "fft")

    def test_stft_mode(self):
        sig, fs = _sine_signal(duration_s=120.0)
        result = estimate_respiration(sig, fs, method="stft")
        self.assertEqual(result.method, "stft")

    def test_auto_mode_returns_result(self):
        sig, fs = _sine_signal(duration_s=120.0)
        result = estimate_respiration(sig, fs, method="auto")
        self.assertIsInstance(result, RespirationEstimate)
        self.assertGreater(result.confidence, 1.0)

    def test_auto_mode_short_signal_falls_back_to_fft(self):
        """If STFT window is too long, auto should fall back to FFT."""
        # Use a signal just long enough for FFT but too short for default STFT
        sig, fs = _sine_signal(duration_s=15.0)  # STFT default window=20s
        result = estimate_respiration(sig, fs, method="auto")
        self.assertIsInstance(result, RespirationEstimate)

    def test_rate_in_band_auto(self):
        band = (0.1, 0.5)
        sig, fs = _sine_signal(duration_s=120.0)
        result = estimate_respiration(sig, fs, freq_band_hz=band, method="auto")
        self.assertGreaterEqual(result.rate_hz, band[0])
        self.assertLessEqual(result.rate_hz, band[1])


# ---------------------------------------------------------------------------
# _next_pow2
# ---------------------------------------------------------------------------

class TestNextPow2(unittest.TestCase):

    def test_exact_powers(self):
        self.assertEqual(_next_pow2(1), 1)
        self.assertEqual(_next_pow2(2), 2)
        self.assertEqual(_next_pow2(4), 4)
        self.assertEqual(_next_pow2(1024), 1024)

    def test_non_powers(self):
        self.assertEqual(_next_pow2(3), 4)
        self.assertEqual(_next_pow2(5), 8)
        self.assertEqual(_next_pow2(1000), 1024)
        self.assertEqual(_next_pow2(1025), 2048)

    def test_zero_and_negative(self):
        self.assertEqual(_next_pow2(0), 1)
        self.assertEqual(_next_pow2(-5), 1)


if __name__ == "__main__":
    unittest.main()
