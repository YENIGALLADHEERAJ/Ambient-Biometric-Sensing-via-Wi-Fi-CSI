"""
test_cardiac_pipeline.py
========================
Tests for Phase 3: heart-rate extraction, harmonic notch filters,
cardiac feature extraction, dual-vital pipeline, and heart-rate estimation.
"""

import unittest

import numpy as np

from csi_pipeline.pipeline.ingestion import CSIFrame
from csi_pipeline.pipeline.filters import (
    CardiacFilterConfig,
    FilterConfig,
    apply_harmonic_notch_filter,
    design_cardiac_bandpass_filter,
    design_harmonic_notch_filters,
    filter_cardiac_csi_frame,
    filter_csi_frame,
)
from csi_pipeline.pipeline.feature_extraction import (
    extract_cardiac_features,
    extract_features,
)
from csi_pipeline.pipeline.respiration_estimator import estimate_heart_rate


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_dual_frame(
    n_samples: int = 600,
    n_subcarriers: int = 10,
    fs_hz: float = 20.0,
    breath_freq: float = 0.25,
    cardiac_freq: float = 1.1,
    breath_amp: float = 0.05,
    cardiac_amp: float = 0.008,
    noise_std: float = 0.3,
    seed: int = 42,
) -> CSIFrame:
    """Build a CSIFrame embedding both breathing and cardiac sinusoids."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples) / fs_hz
    sub_indices = np.arange(n_subcarriers, dtype=np.int32)

    amplitude = np.zeros((n_samples, n_subcarriers))
    phase = np.zeros((n_samples, n_subcarriers))

    for k in range(n_subcarriers):
        phi_b = rng.uniform(0, 2 * np.pi)
        phi_c = rng.uniform(0, 2 * np.pi)
        breath = breath_amp * np.sin(2 * np.pi * breath_freq * t + phi_b)
        cardiac = cardiac_amp * np.sin(2 * np.pi * cardiac_freq * t + phi_c)
        amplitude[:, k] = 5.0 + breath + cardiac + rng.normal(0, noise_std, n_samples)
        phase[:, k] = breath * 1.6 + cardiac * 1.6 + rng.normal(0, noise_std * 0.8, n_samples)

    return CSIFrame(
        timestamps=t,
        subcarrier_indices=sub_indices,
        amplitude=amplitude,
        phase=phase,
        fs_hz=fs_hz,
    )


# ---------------------------------------------------------------------------
# CardiacFilterConfig
# ---------------------------------------------------------------------------

class TestCardiacFilterConfig(unittest.TestCase):

    def test_design_cardiac_bandpass_returns_sos(self):
        config = CardiacFilterConfig(lowcut_hz=0.8, highcut_hz=2.5, order=4)
        sos = design_cardiac_bandpass_filter(config, fs_hz=20.0)
        self.assertEqual(sos.ndim, 2)
        self.assertEqual(sos.shape[1], 6)

    def test_cardiac_highcut_above_nyquist_raises(self):
        config = CardiacFilterConfig(lowcut_hz=0.8, highcut_hz=11.0, order=4)
        with self.assertRaises(ValueError):
            design_cardiac_bandpass_filter(config, fs_hz=20.0)

    def test_cardiac_filter_attenuates_breathing(self):
        """A 0.25 Hz breathing tone must be severely attenuated by the cardiac filter."""
        fs = 20.0
        n = 2000
        t = np.arange(n) / fs
        signal = np.sin(2 * np.pi * 0.25 * t).reshape(-1, 1)  # pure breathing tone
        config = CardiacFilterConfig(lowcut_hz=0.8, highcut_hz=2.5, order=4)
        sos = design_cardiac_bandpass_filter(config, fs_hz=fs)
        from csi_pipeline.pipeline.filters import apply_bandpass_filter
        filtered = apply_bandpass_filter(signal, sos)
        energy_in = np.sum(signal ** 2)
        energy_out = np.sum(filtered ** 2)
        # Must attenuate by > 99 %
        self.assertLess(energy_out / energy_in, 0.01)

    def test_cardiac_filter_passes_cardiac_tone(self):
        """A 1.1 Hz cardiac tone should survive the cardiac bandpass filter."""
        fs = 20.0
        n = 2000
        t = np.arange(n) / fs
        signal = np.sin(2 * np.pi * 1.1 * t).reshape(-1, 1)
        config = CardiacFilterConfig(lowcut_hz=0.8, highcut_hz=2.5, order=4)
        sos = design_cardiac_bandpass_filter(config, fs_hz=fs)
        from csi_pipeline.pipeline.filters import apply_bandpass_filter
        filtered = apply_bandpass_filter(signal, sos)
        energy_in = np.sum(signal ** 2)
        energy_out = np.sum(filtered ** 2)
        self.assertGreater(energy_out / energy_in, 0.5)


# ---------------------------------------------------------------------------
# Harmonic notch filter
# ---------------------------------------------------------------------------

class TestHarmonicNotchFilter(unittest.TestCase):

    def test_design_returns_list(self):
        notches = design_harmonic_notch_filters(0.25, fs_hz=20.0, max_harmonic=4)
        self.assertIsInstance(notches, list)
        self.assertGreater(len(notches), 0)

    def test_only_harmonics_below_nyquist(self):
        notches = design_harmonic_notch_filters(1.0, fs_hz=4.0, max_harmonic=10)
        # Nyquist = 2 Hz; only harmonics < 2 Hz: 1.0 Hz
        self.assertEqual(len(notches), 1)

    def test_notch_attenuates_fundamental(self):
        """The fundamental at 0.25 Hz must be attenuated after notch filtering."""
        fs = 20.0
        n = 2000
        t = np.arange(n) / fs
        signal = np.sin(2 * np.pi * 0.25 * t).reshape(-1, 1)
        notches = design_harmonic_notch_filters(0.25, fs_hz=fs, max_harmonic=1)
        filtered = apply_harmonic_notch_filter(signal, notches)
        energy_in = np.sum(signal ** 2)
        energy_out = np.sum(filtered ** 2)
        # Notch should reduce energy significantly
        self.assertLess(energy_out / energy_in, 0.5)

    def test_empty_notch_list_returns_copy(self):
        """An empty notch list must return an unchanged copy."""
        signal = np.random.randn(400, 5)
        result = apply_harmonic_notch_filter(signal, [])
        np.testing.assert_array_equal(result, signal)

    def test_output_shape_preserved(self):
        """Output shape must equal input shape after notch filtering."""
        signal = np.random.randn(600, 10)
        notches = design_harmonic_notch_filters(0.25, fs_hz=20.0, max_harmonic=2)
        result = apply_harmonic_notch_filter(signal, notches)
        self.assertEqual(result.shape, signal.shape)


# ---------------------------------------------------------------------------
# filter_cardiac_csi_frame
# ---------------------------------------------------------------------------

class TestFilterCardiacCSIFrame(unittest.TestCase):

    def test_returns_csi_frame(self):
        frame = _make_dual_frame()
        cardiac_frame = filter_cardiac_csi_frame(frame)
        self.assertEqual(cardiac_frame.amplitude.shape, frame.amplitude.shape)
        self.assertEqual(cardiac_frame.phase.shape, frame.phase.shape)

    def test_metadata_preserved(self):
        frame = _make_dual_frame()
        cardiac_frame = filter_cardiac_csi_frame(frame)
        np.testing.assert_array_equal(cardiac_frame.timestamps, frame.timestamps)
        np.testing.assert_array_equal(cardiac_frame.subcarrier_indices, frame.subcarrier_indices)
        self.assertEqual(cardiac_frame.fs_hz, frame.fs_hz)

    def test_with_breathing_notch(self):
        """Passing breathing_freq_hz must not raise and must produce valid output."""
        frame = _make_dual_frame()
        cardiac_frame = filter_cardiac_csi_frame(
            frame, breathing_freq_hz=0.25, notch_max_harmonic=3
        )
        self.assertFalse(np.any(np.isnan(cardiac_frame.amplitude)))

    def test_cardiac_frequency_detectable(self):
        """
        After cardiac filtering with harmonic suppression, the cardiac
        frequency (1.1 Hz) should be the dominant FFT bin.
        """
        cardiac_freq = 1.1
        fs = 20.0
        n = 800
        t = np.arange(n) / fs
        rng = np.random.default_rng(0)
        # Strong cardiac + strong breathing harmonic
        signal = (
            0.05 * np.sin(2 * np.pi * 0.25 * t)  # breathing
            + 0.05 * np.sin(2 * np.pi * 0.5 * t)  # 2nd harmonic of breathing
            + 0.05 * np.sin(2 * np.pi * cardiac_freq * t)   # cardiac
            + rng.normal(0, 0.2, n)
        )
        frame = CSIFrame(
            timestamps=t,
            subcarrier_indices=np.array([0], dtype=np.int32),
            amplitude=signal.reshape(-1, 1),
            phase=signal.reshape(-1, 1),
            fs_hz=fs,
        )
        cardiac_frame = filter_cardiac_csi_frame(
            frame,
            CardiacFilterConfig(lowcut_hz=0.8, highcut_hz=2.5),
            breathing_freq_hz=0.25,
            notch_max_harmonic=4,
        )
        fft_vals = np.abs(np.fft.rfft(cardiac_frame.amplitude[:, 0]))
        freqs = np.fft.rfftfreq(n, d=1.0 / fs)
        # Restrict to cardiac band and check peak
        mask = (freqs >= 0.8) & (freqs <= 2.5)
        dominant = freqs[mask][np.argmax(fft_vals[mask])]
        self.assertAlmostEqual(dominant, cardiac_freq, delta=0.15)


# ---------------------------------------------------------------------------
# extract_cardiac_features
# ---------------------------------------------------------------------------

class TestExtractCardiacFeatures(unittest.TestCase):

    def test_returns_extraction_result(self):
        from csi_pipeline.pipeline.feature_extraction import ExtractionResult
        frame = _make_dual_frame()
        cardiac_frame = filter_cardiac_csi_frame(frame)
        result = extract_cardiac_features(cardiac_frame)
        self.assertIsInstance(result, ExtractionResult)

    def test_signal_shape(self):
        frame = _make_dual_frame()
        cardiac_frame = filter_cardiac_csi_frame(frame)
        result = extract_cardiac_features(cardiac_frame)
        self.assertEqual(result.signal.shape, (frame.n_samples,))

    def test_method_prefixed_with_cardiac(self):
        frame = _make_dual_frame()
        cardiac_frame = filter_cardiac_csi_frame(frame)
        result = extract_cardiac_features(cardiac_frame)
        self.assertTrue(result.method.startswith("cardiac_"))

    def test_mean_method(self):
        frame = _make_dual_frame()
        cardiac_frame = filter_cardiac_csi_frame(frame)
        result = extract_cardiac_features(cardiac_frame, method="mean")
        self.assertEqual(result.method, "cardiac_mean")
        self.assertIsNone(result.explained_variance_ratio)

    def test_invalid_method_raises(self):
        frame = _make_dual_frame()
        with self.assertRaises(ValueError):
            extract_cardiac_features(frame, method="bad")  # type: ignore[arg-type]

    def test_signal_is_zero_mean(self):
        frame = _make_dual_frame()
        cardiac_frame = filter_cardiac_csi_frame(frame)
        result = extract_cardiac_features(cardiac_frame)
        self.assertAlmostEqual(float(result.signal.mean()), 0.0, places=10)


# ---------------------------------------------------------------------------
# estimate_heart_rate
# ---------------------------------------------------------------------------

class TestEstimateHeartRate(unittest.TestCase):

    def _make_cardiac_signal(
        self,
        cardiac_freq: float = 1.1,
        fs: float = 20.0,
        n: int = 800,
        seed: int = 0,
    ) -> np.ndarray:
        rng = np.random.default_rng(seed)
        t = np.arange(n) / fs
        return (
            0.05 * np.sin(2 * np.pi * cardiac_freq * t)
            + rng.normal(0, 0.1, n)
        )

    def test_returns_respiration_estimate(self):
        from csi_pipeline.pipeline.respiration_estimator import RespirationEstimate
        signal = self._make_cardiac_signal()
        est = estimate_heart_rate(signal, fs_hz=20.0)
        self.assertIsInstance(est, RespirationEstimate)

    def test_method_prefixed_with_cardiac(self):
        signal = self._make_cardiac_signal()
        est = estimate_heart_rate(signal, fs_hz=20.0)
        self.assertTrue(est.method.startswith("cardiac_"))

    def test_rate_in_cardiac_range(self):
        """Estimated heart rate should be within ±20 BPM of truth."""
        cardiac_freq = 1.1  # 66 BPM
        signal = self._make_cardiac_signal(cardiac_freq=cardiac_freq, n=1200)
        est = estimate_heart_rate(signal, fs_hz=20.0)
        self.assertAlmostEqual(est.rate_bpm, cardiac_freq * 60, delta=20.0)

    def test_above_nyquist_raises(self):
        signal = self._make_cardiac_signal()
        with self.assertRaises(ValueError):
            estimate_heart_rate(signal, fs_hz=4.0, freq_band_hz=(0.8, 2.5))

    def test_fft_method(self):
        signal = self._make_cardiac_signal(n=1200)
        est = estimate_heart_rate(signal, fs_hz=20.0, method="fft")
        self.assertIn("cardiac_fft", est.method)

    def test_stft_method(self):
        signal = self._make_cardiac_signal(n=1200)
        est = estimate_heart_rate(signal, fs_hz=20.0, method="stft")
        self.assertIn("cardiac_stft", est.method)


# ---------------------------------------------------------------------------
# DualVitalResult / run_dual_pipeline
# ---------------------------------------------------------------------------

class TestRunDualPipeline(unittest.TestCase):

    def _write_temp_csv(self, n_samples: int = 600) -> str:
        import tempfile
        import csv as _csv
        frame = _make_dual_frame(n_samples=n_samples)
        T, K = frame.amplitude.shape
        rows = []
        for t_idx in range(T):
            for k in range(K):
                rows.append({
                    "timestamp_s": frame.timestamps[t_idx],
                    "subcarrier_idx": int(frame.subcarrier_indices[k]),
                    "amplitude": frame.amplitude[t_idx, k],
                    "phase_rad": frame.phase[t_idx, k],
                })
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".csv", delete=False, newline=""
        ) as tmp:
            writer = _csv.DictWriter(
                tmp,
                fieldnames=["timestamp_s", "subcarrier_idx", "amplitude", "phase_rad"],
            )
            writer.writeheader()
            writer.writerows(rows)
            return tmp.name

    def test_dual_pipeline_returns_result(self):
        from csi_pipeline.pipeline.processor import run_dual_pipeline, DualVitalResult
        import os
        csv_path = self._write_temp_csv()
        try:
            result = run_dual_pipeline(csv_path, verbose=False)
            self.assertIsInstance(result, DualVitalResult)
        finally:
            os.unlink(csv_path)

    def test_dual_pipeline_resp_rate_positive(self):
        from csi_pipeline.pipeline.processor import run_dual_pipeline
        import os
        csv_path = self._write_temp_csv()
        try:
            result = run_dual_pipeline(csv_path, verbose=False)
            self.assertGreater(result.resp_estimate.rate_bpm, 0)
        finally:
            os.unlink(csv_path)

    def test_dual_pipeline_hr_rate_positive(self):
        from csi_pipeline.pipeline.processor import run_dual_pipeline
        import os
        csv_path = self._write_temp_csv()
        try:
            result = run_dual_pipeline(csv_path, verbose=False)
            self.assertGreater(result.cardiac_estimate.rate_bpm, 0)
        finally:
            os.unlink(csv_path)

    def test_dual_pipeline_repr(self):
        from csi_pipeline.pipeline.processor import run_dual_pipeline
        import os
        csv_path = self._write_temp_csv()
        try:
            result = run_dual_pipeline(csv_path, verbose=False)
            r = repr(result)
            self.assertIn("DualVitalResult", r)
            self.assertIn("BPM", r)
        finally:
            os.unlink(csv_path)


if __name__ == "__main__":
    unittest.main()
