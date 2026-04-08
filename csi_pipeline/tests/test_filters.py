"""
test_filters.py
===============
Unit tests for :mod:`csi_pipeline.pipeline.filters`.

Tests cover:
* ``design_bandpass_filter`` returns a valid SOS matrix.
* Invalid filter configurations raise ValueError with informative messages.
* ``apply_bandpass_filter`` attenuates out-of-band energy.
* ``filter_csi_frame`` preserves CSIFrame dimensions and metadata.
* The breathing-frequency component (0.25 Hz) survives bandpass filtering
  at a detectable SNR after filtering a synthetic signal.
"""

import unittest

import numpy as np

from csi_pipeline.pipeline.filters import (
    FilterConfig,
    apply_bandpass_filter,
    design_bandpass_filter,
    filter_csi_frame,
)
from csi_pipeline.pipeline.ingestion import CSIFrame


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_frame(
    n_samples: int = 400,
    n_subcarriers: int = 4,
    fs_hz: float = 20.0,
    breath_freq: float = 0.25,
    noise_std: float = 0.5,
    amp_breath: float = 0.05,
    seed: int = 0,
) -> CSIFrame:
    """
    Build a synthetic CSIFrame with an embedded breathing sine wave.

    The breathing component is intentionally small relative to noise
    (similar to the mock data generator SNR) so that tests confirm the
    filter actually recovers the signal.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples) / fs_hz
    sub_indices = np.arange(n_subcarriers, dtype=np.int32)

    amplitude = np.zeros((n_samples, n_subcarriers))
    phase = np.zeros((n_samples, n_subcarriers))

    for k in range(n_subcarriers):
        phi = rng.uniform(0, 2 * np.pi)
        sine = amp_breath * np.sin(2 * np.pi * breath_freq * t + phi)
        amplitude[:, k] = 5.0 + sine + rng.normal(0, noise_std, n_samples)
        phase[:, k] = sine * 1.6 + rng.normal(0, noise_std * 0.8, n_samples)

    return CSIFrame(
        timestamps=t,
        subcarrier_indices=sub_indices,
        amplitude=amplitude,
        phase=phase,
        fs_hz=fs_hz,
    )


# ---------------------------------------------------------------------------
# FilterConfig / design_bandpass_filter
# ---------------------------------------------------------------------------

class TestDesignBandpassFilter(unittest.TestCase):
    """Tests for filter design validation and SOS shape."""

    def test_valid_config_returns_sos(self):
        config = FilterConfig(lowcut_hz=0.1, highcut_hz=0.5, order=4)
        sos = design_bandpass_filter(config, fs_hz=20.0)
        # SOS matrix must be 2-D with 6 columns
        self.assertEqual(sos.ndim, 2)
        self.assertEqual(sos.shape[1], 6)

    def test_highcut_above_nyquist_raises(self):
        config = FilterConfig(lowcut_hz=0.1, highcut_hz=11.0, order=4)
        with self.assertRaises(ValueError):
            design_bandpass_filter(config, fs_hz=20.0)

    def test_lowcut_zero_raises(self):
        config = FilterConfig(lowcut_hz=0.0, highcut_hz=0.5, order=4)
        with self.assertRaises(ValueError):
            design_bandpass_filter(config, fs_hz=20.0)

    def test_lowcut_above_highcut_raises(self):
        config = FilterConfig(lowcut_hz=0.5, highcut_hz=0.1, order=4)
        with self.assertRaises(ValueError):
            design_bandpass_filter(config, fs_hz=20.0)

    def test_lowcut_equals_highcut_raises(self):
        config = FilterConfig(lowcut_hz=0.3, highcut_hz=0.3, order=4)
        with self.assertRaises(ValueError):
            design_bandpass_filter(config, fs_hz=20.0)

    def test_sos_rows_for_order_4(self):
        """scipy.signal.butter(N, bandpass, output='sos') returns N sections."""
        config = FilterConfig(lowcut_hz=0.1, highcut_hz=0.5, order=4)
        sos = design_bandpass_filter(config, fs_hz=20.0)
        # butter() with a bandpass type and output='sos' returns exactly N
        # second-order sections (one per pole pair after the lowpass→bandpass
        # frequency transformation collapses conjugate pairs).
        self.assertEqual(sos.shape[0], config.order)


# ---------------------------------------------------------------------------
# apply_bandpass_filter
# ---------------------------------------------------------------------------

class TestApplyBandpassFilter(unittest.TestCase):
    """Tests for the signal-level filter application."""

    def _make_signal(self, freq_hz: float, fs: float = 20.0, n: int = 400) -> np.ndarray:
        """Return a pure sinusoid as a (n, 1) matrix."""
        t = np.arange(n) / fs
        return (np.sin(2 * np.pi * freq_hz * t)).reshape(-1, 1)

    def test_passband_passes(self):
        """A 0.25 Hz tone is in-band and should survive filtering."""
        fs = 20.0
        config = FilterConfig(lowcut_hz=0.1, highcut_hz=0.5, order=4)
        sos = design_bandpass_filter(config, fs)
        sig = self._make_signal(0.25, fs)
        filtered = apply_bandpass_filter(sig, sos)
        # Energy after filtering should be substantial (> 50 % of input energy)
        energy_in = np.sum(sig ** 2)
        energy_out = np.sum(filtered ** 2)
        self.assertGreater(energy_out / energy_in, 0.5)

    def test_stopband_attenuated(self):
        """A 5 Hz tone is well outside the passband and must be attenuated.

        We use 2000 samples (100 s at 20 Hz) so that sosfiltfilt's edge
        transients are negligible relative to the total signal energy.
        """
        fs = 20.0
        n = 2000  # 100 s – transient region << total signal length
        config = FilterConfig(lowcut_hz=0.1, highcut_hz=0.5, order=4)
        sos = design_bandpass_filter(config, fs)
        sig = self._make_signal(5.0, fs, n=n)
        filtered = apply_bandpass_filter(sig, sos)
        energy_in = np.sum(sig ** 2)
        energy_out = np.sum(filtered ** 2)
        # Expect > 99 % attenuation in the stopband
        self.assertLess(energy_out / energy_in, 0.01)

    def test_all_nan_column_passthrough(self):
        """All-NaN columns must be returned unchanged (no exception)."""
        sos = design_bandpass_filter(FilterConfig(), fs_hz=20.0)
        sig = np.full((400, 1), np.nan)
        result = apply_bandpass_filter(sig, sos)
        self.assertTrue(np.all(np.isnan(result)))

    def test_output_shape_preserved(self):
        """Output matrix shape must equal input shape."""
        fs = 20.0
        sos = design_bandpass_filter(FilterConfig(), fs)
        sig = np.random.randn(400, 6)
        filtered = apply_bandpass_filter(sig, sos)
        self.assertEqual(filtered.shape, sig.shape)


# ---------------------------------------------------------------------------
# filter_csi_frame
# ---------------------------------------------------------------------------

class TestFilterCsiFrame(unittest.TestCase):
    """Tests for the high-level filter_csi_frame convenience wrapper."""

    def test_frame_shape_preserved(self):
        """Filtered frame must have the same shape as the input frame."""
        frame = _make_frame(n_samples=400, n_subcarriers=5)
        filtered = filter_csi_frame(frame)
        self.assertEqual(filtered.amplitude.shape, frame.amplitude.shape)
        self.assertEqual(filtered.phase.shape, frame.phase.shape)

    def test_metadata_copied(self):
        """Timestamps, subcarrier_indices, fs_hz, source_path must be preserved."""
        frame = _make_frame()
        filtered = filter_csi_frame(frame)
        np.testing.assert_array_equal(filtered.timestamps, frame.timestamps)
        np.testing.assert_array_equal(
            filtered.subcarrier_indices, frame.subcarrier_indices
        )
        self.assertEqual(filtered.fs_hz, frame.fs_hz)
        self.assertEqual(filtered.source_path, frame.source_path)

    def test_breathing_signal_recoverable(self):
        """
        After bandpass filtering a noisy signal, the breathing-frequency
        component must be detectable via FFT peak.

        We check that the dominant FFT frequency bin of the filtered output
        falls within the expected breathing band (0.15 – 0.35 Hz).
        """
        breath_freq = 0.25
        fs = 20.0
        n = 800  # 40 s of data

        # Build a single-subcarrier frame with a clear breathing component
        t = np.arange(n) / fs
        rng = np.random.default_rng(7)
        signal = (
            0.05 * np.sin(2 * np.pi * breath_freq * t)
            + rng.normal(0, 0.5, n)
        ).reshape(-1, 1)

        frame = CSIFrame(
            timestamps=t,
            subcarrier_indices=np.array([0], dtype=np.int32),
            amplitude=signal,
            phase=np.zeros_like(signal),
            fs_hz=fs,
        )

        filtered = filter_csi_frame(frame, FilterConfig(lowcut_hz=0.1, highcut_hz=0.5))

        # FFT peak frequency of the filtered amplitude
        fft_vals = np.abs(np.fft.rfft(filtered.amplitude[:, 0]))
        fft_freqs = np.fft.rfftfreq(n, d=1.0 / fs)
        peak_freq = fft_freqs[np.argmax(fft_vals)]

        self.assertGreater(peak_freq, 0.15)
        self.assertLess(peak_freq, 0.35)

    def test_default_config_used_when_none(self):
        """Passing config=None must not raise and must use the default band."""
        frame = _make_frame()
        filtered = filter_csi_frame(frame, config=None)
        self.assertEqual(filtered.amplitude.shape, frame.amplitude.shape)


if __name__ == "__main__":
    unittest.main()
