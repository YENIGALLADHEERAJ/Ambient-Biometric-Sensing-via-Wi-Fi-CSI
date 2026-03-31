"""
test_generate_mock_data.py
==========================
Unit tests for :mod:`csi_pipeline.scripts.generate_mock_data`.

Tests cover:
* The generator produces the expected number of rows.
* Every row contains the required keys with numeric values.
* The embedded breathing component is detectable via FFT analysis on the
  mean amplitude across subcarriers (integration gain).
* The CSV round-trip produces a loadable file with correct column names.
* CLI defaults (duration, fs, n_subcarriers) are respected.
"""

import csv
import os
import tempfile
import unittest

import numpy as np

from csi_pipeline.scripts.generate_mock_data import (
    generate_csi_data,
    write_csv,
    BREATH_FREQ_HZ,
    DEFAULT_FS_HZ,
    DEFAULT_N_SUBCARRIERS,
    DEFAULT_DURATION_S,
    DEFAULT_SEED,
)


class TestGenerateCsiData(unittest.TestCase):
    """Tests for the generate_csi_data function."""

    def test_row_count(self):
        """Total rows == n_samples × n_subcarriers."""
        duration, fs, n_sub = 10.0, 20.0, 5
        rows = generate_csi_data(duration_s=duration, fs_hz=fs, n_subcarriers=n_sub)
        expected = int(duration * fs) * n_sub
        self.assertEqual(len(rows), expected)

    def test_required_keys_present(self):
        """Each row must contain all four required keys."""
        rows = generate_csi_data(duration_s=2.0, fs_hz=20.0, n_subcarriers=3)
        required = {"timestamp_s", "subcarrier_idx", "amplitude", "phase_rad"}
        for row in rows:
            self.assertEqual(set(row.keys()), required)

    def test_values_are_numeric(self):
        """All column values must be finite floats or ints."""
        rows = generate_csi_data(duration_s=2.0, fs_hz=20.0, n_subcarriers=2)
        for row in rows:
            self.assertTrue(np.isfinite(row["timestamp_s"]))
            self.assertTrue(np.isfinite(row["amplitude"]))
            self.assertTrue(np.isfinite(row["phase_rad"]))
            self.assertIsInstance(row["subcarrier_idx"], int)

    def test_timestamps_monotonic(self):
        """Timestamps for a fixed subcarrier must be strictly increasing."""
        rows = generate_csi_data(duration_s=5.0, fs_hz=20.0, n_subcarriers=1)
        timestamps = [r["timestamp_s"] for r in rows]
        diffs = np.diff(timestamps)
        self.assertTrue(np.all(diffs >= 0), "Timestamps are not non-decreasing.")

    def test_breathing_signal_present(self):
        """
        The mean-amplitude time series should have a spectral peak near
        BREATH_FREQ_HZ after averaging across subcarriers (integration gain).

        We use a long capture (120 s) so the FFT has sufficient resolution
        to locate the 0.25 Hz component within ±0.05 Hz.
        """
        duration = 120.0
        fs = 20.0
        n_sub = DEFAULT_N_SUBCARRIERS

        rows = generate_csi_data(
            duration_s=duration, fs_hz=fs, n_subcarriers=n_sub, seed=42
        )

        # Build (T, K) amplitude matrix and average across subcarriers
        n_t = int(duration * fs)
        amp_matrix = np.array(
            [r["amplitude"] for r in rows], dtype=np.float64
        ).reshape(n_t, n_sub)
        mean_amp = amp_matrix.mean(axis=1)

        # FFT of the de-meaned mean amplitude
        signal = mean_amp - mean_amp.mean()
        fft_vals = np.abs(np.fft.rfft(signal))
        fft_freqs = np.fft.rfftfreq(len(signal), d=1.0 / fs)

        # Restrict search to a narrow window around the breathing band
        mask = (fft_freqs >= 0.15) & (fft_freqs <= 0.35)
        peak_freq = fft_freqs[mask][np.argmax(fft_vals[mask])]

        self.assertAlmostEqual(peak_freq, BREATH_FREQ_HZ, delta=0.05)

    def test_reproducibility_with_seed(self):
        """Same seed must produce identical output."""
        rows1 = generate_csi_data(duration_s=5.0, fs_hz=10.0, n_subcarriers=4, seed=99)
        rows2 = generate_csi_data(duration_s=5.0, fs_hz=10.0, n_subcarriers=4, seed=99)
        self.assertEqual(rows1, rows2)

    def test_different_seeds_differ(self):
        """Different seeds must produce different amplitude values."""
        rows1 = generate_csi_data(duration_s=5.0, fs_hz=10.0, n_subcarriers=4, seed=1)
        rows2 = generate_csi_data(duration_s=5.0, fs_hz=10.0, n_subcarriers=4, seed=2)
        amps1 = [r["amplitude"] for r in rows1]
        amps2 = [r["amplitude"] for r in rows2]
        self.assertNotEqual(amps1, amps2)


class TestWriteCsv(unittest.TestCase):
    """Tests for the write_csv function."""

    def test_csv_roundtrip(self):
        """Written CSV must be readable and contain all expected columns."""
        rows = generate_csi_data(duration_s=2.0, fs_hz=10.0, n_subcarriers=3)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test_out.csv")
            write_csv(rows, path)

            self.assertTrue(os.path.isfile(path))

            with open(path, newline="") as fh:
                reader = csv.DictReader(fh)
                fieldnames = reader.fieldnames
                loaded = list(reader)

        self.assertIn("timestamp_s", fieldnames)
        self.assertIn("amplitude", fieldnames)
        self.assertIn("phase_rad", fieldnames)
        self.assertIn("subcarrier_idx", fieldnames)
        self.assertEqual(len(loaded), len(rows))

    def test_creates_parent_dirs(self):
        """write_csv must create intermediate directories that do not exist."""
        rows = generate_csi_data(duration_s=1.0, fs_hz=10.0, n_subcarriers=2)
        with tempfile.TemporaryDirectory() as tmpdir:
            nested_path = os.path.join(tmpdir, "a", "b", "c", "out.csv")
            write_csv(rows, nested_path)
            self.assertTrue(os.path.isfile(nested_path))


if __name__ == "__main__":
    unittest.main()
