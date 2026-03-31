"""
test_ingestion.py
=================
Unit tests for :mod:`csi_pipeline.pipeline.ingestion`.

Tests cover:
* Loading a valid CSV and verifying the resulting CSIFrame shape.
* Correct sampling-frequency estimation from the timestamp column.
* Missing required column raises ValueError.
* Non-existent file raises FileNotFoundError.
* Subcarrier filtering via ``subcarrier_ids`` parameter.
"""

import csv
import os
import tempfile
import unittest

import numpy as np

from csi_pipeline.pipeline.ingestion import CSIFrame, load_csv, _estimate_fs


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_csv(
    path: str,
    n_samples: int = 10,
    n_subcarriers: int = 4,
    fs: float = 20.0,
) -> None:
    """Write a minimal valid CSI CSV to *path*."""
    dt = 1.0 / fs
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["timestamp_s", "subcarrier_idx", "amplitude", "phase_rad"],
        )
        writer.writeheader()
        for i in range(n_samples):
            for sub in range(n_subcarriers):
                writer.writerow(
                    {
                        "timestamp_s": round(i * dt, 6),
                        "subcarrier_idx": sub,
                        "amplitude": float(sub + 1),
                        "phase_rad": float(sub * 0.1),
                    }
                )


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------

class TestLoadCsv(unittest.TestCase):
    """Tests for the load_csv function."""

    def test_basic_load_shape(self):
        """CSIFrame dimensions must match the input CSV."""
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "test.csv")
            _make_csv(csv_path, n_samples=20, n_subcarriers=5, fs=20.0)

            frame = load_csv(csv_path)

        self.assertIsInstance(frame, CSIFrame)
        self.assertEqual(frame.n_samples, 20)
        self.assertEqual(frame.n_subcarriers, 5)
        self.assertEqual(frame.amplitude.shape, (20, 5))
        self.assertEqual(frame.phase.shape, (20, 5))

    def test_sampling_frequency_estimation(self):
        """Estimated fs must be close to the true fs used to generate the data."""
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "test.csv")
            _make_csv(csv_path, n_samples=100, n_subcarriers=3, fs=20.0)
            frame = load_csv(csv_path)

        self.assertAlmostEqual(frame.fs_hz, 20.0, delta=0.5)

    def test_missing_column_raises_value_error(self):
        """A CSV without required columns must raise ValueError."""
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_path = os.path.join(tmpdir, "bad.csv")
            with open(bad_path, "w") as fh:
                fh.write("timestamp_s,amplitude\n1.0,2.0\n")

            with self.assertRaises(ValueError):
                load_csv(bad_path)

    def test_file_not_found(self):
        """A non-existent path must raise FileNotFoundError."""
        with self.assertRaises(FileNotFoundError):
            load_csv("/tmp/__nonexistent_csi_file__.csv")

    def test_subcarrier_filter(self):
        """Only requested subcarriers should be present in the returned frame."""
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "test.csv")
            _make_csv(csv_path, n_samples=10, n_subcarriers=8, fs=10.0)
            frame = load_csv(csv_path, subcarrier_ids=[0, 2, 4])

        self.assertEqual(frame.n_subcarriers, 3)
        self.assertListEqual(list(frame.subcarrier_indices), [0, 2, 4])

    def test_subcarrier_filter_invalid_raises(self):
        """Requesting non-existent subcarriers must raise ValueError."""
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "test.csv")
            _make_csv(csv_path, n_samples=5, n_subcarriers=3, fs=10.0)

            with self.assertRaises(ValueError):
                load_csv(csv_path, subcarrier_ids=[99, 100])

    def test_source_path_stored(self):
        """source_path on the returned frame must match the input path."""
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "test.csv")
            _make_csv(csv_path)
            frame = load_csv(csv_path)

        self.assertEqual(frame.source_path, os.path.abspath(csv_path))


class TestEstimateFs(unittest.TestCase):
    """Tests for the _estimate_fs helper."""

    def test_uniform_timestamps(self):
        ts = np.arange(0, 10, 0.05)  # 20 Hz
        self.assertAlmostEqual(_estimate_fs(ts), 20.0, delta=0.01)

    def test_too_few_timestamps_raises(self):
        with self.assertRaises(ValueError):
            _estimate_fs(np.array([1.0]))

    def test_non_positive_interval_raises(self):
        with self.assertRaises(ValueError):
            _estimate_fs(np.array([1.0, 1.0, 1.0]))  # zero differences


if __name__ == "__main__":
    unittest.main()
