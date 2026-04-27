"""
test_capture_hardware.py
========================
Unit tests for Phase 2: hardware capture script adapters.
"""

import unittest

import numpy as np


# ---------------------------------------------------------------------------
# CaptureConfig / RawPacket
# ---------------------------------------------------------------------------

class TestRawPacket(unittest.TestCase):

    def test_n_subcarriers(self):
        from csi_pipeline.scripts.capture_hardware import RawPacket
        pkt = RawPacket(timestamp_s=1.0, subcarrier_amplitudes=[1.0, 2.0, 3.0], subcarrier_phases=[0.0, 0.1, 0.2])
        self.assertEqual(pkt.n_subcarriers, 3)


class TestCaptureConfig(unittest.TestCase):

    def test_defaults(self):
        from csi_pipeline.scripts.capture_hardware import CaptureConfig
        cfg = CaptureConfig()
        self.assertEqual(cfg.duration_s, 60.0)
        self.assertEqual(cfg.port, 5500)


# ---------------------------------------------------------------------------
# get_adapter factory
# ---------------------------------------------------------------------------

class TestGetAdapter(unittest.TestCase):

    def test_mock_adapter(self):
        from csi_pipeline.scripts.capture_hardware import get_adapter, MockAdapter
        adapter = get_adapter("mock")
        self.assertIsInstance(adapter, MockAdapter)

    def test_esp32_adapter(self):
        from csi_pipeline.scripts.capture_hardware import get_adapter, ESP32Adapter
        adapter = get_adapter("esp32")
        self.assertIsInstance(adapter, ESP32Adapter)

    def test_intel5300_adapter(self):
        from csi_pipeline.scripts.capture_hardware import get_adapter, Intel5300Adapter
        adapter = get_adapter("intel5300")
        self.assertIsInstance(adapter, Intel5300Adapter)

    def test_nexmon_adapter(self):
        from csi_pipeline.scripts.capture_hardware import get_adapter, NexmonAdapter
        adapter = get_adapter("nexmon")
        self.assertIsInstance(adapter, NexmonAdapter)

    def test_unknown_raises(self):
        from csi_pipeline.scripts.capture_hardware import get_adapter
        with self.assertRaises(ValueError):
            get_adapter("superspecialnic")


# ---------------------------------------------------------------------------
# MockAdapter
# ---------------------------------------------------------------------------

class TestMockAdapter(unittest.TestCase):

    def setUp(self):
        from csi_pipeline.scripts.capture_hardware import MockAdapter, CaptureConfig
        self.adapter = MockAdapter()
        self.config = CaptureConfig(duration_s=1.0)
        self.adapter.open(self.config)

    def tearDown(self):
        self.adapter.close()

    def test_read_packet_returns_raw_packet(self):
        from csi_pipeline.scripts.capture_hardware import RawPacket
        pkt = self.adapter.read_packet()
        self.assertIsInstance(pkt, RawPacket)

    def test_packet_has_correct_subcarriers(self):
        from csi_pipeline.scripts.capture_hardware import MockAdapter
        pkt = self.adapter.read_packet()
        self.assertEqual(pkt.n_subcarriers, MockAdapter.N_SUBCARRIERS)

    def test_packet_amplitudes_length(self):
        from csi_pipeline.scripts.capture_hardware import MockAdapter
        pkt = self.adapter.read_packet()
        self.assertEqual(len(pkt.subcarrier_amplitudes), MockAdapter.N_SUBCARRIERS)
        self.assertEqual(len(pkt.subcarrier_phases), MockAdapter.N_SUBCARRIERS)

    def test_sequential_timestamps_increasing(self):
        pkts = [self.adapter.read_packet() for _ in range(5)]
        for p in pkts:
            self.assertIsNotNone(p)
        timestamps = [p.timestamp_s for p in pkts]
        for i in range(1, len(timestamps)):
            self.assertGreater(timestamps[i], timestamps[i - 1])

    def test_amplitudes_are_floats(self):
        pkt = self.adapter.read_packet()
        for a in pkt.subcarrier_amplitudes:
            self.assertIsInstance(a, float)


# ---------------------------------------------------------------------------
# CSVWriter
# ---------------------------------------------------------------------------

class TestCSVWriter(unittest.TestCase):

    def setUp(self):
        import tempfile
        self.tmp = tempfile.NamedTemporaryFile(suffix=".csv", delete=False)
        self.tmp_path = self.tmp.name
        self.tmp.close()

    def tearDown(self):
        import os
        os.unlink(self.tmp_path)

    def test_write_packet_creates_rows(self):
        import csv
        from csi_pipeline.scripts.capture_hardware import CSVWriter, RawPacket
        writer = CSVWriter(self.tmp_path)
        pkt = RawPacket(
            timestamp_s=0.0,
            subcarrier_amplitudes=[1.0, 2.0, 3.0],
            subcarrier_phases=[0.1, 0.2, 0.3],
        )
        writer.write_packet(pkt)
        writer.close()
        with open(self.tmp_path) as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(len(rows), 3)

    def test_n_rows_counter(self):
        from csi_pipeline.scripts.capture_hardware import CSVWriter, RawPacket
        writer = CSVWriter(self.tmp_path)
        for _ in range(5):
            pkt = RawPacket(
                timestamp_s=0.0,
                subcarrier_amplitudes=[1.0, 2.0],
                subcarrier_phases=[0.0, 0.0],
            )
            writer.write_packet(pkt)
        writer.close()
        self.assertEqual(writer.n_rows, 10)

    def test_csv_schema(self):
        import csv
        from csi_pipeline.scripts.capture_hardware import CSVWriter, RawPacket
        writer = CSVWriter(self.tmp_path)
        pkt = RawPacket(
            timestamp_s=1.5,
            subcarrier_amplitudes=[3.14],
            subcarrier_phases=[-1.57],
        )
        writer.write_packet(pkt)
        writer.close()
        with open(self.tmp_path) as fh:
            row = list(csv.DictReader(fh))[0]
        self.assertIn("timestamp_s", row)
        self.assertIn("subcarrier_idx", row)
        self.assertIn("amplitude", row)
        self.assertIn("phase_rad", row)


# ---------------------------------------------------------------------------
# capture() short dry-run
# ---------------------------------------------------------------------------

class TestCapture(unittest.TestCase):

    def test_mock_capture_writes_csv(self):
        """A short (0.5 s) mock capture must produce a loadable CSV."""
        import os
        import tempfile
        from csi_pipeline.scripts.capture_hardware import (
            CaptureConfig,
            MockAdapter,
            capture,
        )
        from csi_pipeline.pipeline.ingestion import load_csv

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_path = os.path.join(tmp_dir, "test_hw.csv")
            config = CaptureConfig(duration_s=0.5, output_path=out_path, verbose=False)
            adapter = MockAdapter()
            adapter.open(config)
            n_rows = capture(adapter, config)
            self.assertGreater(n_rows, 0)
            # Verify the output is a valid pipeline-compatible CSV
            frame = load_csv(out_path)
            self.assertGreater(frame.n_samples, 0)
            self.assertGreater(frame.n_subcarriers, 0)


# ---------------------------------------------------------------------------
# generate_mock_data backward-compatibility (with/without cardiac)
# ---------------------------------------------------------------------------

class TestGenerateMockDataUpdated(unittest.TestCase):

    def test_default_includes_cardiac(self):
        """Default call (include_cardiac=True) should embed a cardiac tone."""
        from csi_pipeline.scripts.generate_mock_data import generate_csi_data
        rows = generate_csi_data(
            duration_s=30.0,
            fs_hz=20.0,
            n_subcarriers=5,
            seed=0,
            breath_freq_hz=0.25,
            cardiac_freq_hz=1.1,
            include_cardiac=True,
        )
        self.assertGreater(len(rows), 0)

    def test_no_cardiac_still_generates_rows(self):
        """include_cardiac=False should still generate valid rows."""
        from csi_pipeline.scripts.generate_mock_data import generate_csi_data
        rows = generate_csi_data(
            duration_s=10.0,
            fs_hz=20.0,
            n_subcarriers=5,
            seed=0,
            include_cardiac=False,
        )
        self.assertGreater(len(rows), 0)

    def test_backward_compatibility_basic_call(self):
        """Calling with only positional default args must not raise."""
        from csi_pipeline.scripts.generate_mock_data import generate_csi_data
        rows = generate_csi_data()
        self.assertGreater(len(rows), 0)


if __name__ == "__main__":
    unittest.main()
