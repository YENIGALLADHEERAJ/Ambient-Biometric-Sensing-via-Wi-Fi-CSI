"""
test_dataset_utils.py
=====================
Unit tests for Phase 4: dataset collection, labelling utilities, and
the structured epoch directory schema.
"""

import json
import os
import tempfile
import unittest

import numpy as np


# ---------------------------------------------------------------------------
# EpochMetadata
# ---------------------------------------------------------------------------

class TestEpochMetadata(unittest.TestCase):

    def test_default_construction(self):
        from csi_pipeline.utils.dataset_utils import EpochMetadata
        m = EpochMetadata(
            subject_id="subject_001",
            session_id="session_001",
            epoch_id="epoch_001",
        )
        self.assertEqual(m.subject_id, "subject_001")
        self.assertIsNone(m.ground_truth_resp_bpm)
        self.assertIsNone(m.ground_truth_hr_bpm)

    def test_to_dict_roundtrip(self):
        from csi_pipeline.utils.dataset_utils import EpochMetadata
        m = EpochMetadata(
            subject_id="sub_001",
            session_id="ses_001",
            epoch_id="ep_001",
            ground_truth_resp_bpm=15.0,
            ground_truth_hr_bpm=70.0,
            position="lying",
            distance_m=1.5,
        )
        d = m.to_dict()
        restored = EpochMetadata.from_dict(d)
        self.assertEqual(restored.subject_id, m.subject_id)
        self.assertAlmostEqual(restored.ground_truth_resp_bpm, 15.0)
        self.assertAlmostEqual(restored.ground_truth_hr_bpm, 70.0)
        self.assertEqual(restored.position, "lying")

    def test_from_dict_ignores_extra_keys(self):
        """from_dict must not raise on extra keys (forward compatibility)."""
        from csi_pipeline.utils.dataset_utils import EpochMetadata
        d = {
            "subject_id": "sub_001",
            "session_id": "ses_001",
            "epoch_id": "ep_001",
            "unknown_future_field": "some_value",
        }
        m = EpochMetadata.from_dict(d)
        self.assertEqual(m.subject_id, "sub_001")


# ---------------------------------------------------------------------------
# save_epoch / load_epoch
# ---------------------------------------------------------------------------

def _mock_rows(n_samples: int = 100, n_sub: int = 5) -> list:
    rows = []
    for t_idx in range(n_samples):
        for k in range(n_sub):
            rows.append({
                "timestamp_s": t_idx * 0.05,
                "subcarrier_idx": k,
                "amplitude": float(np.random.randn()),
                "phase_rad": float(np.random.randn()),
            })
    return rows


class TestSaveLoadEpoch(unittest.TestCase):

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp()

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def _make_metadata(self, **kwargs):
        from csi_pipeline.utils.dataset_utils import EpochMetadata
        defaults = dict(
            subject_id="subject_001",
            session_id="session_001",
            epoch_id="epoch_001",
            ground_truth_resp_bpm=15.0,
            ground_truth_hr_bpm=70.0,
        )
        defaults.update(kwargs)
        return EpochMetadata(**defaults)

    def test_save_creates_directory(self):
        from csi_pipeline.utils.dataset_utils import save_epoch
        meta = self._make_metadata()
        rows = _mock_rows()
        epoch_dir = save_epoch(rows, meta, self.tmp_dir)
        self.assertTrue(os.path.isdir(epoch_dir))

    def test_save_creates_csi_csv(self):
        from csi_pipeline.utils.dataset_utils import save_epoch
        meta = self._make_metadata()
        rows = _mock_rows()
        epoch_dir = save_epoch(rows, meta, self.tmp_dir)
        self.assertTrue(os.path.isfile(os.path.join(epoch_dir, "csi.csv")))

    def test_save_creates_metadata_json(self):
        from csi_pipeline.utils.dataset_utils import save_epoch
        meta = self._make_metadata()
        rows = _mock_rows()
        epoch_dir = save_epoch(rows, meta, self.tmp_dir)
        self.assertTrue(os.path.isfile(os.path.join(epoch_dir, "metadata.json")))

    def test_metadata_json_is_valid(self):
        from csi_pipeline.utils.dataset_utils import save_epoch
        meta = self._make_metadata()
        rows = _mock_rows()
        epoch_dir = save_epoch(rows, meta, self.tmp_dir)
        with open(os.path.join(epoch_dir, "metadata.json")) as fh:
            loaded = json.load(fh)
        self.assertEqual(loaded["subject_id"], "subject_001")

    def test_load_epoch_roundtrip(self):
        from csi_pipeline.utils.dataset_utils import save_epoch, load_epoch, LabelledEpoch
        meta = self._make_metadata()
        rows = _mock_rows()
        epoch_dir = save_epoch(rows, meta, self.tmp_dir)
        epoch = load_epoch(epoch_dir)
        self.assertIsInstance(epoch, LabelledEpoch)
        self.assertEqual(epoch.metadata.subject_id, "subject_001")
        self.assertAlmostEqual(epoch.metadata.ground_truth_resp_bpm, 15.0)
        self.assertTrue(os.path.isfile(epoch.csi_path))

    def test_load_nonexistent_raises(self):
        from csi_pipeline.utils.dataset_utils import load_epoch
        with self.assertRaises(FileNotFoundError):
            load_epoch(os.path.join(self.tmp_dir, "nonexistent"))


# ---------------------------------------------------------------------------
# load_dataset
# ---------------------------------------------------------------------------

class TestLoadDataset(unittest.TestCase):

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp()

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def _populate(self, n_subjects=2, n_sessions=2, n_epochs=2):
        from csi_pipeline.utils.dataset_utils import save_epoch, EpochMetadata
        for s in range(n_subjects):
            for se in range(n_sessions):
                for ep in range(n_epochs):
                    meta = EpochMetadata(
                        subject_id=f"subject_{s:03d}",
                        session_id=f"session_{se:03d}",
                        epoch_id=f"epoch_{ep:03d}",
                        ground_truth_resp_bpm=15.0,
                    )
                    save_epoch(_mock_rows(20, 3), meta, self.tmp_dir)

    def test_load_finds_all_epochs(self):
        from csi_pipeline.utils.dataset_utils import load_dataset
        self._populate(2, 2, 2)
        epochs = load_dataset(self.tmp_dir)
        self.assertEqual(len(epochs), 8)

    def test_load_empty_dir(self):
        from csi_pipeline.utils.dataset_utils import load_dataset
        epochs = load_dataset(self.tmp_dir)
        self.assertEqual(len(epochs), 0)

    def test_load_sorted(self):
        from csi_pipeline.utils.dataset_utils import load_dataset
        self._populate(2, 2, 2)
        epochs = load_dataset(self.tmp_dir)
        ids = [(e.metadata.subject_id, e.metadata.session_id, e.metadata.epoch_id)
               for e in epochs]
        self.assertEqual(ids, sorted(ids))


# ---------------------------------------------------------------------------
# dataset_summary
# ---------------------------------------------------------------------------

class TestDatasetSummary(unittest.TestCase):

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp()

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_summary_counts(self):
        from csi_pipeline.utils.dataset_utils import (
            load_dataset, save_epoch, EpochMetadata, dataset_summary
        )
        for s in range(3):
            meta = EpochMetadata(
                subject_id=f"subject_{s:03d}",
                session_id="session_001",
                epoch_id="epoch_001",
                ground_truth_resp_bpm=15.0,
                ground_truth_hr_bpm=70.0,
                duration_s=60.0,
            )
            save_epoch(_mock_rows(20, 3), meta, self.tmp_dir)
        epochs = load_dataset(self.tmp_dir)
        summary = dataset_summary(epochs)
        self.assertEqual(summary["n_epochs"], 3)
        self.assertEqual(summary["n_subjects"], 3)
        self.assertEqual(summary["labeled_resp"], 3)
        self.assertEqual(summary["labeled_hr"], 3)
        self.assertAlmostEqual(summary["total_duration_h"], 3 * 60 / 3600)


# ---------------------------------------------------------------------------
# generate_mock_dataset
# ---------------------------------------------------------------------------

class TestGenerateMockDataset(unittest.TestCase):

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp()

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_generates_correct_count(self):
        from csi_pipeline.utils.dataset_utils import generate_mock_dataset
        epochs = generate_mock_dataset(
            self.tmp_dir,
            n_subjects=2,
            n_sessions=2,
            n_epochs=2,
            duration_s=10.0,
        )
        self.assertEqual(len(epochs), 8)

    def test_all_epochs_have_labels(self):
        from csi_pipeline.utils.dataset_utils import generate_mock_dataset
        epochs = generate_mock_dataset(
            self.tmp_dir,
            n_subjects=2,
            n_sessions=1,
            n_epochs=2,
            duration_s=5.0,
        )
        for ep in epochs:
            self.assertIsNotNone(ep.metadata.ground_truth_resp_bpm)
            self.assertIsNotNone(ep.metadata.ground_truth_hr_bpm)

    def test_generated_csi_files_exist(self):
        from csi_pipeline.utils.dataset_utils import generate_mock_dataset
        epochs = generate_mock_dataset(
            self.tmp_dir,
            n_subjects=1,
            n_sessions=1,
            n_epochs=1,
            duration_s=5.0,
        )
        for ep in epochs:
            self.assertTrue(os.path.isfile(ep.csi_path))


if __name__ == "__main__":
    unittest.main()
