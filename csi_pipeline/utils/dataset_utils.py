"""
dataset_utils.py
================
Dataset collection and management utilities for Phase 4 of the Wi-Fi CSI
biometric sensing research pipeline.

Responsibilities
----------------
* Define a :class:`EpochMetadata` schema for labelled capture epochs.
* Provide :func:`save_epoch` to persist a CSI CSV + metadata JSON in the
  structured directory layout::

      data/raw/{subject_id}/{session_id}/{epoch_id}/
          csi.csv
          metadata.json

* Provide :func:`load_epoch` and :func:`load_dataset` to reconstruct
  labeled epochs for ML training / evaluation.
* Provide :func:`generate_mock_dataset` to synthesise a realistic labelled
  dataset (for development and CI) without real hardware.

Dataset directory layout
------------------------
::

    data/
    └── raw/
        ├── subject_001/
        │   ├── session_001/
        │   │   ├── epoch_001/
        │   │   │   ├── csi.csv
        │   │   │   └── metadata.json
        │   │   └── epoch_002/
        │   │       ├── csi.csv
        │   │       └── metadata.json
        │   └── session_002/
        │       └── ...
        └── subject_002/
            └── ...

Ethics note
-----------
Subject names are replaced with anonymous IDs before storage.  The mapping
between real names and IDs must be kept separately and securely, never
committed to this repository.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Iterator, List, Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Metadata schema
# ---------------------------------------------------------------------------

@dataclass
class EpochMetadata:
    """
    Structured metadata for one labelled CSI capture epoch.

    Attributes
    ----------
    subject_id : str
        Anonymous subject identifier, e.g. ``'subject_001'``.
    session_id : str
        Session identifier, e.g. ``'session_001'``.
    epoch_id : str
        Epoch identifier within the session, e.g. ``'epoch_001'``.
    ground_truth_resp_bpm : float or None
        Ground-truth respiration rate in BPM from the reference device.
        ``None`` when not available.
    ground_truth_hr_bpm : float or None
        Ground-truth heart rate in BPM from the reference device (pulse
        oximeter, ECG, etc.).  ``None`` when not available.
    position : str
        Body position of the subject: ``'sitting'``, ``'lying'``, or
        ``'standing'``.
    distance_m : float
        Distance between subject and Wi-Fi AP/receiver in metres.
    orientation : str
        Subject orientation relative to AP: ``'facing'`` or ``'sideways'``.
    environment : str
        Environment description: e.g. ``'indoor_los'``, ``'indoor_nlos'``,
        ``'outdoor'``.
    has_obstacle : bool
        Whether a physical obstacle (wall, furniture) obstructs the
        line-of-sight path.
    hardware : str
        Hardware used: ``'esp32'``, ``'intel5300'``, ``'nexmon'``, or
        ``'mock'``.
    fs_hz : float
        Nominal sampling frequency of the CSI capture in Hz.
    n_subcarriers : int
        Number of OFDM subcarriers in the capture.
    duration_s : float
        Duration of the capture epoch in seconds.
    notes : str
        Free-text notes, e.g. ``'subject coughed at t=30s'``.
    """

    subject_id: str
    session_id: str
    epoch_id: str
    ground_truth_resp_bpm: Optional[float] = None
    ground_truth_hr_bpm: Optional[float] = None
    position: str = "sitting"
    distance_m: float = 1.0
    orientation: str = "facing"
    environment: str = "indoor_los"
    has_obstacle: bool = False
    hardware: str = "mock"
    fs_hz: float = 20.0
    n_subcarriers: int = 30
    duration_s: float = 60.0
    notes: str = ""

    def to_dict(self) -> dict:
        """Serialise to a plain dictionary (JSON-serialisable)."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "EpochMetadata":
        """Deserialise from a plain dictionary."""
        # Accept extra keys gracefully (forward compatibility)
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        filtered = {k: v for k, v in d.items() if k in known}
        return cls(**filtered)


@dataclass
class LabelledEpoch:
    """
    A single labelled CSI capture epoch ready for ML training.

    Attributes
    ----------
    metadata : EpochMetadata
        Structured metadata about the capture conditions.
    csi_path : str
        Absolute path to the ``csi.csv`` file.
    """

    metadata: EpochMetadata
    csi_path: str


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def save_epoch(
    rows: List[dict],
    metadata: EpochMetadata,
    base_dir: str,
) -> str:
    """
    Persist a labelled epoch (CSI rows + metadata) to the dataset directory.

    Creates the directory structure
    ``{base_dir}/{subject_id}/{session_id}/{epoch_id}/`` and writes:

    * ``csi.csv``        — standard 4-column schema
    * ``metadata.json``  — serialised :class:`EpochMetadata`

    Parameters
    ----------
    rows : list[dict]
        CSI rows as produced by
        :func:`~scripts.generate_mock_data.generate_csi_data`.
    metadata : EpochMetadata
        Epoch metadata.
    base_dir : str
        Root data directory (e.g. ``'csi_pipeline/data/raw'``).

    Returns
    -------
    str
        Absolute path to the created epoch directory.
    """
    epoch_dir = os.path.abspath(
        os.path.join(
            base_dir,
            metadata.subject_id,
            metadata.session_id,
            metadata.epoch_id,
        )
    )
    os.makedirs(epoch_dir, exist_ok=True)

    # Write CSI CSV
    csi_path = os.path.join(epoch_dir, "csi.csv")
    df = pd.DataFrame(
        rows,
        columns=["timestamp_s", "subcarrier_idx", "amplitude", "phase_rad"],
    )
    df.to_csv(csi_path, index=False)

    # Write metadata JSON
    meta_path = os.path.join(epoch_dir, "metadata.json")
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(metadata.to_dict(), fh, indent=2)

    return epoch_dir


def load_epoch(epoch_dir: str) -> LabelledEpoch:
    """
    Load a single labelled epoch from its directory.

    Parameters
    ----------
    epoch_dir : str
        Path to the epoch directory containing ``csi.csv`` and
        ``metadata.json``.

    Returns
    -------
    LabelledEpoch

    Raises
    ------
    FileNotFoundError
        If either ``csi.csv`` or ``metadata.json`` is absent.
    """
    epoch_dir = os.path.abspath(epoch_dir)
    csi_path = os.path.join(epoch_dir, "csi.csv")
    meta_path = os.path.join(epoch_dir, "metadata.json")

    for path in (csi_path, meta_path):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Expected file not found: {path}")

    with open(meta_path, "r", encoding="utf-8") as fh:
        metadata = EpochMetadata.from_dict(json.load(fh))

    return LabelledEpoch(metadata=metadata, csi_path=csi_path)


def load_dataset(base_dir: str) -> List[LabelledEpoch]:
    """
    Recursively discover and load all epochs under ``base_dir``.

    An epoch directory is recognised by the presence of both ``csi.csv``
    and ``metadata.json``.

    Parameters
    ----------
    base_dir : str
        Root data directory.

    Returns
    -------
    list[LabelledEpoch]
        All discovered epochs, sorted by (subject_id, session_id, epoch_id).
    """
    epochs: List[LabelledEpoch] = []

    for dirpath, _dirnames, filenames in os.walk(base_dir):
        if "csi.csv" in filenames and "metadata.json" in filenames:
            try:
                epoch = load_epoch(dirpath)
                epochs.append(epoch)
            except (FileNotFoundError, KeyError, TypeError) as exc:
                print(f"[dataset_utils] Skipping {dirpath}: {exc}")

    epochs.sort(
        key=lambda e: (
            e.metadata.subject_id,
            e.metadata.session_id,
            e.metadata.epoch_id,
        )
    )
    return epochs


def dataset_summary(epochs: List[LabelledEpoch]) -> dict:
    """
    Compute summary statistics for a loaded dataset.

    Parameters
    ----------
    epochs : list[LabelledEpoch]

    Returns
    -------
    dict
        Keys: n_epochs, n_subjects, n_sessions, total_duration_h,
        labeled_resp, labeled_hr, positions, environments.
    """
    subjects = set()
    sessions = set()
    total_s = 0.0
    labeled_resp = 0
    labeled_hr = 0
    positions: dict = {}
    environments: dict = {}

    for ep in epochs:
        m = ep.metadata
        subjects.add(m.subject_id)
        sessions.add((m.subject_id, m.session_id))
        total_s += m.duration_s
        if m.ground_truth_resp_bpm is not None:
            labeled_resp += 1
        if m.ground_truth_hr_bpm is not None:
            labeled_hr += 1
        positions[m.position] = positions.get(m.position, 0) + 1
        environments[m.environment] = environments.get(m.environment, 0) + 1

    return {
        "n_epochs": len(epochs),
        "n_subjects": len(subjects),
        "n_sessions": len(sessions),
        "total_duration_h": total_s / 3600.0,
        "labeled_resp": labeled_resp,
        "labeled_hr": labeled_hr,
        "positions": positions,
        "environments": environments,
    }


# ---------------------------------------------------------------------------
# Mock dataset generator (for development / CI)
# ---------------------------------------------------------------------------

def generate_mock_dataset(
    base_dir: str,
    n_subjects: int = 3,
    n_sessions: int = 2,
    n_epochs: int = 2,
    duration_s: float = 60.0,
    fs_hz: float = 20.0,
    seed: int = 0,
) -> List[LabelledEpoch]:
    """
    Generate a synthetic labelled dataset for development and CI testing.

    Creates ``n_subjects × n_sessions × n_epochs`` epoch directories under
    ``base_dir``, each with a mock CSI CSV and metadata JSON.

    Parameters
    ----------
    base_dir : str
        Root directory for the generated dataset.
    n_subjects : int
        Number of simulated subjects.
    n_sessions : int
        Sessions per subject.
    n_epochs : int
        Epochs per session.
    duration_s : float
        Duration of each epoch in seconds.
    fs_hz : float
        Sampling frequency (Hz).
    seed : int
        Base random seed; each epoch uses a different derived seed.

    Returns
    -------
    list[LabelledEpoch]
        All generated epochs.
    """
    # Import here to avoid circular imports in the pipeline package
    from csi_pipeline.scripts.generate_mock_data import generate_csi_data  # noqa: PLC0415

    import random as _random

    rng = _random.Random(seed)
    epochs: List[LabelledEpoch] = []

    positions = ["sitting", "lying", "standing"]
    distances = [0.5, 1.0, 2.0]
    orientations = ["facing", "sideways"]
    environments = ["indoor_los", "indoor_nlos"]

    for s_idx in range(n_subjects):
        subject_id = f"subject_{s_idx + 1:03d}"
        for se_idx in range(n_sessions):
            session_id = f"session_{se_idx + 1:03d}"
            for ep_idx in range(n_epochs):
                epoch_id = f"epoch_{ep_idx + 1:03d}"
                # Each epoch has a slightly different breathing/cardiac rate
                breath_hz = rng.uniform(0.20, 0.33)
                cardiac_hz = rng.uniform(0.9, 2.0)
                ep_seed = rng.randint(0, 99999)

                rows = generate_csi_data(
                    duration_s=duration_s,
                    fs_hz=fs_hz,
                    n_subcarriers=30,
                    seed=ep_seed,
                    breath_freq_hz=breath_hz,
                    cardiac_freq_hz=cardiac_hz,
                    include_cardiac=True,
                )

                metadata = EpochMetadata(
                    subject_id=subject_id,
                    session_id=session_id,
                    epoch_id=epoch_id,
                    ground_truth_resp_bpm=round(breath_hz * 60, 1),
                    ground_truth_hr_bpm=round(cardiac_hz * 60, 1),
                    position=rng.choice(positions),
                    distance_m=rng.choice(distances),
                    orientation=rng.choice(orientations),
                    environment=rng.choice(environments),
                    has_obstacle=rng.random() < 0.3,
                    hardware="mock",
                    fs_hz=fs_hz,
                    n_subcarriers=30,
                    duration_s=duration_s,
                )

                epoch_dir = save_epoch(rows, metadata, base_dir)
                epochs.append(LabelledEpoch(metadata=metadata, csi_path=os.path.join(epoch_dir, "csi.csv")))

    return epochs
