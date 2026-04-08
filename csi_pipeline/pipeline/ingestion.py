"""
ingestion.py
============
Data-ingestion module for the Wi-Fi CSI biometric sensing pipeline.

Responsibilities
----------------
* Load raw CSI data from CSV files produced by the mock data generator
  or real hardware capture tools (Intel 5300, ESP32 CSI tool, etc.).
* Validate the schema and surface informative errors for missing columns.
* Pivot the flat (timestamp × subcarrier) row format into a 2-D NumPy
  array (time_samples × n_subcarriers) for efficient NumPy/SciPy
  processing downstream.
* Expose a lightweight :class:`CSIFrame` dataclass so the rest of the
  pipeline never needs to touch raw Pandas DataFrames.

Design notes
------------
* All public functions are *pure* in the sense that they do not mutate
  global state and have no side-effects beyond I/O.
* ``load_csv`` deliberately does *not* resample or interpolate; that
  responsibility belongs to the processor module.
* SciPy / NumPy imports are deferred to function scope where possible so
  that importing this module stays fast even when those packages are not
  installed (useful for unit tests that mock the I/O layer).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------------

@dataclass
class CSIFrame:
    """
    Lightweight container for one loaded CSI capture.

    Attributes
    ----------
    timestamps : np.ndarray, shape (T,)
        Monotonically increasing timestamps in seconds.
    subcarrier_indices : np.ndarray, shape (K,)
        Sorted integer indices of the OFDM subcarriers present in the data.
    amplitude : np.ndarray, shape (T, K)
        CSI amplitude values.  Row = time sample, column = subcarrier.
    phase : np.ndarray, shape (T, K)
        CSI phase values in radians.  Same layout as ``amplitude``.
    fs_hz : float
        Estimated sampling frequency derived from the timestamp column.
    source_path : str
        Absolute path of the CSV file that was loaded (for provenance).
    """

    timestamps: np.ndarray
    subcarrier_indices: np.ndarray
    amplitude: np.ndarray
    phase: np.ndarray
    fs_hz: float
    source_path: str = field(default="")

    # ------------------------------------------------------------------
    # Convenience properties
    # ------------------------------------------------------------------

    @property
    def n_samples(self) -> int:
        """Number of time-domain samples (rows)."""
        return len(self.timestamps)

    @property
    def n_subcarriers(self) -> int:
        """Number of OFDM subcarriers (columns)."""
        return len(self.subcarrier_indices)

    def __repr__(self) -> str:
        return (
            f"CSIFrame(n_samples={self.n_samples}, "
            f"n_subcarriers={self.n_subcarriers}, "
            f"fs_hz={self.fs_hz:.2f}, "
            f"duration_s={self.timestamps[-1] - self.timestamps[0]:.1f})"
        )


# ---------------------------------------------------------------------------
# Required CSV columns
# ---------------------------------------------------------------------------

_REQUIRED_COLUMNS = {"timestamp_s", "subcarrier_idx", "amplitude", "phase_rad"}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_csv(csv_path: str, subcarrier_ids: Optional[list[int]] = None) -> CSIFrame:
    """
    Load a CSI CSV file and return a :class:`CSIFrame`.

    The CSV must contain at minimum the columns:
    ``timestamp_s``, ``subcarrier_idx``, ``amplitude``, ``phase_rad``.

    Parameters
    ----------
    csv_path : str
        Path to the CSV file (absolute or relative).
    subcarrier_ids : list[int] or None
        If provided, only these subcarrier indices are retained.  Useful
        for focusing on the subcarriers with the highest SNR.  If ``None``
        all subcarriers are loaded.

    Returns
    -------
    CSIFrame
        Structured container ready for DSP processing.

    Raises
    ------
    FileNotFoundError
        If ``csv_path`` does not exist.
    ValueError
        If required columns are missing or the data cannot be pivoted.
    """
    csv_path = os.path.abspath(csv_path)

    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"CSI data file not found: {csv_path}")

    # ------------------------------------------------------------------ #
    # 1. Read raw CSV                                                      #
    # ------------------------------------------------------------------ #
    df = pd.read_csv(csv_path)

    missing = _REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"CSV is missing required columns: {missing}.  "
            f"Found columns: {list(df.columns)}"
        )

    # ------------------------------------------------------------------ #
    # 2. Optional subcarrier filter                                        #
    # ------------------------------------------------------------------ #
    if subcarrier_ids is not None:
        df = df[df["subcarrier_idx"].isin(subcarrier_ids)].copy()
        if df.empty:
            raise ValueError(
                f"No rows remain after filtering for subcarrier_ids={subcarrier_ids}."
            )

    # ------------------------------------------------------------------ #
    # 3. Pivot to (timestamp × subcarrier) matrices                        #
    # ------------------------------------------------------------------ #
    # Sort to guarantee deterministic column/row ordering before pivot.
    df = df.sort_values(["timestamp_s", "subcarrier_idx"])

    amp_pivot = df.pivot_table(
        index="timestamp_s", columns="subcarrier_idx", values="amplitude", aggfunc="mean"
    )
    phase_pivot = df.pivot_table(
        index="timestamp_s", columns="subcarrier_idx", values="phase_rad", aggfunc="mean"
    )

    # Align both pivots to the same index/columns (should be identical, but
    # defensive alignment guards against sparse / corrupt captures).
    amp_pivot, phase_pivot = amp_pivot.align(phase_pivot, join="inner")

    timestamps = amp_pivot.index.to_numpy(dtype=np.float64)
    subcarrier_indices = np.array(amp_pivot.columns, dtype=np.int32)
    amplitude = amp_pivot.to_numpy(dtype=np.float64)
    phase = phase_pivot.to_numpy(dtype=np.float64)

    # ------------------------------------------------------------------ #
    # 4. Estimate sampling frequency                                       #
    # ------------------------------------------------------------------ #
    fs_hz = _estimate_fs(timestamps)

    return CSIFrame(
        timestamps=timestamps,
        subcarrier_indices=subcarrier_indices,
        amplitude=amplitude,
        phase=phase,
        fs_hz=fs_hz,
        source_path=csv_path,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _estimate_fs(timestamps: np.ndarray) -> float:
    """
    Estimate the sampling frequency from a timestamp array.

    Uses the *median* inter-sample interval rather than the mean to be
    robust against occasional dropped packets or duplicate timestamps.

    Parameters
    ----------
    timestamps : np.ndarray
        1-D array of timestamps in seconds, expected to be roughly uniform.

    Returns
    -------
    float
        Estimated sampling frequency in Hz.

    Raises
    ------
    ValueError
        If there are fewer than 2 timestamps (cannot compute intervals).
    """
    if len(timestamps) < 2:
        raise ValueError("Need at least 2 timestamps to estimate fs.")

    dt_median = float(np.median(np.diff(timestamps)))
    if dt_median <= 0.0:
        raise ValueError(
            f"Median inter-sample interval is non-positive ({dt_median}). "
            "Check that timestamps are strictly increasing."
        )
    return 1.0 / dt_median
