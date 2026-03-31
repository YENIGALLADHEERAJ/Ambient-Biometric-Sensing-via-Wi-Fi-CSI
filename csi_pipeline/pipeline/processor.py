"""
processor.py
============
Main orchestrator for the Phase 1 Wi-Fi CSI DSP pipeline.

Responsibilities
----------------
* Tie together the ingestion and filter modules into a single
  ``run_pipeline`` function that external scripts call.
* Optionally write the filtered output to disk as a processed CSV.
* Log progress with minimal overhead so the pipeline can eventually run
  in a near-real-time buffered mode.

Pipeline stages (Phase 1)
-------------------------
  Stage 1 – Ingest   : load_csv → CSIFrame
  Stage 2 – Filter   : filter_csi_frame → filtered CSIFrame
  Stage 3 – Export   : (optional) write processed CSV to disk

Future stages (deferred to later phases)
-----------------------------------------
  Stage 4 – Feature extraction (PCA / antenna selection)
  Stage 5 – Frequency estimation (FFT / STFT / peak-picking)
  Stage 6 – ML classification / regression

Design notes
------------
* The processor is intentionally thin; all heavy lifting belongs to the
  individual pipeline modules.  This makes each module independently
  testable and replaceable.
* ``run_pipeline`` returns the filtered :class:`~pipeline.ingestion.CSIFrame`
  so callers (scripts, notebooks) can do further work without re-running.
"""

from __future__ import annotations

import os
import time
from typing import Optional

import numpy as np
import pandas as pd

from csi_pipeline.pipeline.ingestion import CSIFrame, load_csv
from csi_pipeline.pipeline.filters import FilterConfig, filter_csi_frame


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_pipeline(
    csv_path: str,
    filter_config: Optional[FilterConfig] = None,
    output_path: Optional[str] = None,
    subcarrier_ids: Optional[list[int]] = None,
    verbose: bool = True,
) -> CSIFrame:
    """
    Execute the full Phase 1 CSI processing pipeline.

    Parameters
    ----------
    csv_path : str
        Path to the raw CSI CSV file (output of ``generate_mock_data.py``
        or a hardware capture tool).
    filter_config : FilterConfig or None
        Butterworth bandpass filter parameters.  Defaults to the
        respiration band (0.1 – 0.5 Hz, order 4) if ``None``.
    output_path : str or None
        If provided, the filtered CSI data is saved to this CSV path.
        Intermediate directories are created automatically.
    subcarrier_ids : list[int] or None
        If provided, only these subcarrier indices are processed.
        Pass a short list (e.g. ``[0, 1, 2]``) during development to
        speed up iteration.
    verbose : bool
        If ``True``, print timing information to stdout.

    Returns
    -------
    CSIFrame
        Filtered CSI data ready for downstream analysis.
    """
    t_start = time.perf_counter()

    # ------------------------------------------------------------------ #
    # Stage 1 – Data ingestion                                             #
    # ------------------------------------------------------------------ #
    _log(f"[Stage 1] Loading CSI data from: {csv_path}", verbose)
    raw_frame = load_csv(csv_path, subcarrier_ids=subcarrier_ids)
    _log(
        f"          Loaded {raw_frame.n_samples} samples × "
        f"{raw_frame.n_subcarriers} subcarriers | "
        f"fs ≈ {raw_frame.fs_hz:.1f} Hz",
        verbose,
    )

    # ------------------------------------------------------------------ #
    # Stage 2 – Bandpass filter                                            #
    # ------------------------------------------------------------------ #
    if filter_config is None:
        filter_config = FilterConfig()

    _log(
        f"[Stage 2] Applying Butterworth bandpass filter "
        f"({filter_config.lowcut_hz}–{filter_config.highcut_hz} Hz, "
        f"order {filter_config.order})",
        verbose,
    )
    filtered_frame = filter_csi_frame(raw_frame, filter_config)

    # ------------------------------------------------------------------ #
    # Stage 3 – (Optional) export                                          #
    # ------------------------------------------------------------------ #
    if output_path is not None:
        _log(f"[Stage 3] Writing filtered data → {output_path}", verbose)
        _write_frame_csv(filtered_frame, output_path)

    elapsed = time.perf_counter() - t_start
    _log(f"Pipeline complete in {elapsed * 1000:.1f} ms.", verbose)

    return filtered_frame


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _log(msg: str, verbose: bool) -> None:
    """Print a log message when verbose mode is enabled."""
    if verbose:
        print(msg)


def _write_frame_csv(frame: CSIFrame, output_path: str) -> None:
    """
    Serialise a :class:`~pipeline.ingestion.CSIFrame` back to a tidy
    (long-format) CSV file.

    The output schema matches the input schema expected by :func:`load_csv`,
    so the processed file can be round-tripped through the pipeline.

    Parameters
    ----------
    frame : CSIFrame
        Filtered (or any) CSIFrame to serialise.
    output_path : str
        Destination path; intermediate directories are created if absent.
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    # Build a long-format DataFrame by iterating over subcarriers.
    # This is O(T × K) rows – for typical CSI captures (≤ few minutes at
    # 20 Hz) this fits comfortably in memory.
    rows = []
    for sub_pos, sub_idx in enumerate(frame.subcarrier_indices):
        for t_pos, ts in enumerate(frame.timestamps):
            rows.append(
                {
                    "timestamp_s": ts,
                    "subcarrier_idx": int(sub_idx),
                    "amplitude": frame.amplitude[t_pos, sub_pos],
                    "phase_rad": frame.phase[t_pos, sub_pos],
                }
            )

    pd.DataFrame(rows).to_csv(output_path, index=False)
    print(f"[processor] Saved {len(rows):,} rows → {output_path}")
