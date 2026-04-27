"""
train_model.py
==============
Training and leave-one-subject-out (LOSO) cross-validation script for the
Phase 5 ML estimator.

This script:
1. Loads all labelled epochs from the dataset directory.
2. Runs the full DSP pipeline on each epoch to extract the fused 1-D signal.
3. Engineers spectral features for Ridge regression.
4. Evaluates with LOSO cross-validation (subject-independent generalisation).
5. Fits a final Ridge model on all data and saves it to disk.

Usage
-----
    # Train respiratory rate model on the default mock dataset:
    python train_model.py

    # Train on a real dataset in a custom directory:
    python train_model.py --data-dir /data/csi_dataset --target resp

    # Train cardiac (heart-rate) model:
    python train_model.py --target cardiac

    # Custom output path:
    python train_model.py --target resp --model-out models/my_resp_ridge.pkl
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import List, Tuple

import numpy as np

# Ensure the project root is on sys.path when invoked directly
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train and evaluate Ridge regression model for vital-sign "
            "rate estimation with LOSO cross-validation."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-dir",
        default=os.path.join(_PROJECT_ROOT, "csi_pipeline", "data", "raw"),
        help="Root directory of the labelled dataset.",
    )
    parser.add_argument(
        "--target",
        choices=["resp", "cardiac"],
        default="resp",
        help="Vital sign to predict: 'resp' (breathing) or 'cardiac' (heart rate).",
    )
    parser.add_argument(
        "--model-out",
        default=None,
        help="Output path for the trained model .pkl file.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=1.0,
        help="Ridge regularisation strength.",
    )
    parser.add_argument(
        "--lowcut",
        type=float,
        default=None,
        help="Lower bandpass cutoff Hz (defaults depend on --target).",
    )
    parser.add_argument(
        "--highcut",
        type=float,
        default=None,
        help="Upper bandpass cutoff Hz.",
    )
    parser.add_argument(
        "--generate-mock",
        action="store_true",
        help="Generate a mock dataset if no epochs are found in --data-dir.",
    )
    parser.add_argument(
        "--mock-subjects",
        type=int,
        default=5,
        help="Number of mock subjects to generate (if --generate-mock).",
    )
    parser.add_argument(
        "--mock-sessions",
        type=int,
        default=3,
        help="Sessions per subject (if --generate-mock).",
    )
    parser.add_argument(
        "--mock-epochs",
        type=int,
        default=2,
        help="Epochs per session (if --generate-mock).",
    )
    parser.add_argument(
        "--mock-duration",
        type=float,
        default=60.0,
        help="Duration of each mock epoch in seconds (if --generate-mock).",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Feature extraction helper
# ---------------------------------------------------------------------------

def _extract_epoch_features(
    epoch,
    freq_band_hz: Tuple[float, float],
    target: str,
) -> Tuple[np.ndarray, float]:
    """
    Run the DSP pipeline on a single epoch and return (feature_vector, label).

    Parameters
    ----------
    epoch : LabelledEpoch
        The epoch to process.
    freq_band_hz : tuple[float, float]
        Frequency search band for feature extraction.
    target : str
        ``'resp'`` or ``'cardiac'``.

    Returns
    -------
    tuple[np.ndarray, float] or (None, None) on failure.
    """
    from csi_pipeline.pipeline.ingestion import load_csv
    from csi_pipeline.pipeline.filters import FilterConfig, CardiacFilterConfig, filter_csi_frame, filter_cardiac_csi_frame
    from csi_pipeline.pipeline.feature_extraction import extract_features, extract_cardiac_features
    from csi_pipeline.pipeline.ml_estimator import extract_spectral_features

    meta = epoch.metadata

    if target == "resp":
        label = meta.ground_truth_resp_bpm
    else:
        label = meta.ground_truth_hr_bpm

    if label is None:
        return None, None

    try:
        raw = load_csv(epoch.csi_path)
    except Exception as exc:  # noqa: BLE001
        print(f"  [skip] Could not load {epoch.csi_path}: {exc}")
        return None, None

    try:
        if target == "resp":
            cfg = FilterConfig(
                lowcut_hz=freq_band_hz[0],
                highcut_hz=freq_band_hz[1],
            )
            filtered = filter_csi_frame(raw, cfg)
            extraction = extract_features(filtered, method="pca")
        else:
            cfg = CardiacFilterConfig(
                lowcut_hz=freq_band_hz[0],
                highcut_hz=freq_band_hz[1],
            )
            filtered = filter_cardiac_csi_frame(raw, cardiac_config=cfg)
            extraction = extract_cardiac_features(filtered, method="pca")

        feat = extract_spectral_features(extraction.signal, extraction.fs_hz, freq_band_hz)
        return feat, float(label)

    except Exception as exc:  # noqa: BLE001
        print(f"  [skip] Pipeline error on {epoch.csi_path}: {exc}")
        return None, None


# ---------------------------------------------------------------------------
# LOSO cross-validation
# ---------------------------------------------------------------------------

def loso_cross_validate(
    signals_by_subject: dict,
    labels_by_subject: dict,
    alpha: float,
    freq_band_hz: Tuple[float, float],
) -> dict:
    """
    Leave-one-subject-out cross-validation.

    Parameters
    ----------
    signals_by_subject : dict[str, list[np.ndarray]]
        Subject ID → list of feature vectors.
    labels_by_subject : dict[str, list[float]]
        Subject ID → list of ground-truth BPMs.
    alpha : float
        Ridge regularisation strength.
    freq_band_hz : tuple[float, float]
        Used only for metadata in the results dict.

    Returns
    -------
    dict
        Keys: mae, rmse, pearson_r, per_subject_mae.
    """
    try:
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import Pipeline
    except ImportError as exc:
        raise ImportError(
            "scikit-learn is required for training.  "
            "Install with: pip install scikit-learn"
        ) from exc

    subjects = list(signals_by_subject.keys())
    all_preds: List[float] = []
    all_labels: List[float] = []
    per_subject_mae: dict = {}

    for held_out in subjects:
        train_X: List[np.ndarray] = []
        train_y: List[float] = []

        for sid in subjects:
            if sid == held_out:
                continue
            train_X.extend(signals_by_subject[sid])
            train_y.extend(labels_by_subject[sid])

        test_X = signals_by_subject[held_out]
        test_y = labels_by_subject[held_out]

        if not train_X or not test_X:
            continue

        model = Pipeline([
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=alpha)),
        ])
        model.fit(np.vstack(train_X), np.array(train_y))
        preds = model.predict(np.vstack(test_X))

        all_preds.extend(preds.tolist())
        all_labels.extend(test_y)
        per_subject_mae[held_out] = float(np.mean(np.abs(preds - np.array(test_y))))

    all_preds_arr = np.array(all_preds)
    all_labels_arr = np.array(all_labels)

    mae = float(np.mean(np.abs(all_preds_arr - all_labels_arr)))
    rmse = float(np.sqrt(np.mean((all_preds_arr - all_labels_arr) ** 2)))

    if len(all_labels_arr) >= 2:
        pearson_r = float(np.corrcoef(all_preds_arr, all_labels_arr)[0, 1])
    else:
        pearson_r = float("nan")

    return {
        "mae_bpm": mae,
        "rmse_bpm": rmse,
        "pearson_r": pearson_r,
        "n_test_samples": len(all_labels),
        "per_subject_mae": per_subject_mae,
    }


# ---------------------------------------------------------------------------
# Main training routine
# ---------------------------------------------------------------------------

def main() -> None:
    args = _parse_args()

    from csi_pipeline.utils.dataset_utils import load_dataset, generate_mock_dataset, dataset_summary

    # Set frequency bands based on target
    if args.target == "resp":
        low = args.lowcut if args.lowcut else 0.1
        high = args.highcut if args.highcut else 0.5
    else:
        low = args.lowcut if args.lowcut else 0.8
        high = args.highcut if args.highcut else 2.5

    freq_band_hz = (low, high)

    # ------------------------------------------------------------------ #
    # Load or generate dataset                                             #
    # ------------------------------------------------------------------ #
    epochs = load_dataset(args.data_dir)

    if not epochs and args.generate_mock:
        print(f"No epochs found in {args.data_dir}. Generating mock dataset …")
        epochs = generate_mock_dataset(
            base_dir=args.data_dir,
            n_subjects=args.mock_subjects,
            n_sessions=args.mock_sessions,
            n_epochs=args.mock_epochs,
            duration_s=args.mock_duration,
        )

    if not epochs:
        print(
            f"No labelled epochs found in {args.data_dir}.  "
            "Use --generate-mock to create synthetic data, or provide a real dataset."
        )
        sys.exit(1)

    summary = dataset_summary(epochs)
    print("\n=== Dataset summary ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print()

    # ------------------------------------------------------------------ #
    # Extract features                                                     #
    # ------------------------------------------------------------------ #
    print(f"Extracting spectral features for target='{args.target}' …")
    t0 = time.perf_counter()

    signals_by_subject: dict = {}
    labels_by_subject: dict = {}
    skipped = 0

    for ep in epochs:
        feat, label = _extract_epoch_features(ep, freq_band_hz, args.target)
        if feat is None:
            skipped += 1
            continue
        sid = ep.metadata.subject_id
        signals_by_subject.setdefault(sid, []).append(feat)
        labels_by_subject.setdefault(sid, []).append(label)

    total_samples = sum(len(v) for v in signals_by_subject.values())
    print(
        f"  {total_samples} usable samples from "
        f"{len(signals_by_subject)} subjects "
        f"({skipped} skipped) in {(time.perf_counter() - t0) * 1000:.0f} ms"
    )

    if total_samples == 0:
        print("No usable samples — cannot train.")
        sys.exit(1)

    # ------------------------------------------------------------------ #
    # LOSO cross-validation                                                #
    # ------------------------------------------------------------------ #
    if len(signals_by_subject) >= 2:
        print("\nRunning LOSO cross-validation …")
        cv_results = loso_cross_validate(
            signals_by_subject,
            labels_by_subject,
            alpha=args.alpha,
            freq_band_hz=freq_band_hz,
        )
        print("\n=== LOSO CV results ===")
        print(f"  MAE  : {cv_results['mae_bpm']:.2f} BPM")
        print(f"  RMSE : {cv_results['rmse_bpm']:.2f} BPM")
        print(f"  r    : {cv_results['pearson_r']:.3f}")
        print(f"  N    : {cv_results['n_test_samples']} test samples")
        print("\n  Per-subject MAE:")
        for sid, mae in sorted(cv_results["per_subject_mae"].items()):
            print(f"    {sid}: {mae:.2f} BPM")
    else:
        print("Only 1 subject — skipping LOSO CV (need ≥ 2 subjects).")

    # ------------------------------------------------------------------ #
    # Train final model on all data                                        #
    # ------------------------------------------------------------------ #
    from csi_pipeline.pipeline.ml_estimator import SpectralRidgeEstimator

    all_X = np.vstack([feat for feats in signals_by_subject.values() for feat in feats])
    all_y = np.concatenate([
        np.array(labels, dtype=np.float64)
        for labels in labels_by_subject.values()
    ])

    print(f"\nFitting final Ridge model on {len(all_y)} samples …")
    estimator = SpectralRidgeEstimator(alpha=args.alpha)
    estimator.fit(
        signals=[row for row in all_X],
        fs_hz_list=[20.0] * len(all_X),   # fs is embedded in features
        labels_bpm=all_y.tolist(),
        freq_band_hz=freq_band_hz,
    )

    # ------------------------------------------------------------------ #
    # Save model                                                           #
    # ------------------------------------------------------------------ #
    if args.model_out is None:
        model_dir = os.path.join(_PROJECT_ROOT, "csi_pipeline", "data", "models")
        suffix = "resp" if args.target == "resp" else "cardiac"
        model_path = os.path.join(model_dir, f"{suffix}_ridge.pkl")
    else:
        model_path = args.model_out

    estimator.save(model_path)
    print(f"\nModel saved → {model_path}")
    print("Training complete.")


if __name__ == "__main__":
    main()
