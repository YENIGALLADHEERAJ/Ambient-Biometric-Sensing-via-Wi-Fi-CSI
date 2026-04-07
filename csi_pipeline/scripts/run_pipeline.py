"""
run_pipeline.py
===============
Command-line entry point that ties together the mock data generator,
DSP pipeline, feature extraction, and respiration-rate estimation.

Typical usage
-------------
# 1. Generate mock data, run the full pipeline:
    python run_pipeline.py

# 2. Use an existing CSV (skip data generation):
    python run_pipeline.py --input ../data/raw/my_capture.csv --no-generate

# 3. Customise the filter band and show diagnostic plots:
    python run_pipeline.py --lowcut 0.15 --highcut 0.45 --order 6 --plot

# 4. Process only a subset of subcarriers for speed:
    python run_pipeline.py --subcarriers 0 1 2 3 4

# 5. Use mean fusion instead of PCA, force FFT estimator:
    python run_pipeline.py --extraction-method mean --estimation-method fft
"""

import argparse
import os
import sys

# Ensure the project root is on the path when invoked directly
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Wi-Fi CSI Biometric Sensing Pipeline – "
            "generate, filter, extract, and estimate respiration rate."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ---- data generation flags ----------------------------------------
    gen_group = parser.add_argument_group("Data generation")
    gen_group.add_argument(
        "--no-generate",
        action="store_true",
        help="Skip mock data generation (use existing --input file).",
    )
    gen_group.add_argument(
        "--input",
        default=os.path.join(_PROJECT_ROOT, "csi_pipeline", "data", "raw", "mock_csi.csv"),
        help="Path to the raw CSI CSV (generated or real hardware capture).",
    )
    gen_group.add_argument(
        "--duration", type=float, default=60.0,
        help="Duration of the simulated capture in seconds.",
    )
    gen_group.add_argument(
        "--fs", type=float, default=20.0,
        help="Sampling frequency (packets per second).",
    )
    gen_group.add_argument(
        "--n-subcarriers", type=int, default=30,
        help="Number of OFDM subcarriers to simulate.",
    )
    gen_group.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility.",
    )

    # ---- filter flags ----------------------------------------------------
    filt_group = parser.add_argument_group("Butterworth bandpass filter (Stage 2)")
    filt_group.add_argument(
        "--lowcut", type=float, default=0.1,
        help="Lower bandpass cutoff frequency (Hz).",
    )
    filt_group.add_argument(
        "--highcut", type=float, default=0.5,
        help="Upper bandpass cutoff frequency (Hz).",
    )
    filt_group.add_argument(
        "--order", type=int, default=4,
        help="Butterworth filter order.",
    )

    # ---- feature / estimation flags -------------------------------------
    dsp_group = parser.add_argument_group("Feature extraction & rate estimation (Stages 4–5)")
    dsp_group.add_argument(
        "--extraction-method",
        choices=["pca", "mean"],
        default="pca",
        help="Subcarrier fusion method for Stage 4.",
    )
    dsp_group.add_argument(
        "--estimation-method",
        choices=["fft", "stft", "auto"],
        default="auto",
        help="Respiration rate estimation method for Stage 5.",
    )

    # ---- output flags ----------------------------------------------------
    out_group = parser.add_argument_group("Output")
    out_group.add_argument(
        "--output",
        default=os.path.join(
            _PROJECT_ROOT, "csi_pipeline", "data", "processed", "filtered_csi.csv"
        ),
        help="Path to save the filtered CSI CSV.",
    )
    out_group.add_argument(
        "--subcarriers",
        type=int,
        nargs="*",
        default=None,
        help="Subset of subcarrier indices to process (all if omitted).",
    )
    out_group.add_argument(
        "--plot",
        action="store_true",
        help="Show diagnostic plots after the pipeline run.",
    )
    out_group.add_argument(
        "--save-plots",
        action="store_true",
        help="Save diagnostic plots to data/processed/ (non-interactive).",
    )

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = _parse_args()

    # ------------------------------------------------------------------ #
    # Step 1 – (optional) generate mock data                               #
    # ------------------------------------------------------------------ #
    if not args.no_generate:
        from csi_pipeline.scripts.generate_mock_data import generate_csi_data, write_csv

        print("Generating mock CSI data …")
        rows = generate_csi_data(
            duration_s=args.duration,
            fs_hz=args.fs,
            n_subcarriers=args.n_subcarriers,
            seed=args.seed,
        )
        write_csv(rows, args.input)

    # ------------------------------------------------------------------ #
    # Step 2 – run the full pipeline (Stages 1–5)                          #
    # ------------------------------------------------------------------ #
    from csi_pipeline.pipeline.processor import run_pipeline
    from csi_pipeline.pipeline.filters import FilterConfig

    fconfig = FilterConfig(
        lowcut_hz=args.lowcut,
        highcut_hz=args.highcut,
        order=args.order,
    )

    result = run_pipeline(
        csv_path=args.input,
        filter_config=fconfig,
        output_path=args.output,
        subcarrier_ids=args.subcarriers,
        extraction_method=args.extraction_method,
        estimation_method=args.estimation_method,
        freq_band_hz=(args.lowcut, args.highcut),
        verbose=True,
    )

    # Print the final summary
    print()
    print("=" * 50)
    print(f"  Respiration Rate : {result.estimate.rate_bpm:.1f} BPM")
    print(f"  Frequency        : {result.estimate.rate_hz:.3f} Hz")
    print(f"  Confidence       : {result.estimate.confidence:.1f}")
    print(f"  Estimation method: {result.estimate.method}")
    print("=" * 50)
    print()

    # ------------------------------------------------------------------ #
    # Step 3 – (optional) visualise                                        #
    # ------------------------------------------------------------------ #
    if args.plot or args.save_plots:
        from csi_pipeline.utils.visualization import (
            plot_raw_vs_filtered,
            plot_frequency_spectrum,
            plot_subcarrier_heatmap,
        )
        from csi_pipeline.utils.visualization_extras import (
            plot_fused_signal,
            plot_respiration_rate_over_time,
        )
        from csi_pipeline.pipeline.respiration_estimator import estimate_stft

        processed_dir = os.path.join(_PROJECT_ROOT, "csi_pipeline", "data", "processed")
        sub_idx = int(result.filtered_frame.subcarrier_indices[0])
        show = args.plot and not args.save_plots

        def _sp(name: str):
            return os.path.join(processed_dir, name) if args.save_plots else None

        plot_raw_vs_filtered(
            result.raw_frame, result.filtered_frame,
            subcarrier_idx=sub_idx,
            show=show,
            save_path=_sp("raw_vs_filtered.png"),
        )
        plot_frequency_spectrum(
            result.filtered_frame,
            subcarrier_idx=sub_idx,
            show=show,
            save_path=_sp("psd_filtered.png"),
        )
        plot_subcarrier_heatmap(
            result.filtered_frame,
            show=show,
            save_path=_sp("heatmap_filtered.png"),
        )
        plot_fused_signal(
            result.extraction,
            result.estimate,
            show=show,
            save_path=_sp("fused_signal.png"),
        )

        # STFT time-track (only when we have enough data)
        try:
            track = estimate_stft(
                result.extraction.signal,
                result.extraction.fs_hz,
                freq_band_hz=(args.lowcut, args.highcut),
            )
            plot_respiration_rate_over_time(
                track,
                show=show,
                save_path=_sp("rate_over_time.png"),
            )
        except ValueError:
            pass  # Signal too short for STFT window – skip the time-track plot

    print("Done.")


if __name__ == "__main__":
    main()
