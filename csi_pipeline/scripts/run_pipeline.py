"""
run_pipeline.py
===============
Command-line entry point that ties together the mock data generator,
DSP pipeline, and optional visualisation in a single runnable script.

Typical usage
-------------
# 1. Generate mock data, run the pipeline, and save the filtered output:
    python run_pipeline.py

# 2. Use an existing CSV (skip data generation):
    python run_pipeline.py --input ../data/raw/my_capture.csv --no-generate

# 3. Customise the filter band and show diagnostic plots:
    python run_pipeline.py --lowcut 0.15 --highcut 0.45 --order 6 --plot

# 4. Process only a subset of subcarriers for speed:
    python run_pipeline.py --subcarriers 0 1 2 3 4

Design notes
------------
* All heavyweight imports (NumPy, SciPy, Matplotlib) happen inside the
  functions that need them, keeping ``--help`` fast.
* The script deliberately mirrors the ``generate_mock_data.py`` CLI so
  data-generation options can be passed through end-to-end.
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
        description="Phase 1 Wi-Fi CSI DSP pipeline – generate, filter, and visualise.",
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
        help="Path to the raw CSI CSV (generated or real).",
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
    filt_group = parser.add_argument_group("Butterworth bandpass filter")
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
        help="Show diagnostic plots after filtering.",
    )
    out_group.add_argument(
        "--save-plots",
        action="store_true",
        help="Save diagnostic plots to data/processed/ instead of displaying.",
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
    # Step 2 – run the DSP pipeline                                        #
    # ------------------------------------------------------------------ #
    from csi_pipeline.pipeline.processor import run_pipeline
    from csi_pipeline.pipeline.filters import FilterConfig

    fconfig = FilterConfig(
        lowcut_hz=args.lowcut,
        highcut_hz=args.highcut,
        order=args.order,
    )

    raw_frame = None  # will be loaded inside run_pipeline
    filtered_frame = run_pipeline(
        csv_path=args.input,
        filter_config=fconfig,
        output_path=args.output,
        subcarrier_ids=args.subcarriers,
        verbose=True,
    )

    # Also load the raw frame for the comparison plot (re-uses cached CSV)
    if args.plot or args.save_plots:
        from csi_pipeline.pipeline.ingestion import load_csv
        raw_frame = load_csv(args.input, subcarrier_ids=args.subcarriers)

    # ------------------------------------------------------------------ #
    # Step 3 – (optional) visualise                                        #
    # ------------------------------------------------------------------ #
    if args.plot or args.save_plots:
        from csi_pipeline.utils.visualization import (
            plot_raw_vs_filtered,
            plot_frequency_spectrum,
            plot_subcarrier_heatmap,
        )

        processed_dir = os.path.join(_PROJECT_ROOT, "csi_pipeline", "data", "processed")
        sub_idx = int(filtered_frame.subcarrier_indices[0])

        # Determine save paths (None if only showing interactively)
        def _sp(name: str):
            return os.path.join(processed_dir, name) if args.save_plots else None

        show = args.plot and not args.save_plots

        plot_raw_vs_filtered(
            raw_frame, filtered_frame,
            subcarrier_idx=sub_idx,
            show=show,
            save_path=_sp("raw_vs_filtered.png"),
        )
        plot_frequency_spectrum(
            filtered_frame,
            subcarrier_idx=sub_idx,
            show=show,
            save_path=_sp("psd_filtered.png"),
        )
        plot_subcarrier_heatmap(
            filtered_frame,
            show=show,
            save_path=_sp("heatmap_filtered.png"),
        )

    print("Done.")


if __name__ == "__main__":
    main()
