"""
generate_mock_data.py
=====================
Mock Wi-Fi CSI data generator for Phase 1 testing.

Purpose
-------
Real 802.11 CSI data is collected with specialised firmware (e.g. Intel
5300 NIC or ESP32 CSI tool). Because we cannot run that hardware in a
development environment, this script synthesises a statistically realistic
CSV file whose structure mirrors what those tools produce.

Signal model
------------
Each subcarrier measurement consists of:

    amplitude(t) = A_static
                 + A_breath * sin(2π * f_breath * t + φ_sub)
                 + noise_amplitude(t)

    phase(t)    = P_static
                 + P_breath * sin(2π * f_breath * t + φ_sub + π/4)
                 + noise_phase(t)

where:
  - A_static / P_static  : constant offset (static room reflections)
  - A_breath / P_breath  : tiny amplitude of the respiration component
  - f_breath             : breathing frequency in [0.2, 0.3] Hz
  - φ_sub                : per-subcarrier phase offset (models multipath)
  - noise_*              : zero-mean Gaussian noise (heavy, σ >> A_breath)

The signal-to-noise ratio (SNR) is intentionally low (~−20 dB) so that
the DSP pipeline must work hard to recover the respiration signal.

Output CSV columns
------------------
timestamp_s, subcarrier_idx, amplitude, phase_rad

Usage
-----
    python generate_mock_data.py [--output PATH] [--duration 60]
                                  [--fs 20] [--n-subcarriers 30]
                                  [--seed 42]
"""

import argparse
import os
import csv
import math
import random

# ---------------------------------------------------------------------------
# Constants / defaults
# ---------------------------------------------------------------------------
DEFAULT_OUTPUT = os.path.join(
    os.path.dirname(__file__), "..", "data", "raw", "mock_csi.csv"
)
DEFAULT_DURATION_S = 60        # seconds of simulated capture
DEFAULT_FS_HZ = 20             # CSI packet rate (samples per second)
DEFAULT_N_SUBCARRIERS = 30     # 802.11n/ac OFDM subcarrier count (subset)
DEFAULT_SEED = 42              # RNG seed for reproducibility

# Respiration parameters
BREATH_FREQ_HZ = 0.25          # 15 breaths/min – typical adult at rest
BREATH_AMP_AMPLITUDE = 0.05    # amplitude modulation depth (arbitrary units)
BREATH_AMP_PHASE = 0.08        # phase modulation depth (radians)

# Static reflection baseline (simulates furniture / walls)
STATIC_AMPLITUDE_MEAN = 5.0
STATIC_AMPLITUDE_STD = 1.0    # per-subcarrier variance

# Noise parameters (σ >> breathing signal → intentionally hard to see by eye)
NOISE_AMP_STD = 0.50
NOISE_PHASE_STD = 0.40


# ---------------------------------------------------------------------------
# Core generation logic
# ---------------------------------------------------------------------------

def _build_subcarrier_profiles(n_subcarriers: int, rng: random.Random) -> list[dict]:
    """
    Pre-compute per-subcarrier static offsets and per-subcarrier phase shifts.

    Each subcarrier sees a slightly different multipath environment, so we
    assign independent Gaussian offsets to amplitude and phase.

    Parameters
    ----------
    n_subcarriers : int
        Number of OFDM subcarriers to simulate.
    rng : random.Random
        Seeded RNG for reproducibility.

    Returns
    -------
    list[dict]
        One dict per subcarrier containing 'static_amp', 'static_phase',
        and 'phi' (per-subcarrier phase shift for the breathing sine wave).
    """
    profiles = []
    for _ in range(n_subcarriers):
        profiles.append(
            {
                # Static amplitude: normally distributed around the mean
                "static_amp": rng.gauss(STATIC_AMPLITUDE_MEAN, STATIC_AMPLITUDE_STD),
                # Static phase: uniformly distributed over [−π, π]
                "static_phase": rng.uniform(-math.pi, math.pi),
                # Per-subcarrier breathing phase offset: models multipath delay
                "phi": rng.uniform(0, 2 * math.pi),
            }
        )
    return profiles


def generate_csi_data(
    duration_s: float = DEFAULT_DURATION_S,
    fs_hz: float = DEFAULT_FS_HZ,
    n_subcarriers: int = DEFAULT_N_SUBCARRIERS,
    seed: int = DEFAULT_SEED,
) -> list[dict]:
    """
    Generate synthetic CSI data as a list of row dictionaries.

    Each row represents one (timestamp, subcarrier) measurement:
      { 'timestamp_s', 'subcarrier_idx', 'amplitude', 'phase_rad' }

    The embedded breathing signal is at ``BREATH_FREQ_HZ`` Hz with an
    amplitude much smaller than the Gaussian noise floor, requiring
    narrowband bandpass filtering to extract.

    Parameters
    ----------
    duration_s : float
        Total duration of the simulated CSI capture in seconds.
    fs_hz : float
        Sampling frequency in Hz (CSI packets per second).
    n_subcarriers : int
        Number of OFDM subcarriers per packet.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    list[dict]
        All generated rows, ordered by timestamp then subcarrier index.
    """
    rng = random.Random(seed)
    profiles = _build_subcarrier_profiles(n_subcarriers, rng)

    # Total number of time-domain samples
    n_samples = int(duration_s * fs_hz)
    # Sample interval in seconds
    dt = 1.0 / fs_hz

    rows = []
    for sample_idx in range(n_samples):
        t = sample_idx * dt  # current time in seconds

        for sub_idx, profile in enumerate(profiles):
            # ----------------------------------------------------------
            # 1. Compute the breathing sine wave at this time sample.
            #    The per-subcarrier phase offset 'phi' means different
            #    subcarriers peak at different times, mirroring real CSI.
            # ----------------------------------------------------------
            breath_angle = 2.0 * math.pi * BREATH_FREQ_HZ * t + profile["phi"]

            # Amplitude: static offset + tiny breathing modulation + noise
            amplitude = (
                profile["static_amp"]
                + BREATH_AMP_AMPLITUDE * math.sin(breath_angle)
                + rng.gauss(0.0, NOISE_AMP_STD)
            )

            # Phase: static offset + tiny breathing modulation (π/4 ahead)
            # + noise.  Wrapped implicitly by the sine; no modular wrap
            # needed here because we store raw (unwrapped) phase.
            phase_rad = (
                profile["static_phase"]
                + BREATH_AMP_PHASE * math.sin(breath_angle + math.pi / 4.0)
                + rng.gauss(0.0, NOISE_PHASE_STD)
            )

            rows.append(
                {
                    "timestamp_s": round(t, 6),
                    "subcarrier_idx": sub_idx,
                    "amplitude": round(amplitude, 6),
                    "phase_rad": round(phase_rad, 6),
                }
            )

    return rows


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def write_csv(rows: list[dict], output_path: str) -> None:
    """
    Persist the generated CSI rows to a CSV file.

    The file is created (including intermediate directories) if it does
    not exist.  An existing file is overwritten.

    Parameters
    ----------
    rows : list[dict]
        Data rows as produced by :func:`generate_csi_data`.
    output_path : str
        Absolute or relative path for the output CSV.
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    fieldnames = ["timestamp_s", "subcarrier_idx", "amplitude", "phase_rad"]
    with open(output_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"[generate_mock_data] Wrote {len(rows):,} rows → {output_path}")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate mock Wi-Fi CSI data with an embedded breathing signal."
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help=f"Output CSV path (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=DEFAULT_DURATION_S,
        help=f"Capture duration in seconds (default: {DEFAULT_DURATION_S})",
    )
    parser.add_argument(
        "--fs",
        type=float,
        default=DEFAULT_FS_HZ,
        help=f"Sampling frequency in Hz (default: {DEFAULT_FS_HZ})",
    )
    parser.add_argument(
        "--n-subcarriers",
        type=int,
        default=DEFAULT_N_SUBCARRIERS,
        help=f"Number of OFDM subcarriers (default: {DEFAULT_N_SUBCARRIERS})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed (default: {DEFAULT_SEED})",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    rows = generate_csi_data(
        duration_s=args.duration,
        fs_hz=args.fs,
        n_subcarriers=args.n_subcarriers,
        seed=args.seed,
    )
    write_csv(rows, args.output)


if __name__ == "__main__":
    main()
