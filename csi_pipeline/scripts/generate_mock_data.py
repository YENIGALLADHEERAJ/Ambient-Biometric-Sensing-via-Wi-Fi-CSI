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
                 + A_breath  * sin(2π * f_breath  * t + φ_sub)
                 + A_cardiac * sin(2π * f_cardiac * t + φ_sub_c)
                 + noise_amplitude(t)

    phase(t)    = P_static
                 + P_breath  * sin(2π * f_breath  * t + φ_sub   + π/4)
                 + P_cardiac * sin(2π * f_cardiac * t + φ_sub_c + π/4)
                 + noise_phase(t)

where:
  - A_static / P_static    : constant offset (static room reflections)
  - A_breath / P_breath    : tiny amplitude of the respiration component
  - A_cardiac / P_cardiac  : even tinier cardiac (heartbeat) component
  - f_breath               : breathing frequency in [0.2, 0.3] Hz
  - f_cardiac              : heart-rate frequency in [0.8, 2.5] Hz
  - φ_sub, φ_sub_c         : per-subcarrier phase offsets (multipath)
  - noise_*                : zero-mean Gaussian noise (heavy, σ >> A_breath)

The signal-to-noise ratio (SNR) is intentionally low (~−20 dB for
breathing, ~−30 dB for cardiac) so that the DSP pipeline must work hard
to recover both signals.

Output CSV columns
------------------
timestamp_s, subcarrier_idx, amplitude, phase_rad

Usage
-----
    python generate_mock_data.py [--output PATH] [--duration 60]
                                  [--fs 20] [--n-subcarriers 30]
                                  [--seed 42]
                                  [--breath-freq 0.25]
                                  [--cardiac-freq 1.1]
                                  [--no-cardiac]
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

# Cardiac (heartbeat) parameters  — ~10× smaller than breathing
CARDIAC_FREQ_HZ = 1.1          # 66 BPM – typical adult at rest
CARDIAC_AMP_AMPLITUDE = 0.008  # cardiac amplitude modulation depth
CARDIAC_AMP_PHASE = 0.012      # cardiac phase modulation depth (radians)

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
    assign independent Gaussian offsets to amplitude and phase.  Two
    per-subcarrier phase offsets are generated: one for breathing and one
    for the cardiac component, since they propagate through different multipath
    combinations.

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
        'phi' (breathing phase shift), and 'phi_cardiac' (cardiac phase shift).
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
                # Per-subcarrier cardiac phase offset (independent of breathing)
                "phi_cardiac": rng.uniform(0, 2 * math.pi),
            }
        )
    return profiles


def generate_csi_data(
    duration_s: float = DEFAULT_DURATION_S,
    fs_hz: float = DEFAULT_FS_HZ,
    n_subcarriers: int = DEFAULT_N_SUBCARRIERS,
    seed: int = DEFAULT_SEED,
    breath_freq_hz: float = BREATH_FREQ_HZ,
    cardiac_freq_hz: float = CARDIAC_FREQ_HZ,
    include_cardiac: bool = True,
) -> list[dict]:
    """
    Generate synthetic CSI data as a list of row dictionaries.

    Each row represents one (timestamp, subcarrier) measurement:
      { 'timestamp_s', 'subcarrier_idx', 'amplitude', 'phase_rad' }

    The embedded breathing signal is at ``breath_freq_hz`` Hz and the
    cardiac signal is at ``cardiac_freq_hz`` Hz, both with amplitudes much
    smaller than the Gaussian noise floor, requiring narrowband bandpass
    filtering to extract.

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
    breath_freq_hz : float
        Breathing frequency (Hz) to embed in the signal.
    cardiac_freq_hz : float
        Cardiac frequency (Hz) to embed.  Ignored when ``include_cardiac``
        is ``False``.
    include_cardiac : bool
        Whether to embed a cardiac (heartbeat) component.  Set to ``False``
        to reproduce the original single-vital mock data.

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
            breath_angle = 2.0 * math.pi * breath_freq_hz * t + profile["phi"]

            # ----------------------------------------------------------
            # 2. Cardiac sine wave (much smaller, higher frequency)
            # ----------------------------------------------------------
            cardiac_angle = 2.0 * math.pi * cardiac_freq_hz * t + profile["phi_cardiac"]
            cardiac_amp_contribution = (
                CARDIAC_AMP_AMPLITUDE * math.sin(cardiac_angle)
                if include_cardiac else 0.0
            )
            cardiac_phase_contribution = (
                CARDIAC_AMP_PHASE * math.sin(cardiac_angle + math.pi / 4.0)
                if include_cardiac else 0.0
            )

            # Amplitude: static offset + breathing + cardiac + noise
            amplitude = (
                profile["static_amp"]
                + BREATH_AMP_AMPLITUDE * math.sin(breath_angle)
                + cardiac_amp_contribution
                + rng.gauss(0.0, NOISE_AMP_STD)
            )

            # Phase: static offset + breathing + cardiac (π/4 ahead) + noise.
            # Stored as raw (unwrapped) phase — no modular wrap needed here.
            phase_rad = (
                profile["static_phase"]
                + BREATH_AMP_PHASE * math.sin(breath_angle + math.pi / 4.0)
                + cardiac_phase_contribution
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
    parser.add_argument(
        "--breath-freq",
        type=float,
        default=BREATH_FREQ_HZ,
        help=f"Breathing frequency in Hz (default: {BREATH_FREQ_HZ})",
    )
    parser.add_argument(
        "--cardiac-freq",
        type=float,
        default=CARDIAC_FREQ_HZ,
        help=f"Cardiac frequency in Hz (default: {CARDIAC_FREQ_HZ})",
    )
    parser.add_argument(
        "--no-cardiac",
        action="store_true",
        help="Omit the cardiac component (reproduce original single-vital data).",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    rows = generate_csi_data(
        duration_s=args.duration,
        fs_hz=args.fs,
        n_subcarriers=args.n_subcarriers,
        seed=args.seed,
        breath_freq_hz=args.breath_freq,
        cardiac_freq_hz=args.cardiac_freq,
        include_cardiac=not args.no_cardiac,
    )
    write_csv(rows, args.output)


if __name__ == "__main__":
    main()
