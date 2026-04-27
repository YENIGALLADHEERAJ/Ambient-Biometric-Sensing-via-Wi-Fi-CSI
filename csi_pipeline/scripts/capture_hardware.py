"""
capture_hardware.py
===================
Hardware-agnostic Wi-Fi CSI capture script.

This script bridges real 802.11 Wi-Fi hardware to the standard 4-column CSV
schema expected by the rest of the pipeline:

    timestamp_s, subcarrier_idx, amplitude, phase_rad

Supported hardware platforms
-----------------------------
* **ESP32** (Espressif ESP-CSI-Tool) — packets arrive as JSON or binary via
  a UDP socket on a configurable port.  The ESP32 must be flashed with the
  ``esp-csi`` firmware and configured to stream to this host's IP.
* **Intel 5300** (Linux CSI Tool) — CSI is written by the kernel driver to a
  ``/proc/net/atheros_csi_tool`` or pipe endpoint; this adapter reads from a
  named pipe or file path.
* **Nexmon** (Nexmon CSI / bcm43xx) — packets arrive as UDP datagrams from
  the Raspberry Pi / Jetson device.

Hardware-agnostic design
------------------------
The script is organised as a lightweight adapter pattern:

    HardwareAdapter (abstract base)
     ├── ESP32Adapter        — UDP JSON stream
     ├── Intel5300Adapter    — file / named-pipe stream
     └── NexmonAdapter       — UDP binary stream

Each adapter must implement :meth:`HardwareAdapter.read_packet` which returns
either a :class:`RawPacket` or ``None`` (when no packet is available).

The main loop reads packets from the chosen adapter, converts them to rows,
and streams them to a CSV file in the standard schema.

Usage
-----
    # Capture from ESP32 on UDP port 5500 for 60 seconds:
    python capture_hardware.py --hardware esp32 --port 5500 --duration 60

    # Capture from Intel 5300 via named pipe:
    python capture_hardware.py --hardware intel5300 --pipe /tmp/csi_pipe

    # Capture from Nexmon on UDP port 5600:
    python capture_hardware.py --hardware nexmon --port 5600 --duration 120

    # Dry-run: simulate hardware output (useful for CI / testing):
    python capture_hardware.py --hardware mock --duration 10 --output /tmp/hw_test.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import socket
import struct
import sys
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Iterator, List, Optional

# ---------------------------------------------------------------------------
# Shared types
# ---------------------------------------------------------------------------

@dataclass
class RawPacket:
    """
    Minimal intermediate representation of a single CSI packet from hardware.

    Attributes
    ----------
    timestamp_s : float
        Capture timestamp in seconds since the POSIX epoch (or since the
        start of the capture for relative timestamps).
    subcarrier_amplitudes : list[float]
        Per-subcarrier CSI amplitude values.  Length == number of subcarriers.
    subcarrier_phases : list[float]
        Per-subcarrier CSI phase values in radians.  Same length as amplitudes.
    """

    timestamp_s: float
    subcarrier_amplitudes: List[float]
    subcarrier_phases: List[float]

    @property
    def n_subcarriers(self) -> int:
        return len(self.subcarrier_amplitudes)


@dataclass
class CaptureConfig:
    """
    Parameters that control the capture session.

    Attributes
    ----------
    duration_s : float
        Maximum capture duration in seconds.  ``0`` means capture until
        interrupted by Ctrl-C.
    output_path : str
        Destination CSV path.
    host : str
        Local host/IP to bind the UDP socket on (for UDP-based adapters).
    port : int
        UDP port to listen on (for UDP-based adapters).
    pipe_path : str
        Path to the named pipe or ``/proc`` endpoint (Intel 5300 adapter).
    verbose : bool
        Print per-packet progress to stdout.
    """

    duration_s: float = 60.0
    output_path: str = "data/raw/hardware_csi.csv"
    host: str = "0.0.0.0"
    port: int = 5500
    pipe_path: str = "/tmp/csi_pipe"
    verbose: bool = True


# ---------------------------------------------------------------------------
# Abstract hardware adapter
# ---------------------------------------------------------------------------

class HardwareAdapter(ABC):
    """
    Abstract base for all hardware-specific CSI reading backends.

    Subclasses must override :meth:`read_packet` and optionally
    :meth:`open` / :meth:`close` for resource management.
    """

    @abstractmethod
    def open(self, config: CaptureConfig) -> None:
        """Open the hardware resource (socket, file, pipe, etc.)."""

    @abstractmethod
    def close(self) -> None:
        """Release the hardware resource."""

    @abstractmethod
    def read_packet(self) -> Optional[RawPacket]:
        """
        Read one CSI packet from the hardware.

        Returns
        -------
        RawPacket or None
            ``None`` when no packet is currently available (non-blocking
            adapters) or when the stream is exhausted.

        Raises
        ------
        IOError
            On unrecoverable hardware / communication errors.
        """


# ---------------------------------------------------------------------------
# ESP32 adapter  (UDP JSON stream)
# ---------------------------------------------------------------------------

class ESP32Adapter(HardwareAdapter):
    """
    Reads CSI packets from an ESP32 running the Espressif ESP-CSI-Tool
    firmware.

    The ESP32 transmits one UDP datagram per CSI measurement.  Each datagram
    is a JSON object with the following schema (only the used fields shown)::

        {
          "timestamp_ms": 123456,
          "csi_data": [
            {"subcarrier": 0, "amplitude": 3.14, "phase": -1.57},
            ...
          ]
        }

    Setup
    -----
    1. Flash the ESP32 with ``esp-csi`` firmware (Espressif GitHub).
    2. Set the target IP and port in ``menuconfig`` to match this host.
    3. Run this script before powering up the ESP32 (or it will miss packets).
    """

    def __init__(self) -> None:
        self._sock: Optional[socket.socket] = None
        self._start_time: float = 0.0

    def open(self, config: CaptureConfig) -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((config.host, config.port))
        self._sock.settimeout(0.5)  # non-blocking with 500 ms timeout
        self._start_time = time.time()
        print(f"[ESP32] Listening on {config.host}:{config.port} …")

    def close(self) -> None:
        if self._sock is not None:
            self._sock.close()
            self._sock = None

    def read_packet(self) -> Optional[RawPacket]:
        if self._sock is None:
            raise IOError("Adapter not opened. Call open() first.")
        try:
            data, _ = self._sock.recvfrom(65535)
        except socket.timeout:
            return None

        try:
            payload = json.loads(data.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            # Corrupted packet — skip rather than crash
            print(f"[ESP32] Skipping malformed packet: {exc}", file=sys.stderr)
            return None

        # Derive timestamp: prefer hardware timestamp if present, else wall clock
        ts_ms = payload.get("timestamp_ms")
        ts_s = (ts_ms / 1000.0) if ts_ms is not None else time.time()

        csi_entries = payload.get("csi_data", [])
        if not csi_entries:
            return None

        # Sort by subcarrier index for deterministic column ordering
        csi_entries = sorted(csi_entries, key=lambda e: e.get("subcarrier", 0))
        amplitudes = [float(e.get("amplitude", 0.0)) for e in csi_entries]
        phases = [float(e.get("phase", 0.0)) for e in csi_entries]

        return RawPacket(
            timestamp_s=ts_s,
            subcarrier_amplitudes=amplitudes,
            subcarrier_phases=phases,
        )


# ---------------------------------------------------------------------------
# Intel 5300 adapter  (Linux CSI Tool — named pipe / file)
# ---------------------------------------------------------------------------

class Intel5300Adapter(HardwareAdapter):
    """
    Reads CSI records from the Intel 5300 NIC using the Linux CSI Tool.

    The kernel driver writes binary records to a ``/proc`` endpoint or a
    named pipe.  This adapter parses the binary format documented at:
    https://dhalperi.github.io/linux-80211n-csitool/

    Binary record layout (little-endian, one record per CSI measurement)::

        [4B: timestamp_us] [1B: n_subcarriers]
        [n_subcarriers × 4B float32: amplitudes]
        [n_subcarriers × 4B float32: phases_rad]

    This is a simplified interpretation; the actual Intel CSI Tool format
    also includes antenna-pair matrices.  Adapt the struct format string to
    match the exact firmware version you are using.

    Setup
    -----
    1. Patch the Linux kernel with the Intel 5300 CSI Tool patches.
    2. Create a named pipe::

           mkfifo /tmp/csi_pipe

    3. Start the csi_collector program that pipes kernel records to the fifo.
    4. Run this adapter pointing at the fifo::

           python capture_hardware.py --hardware intel5300 --pipe /tmp/csi_pipe
    """

    _HEADER_FMT = "<IB"   # timestamp_us (uint32), n_subcarriers (uint8)
    _HEADER_SIZE = struct.calcsize(_HEADER_FMT)

    def __init__(self) -> None:
        self._fh = None

    def open(self, config: CaptureConfig) -> None:
        pipe = config.pipe_path
        if not os.path.exists(pipe):
            raise FileNotFoundError(
                f"Intel 5300 pipe/file not found: {pipe}.  "
                "Start the csi_collector program first, or create the named pipe."
            )
        self._fh = open(pipe, "rb")  # noqa: WPS515
        print(f"[Intel5300] Reading from: {pipe}")

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def read_packet(self) -> Optional[RawPacket]:
        if self._fh is None:
            raise IOError("Adapter not opened.")

        header_bytes = self._fh.read(self._HEADER_SIZE)
        if len(header_bytes) < self._HEADER_SIZE:
            return None  # EOF / pipe drained

        timestamp_us, n_sub = struct.unpack(self._HEADER_FMT, header_bytes)
        ts_s = timestamp_us / 1_000_000.0

        float_bytes_needed = n_sub * 4 * 2  # amplitudes + phases, each float32
        payload = self._fh.read(float_bytes_needed)
        if len(payload) < float_bytes_needed:
            return None

        values = struct.unpack(f"<{n_sub * 2}f", payload)
        amplitudes = list(values[:n_sub])
        phases = list(values[n_sub:])

        return RawPacket(
            timestamp_s=ts_s,
            subcarrier_amplitudes=amplitudes,
            subcarrier_phases=phases,
        )


# ---------------------------------------------------------------------------
# Nexmon adapter  (Nexmon CSI — UDP binary)
# ---------------------------------------------------------------------------

class NexmonAdapter(HardwareAdapter):
    """
    Reads CSI from a device running Nexmon CSI firmware (Raspberry Pi 4,
    Jetson, etc. with Broadcom BCM43xx chips).

    Nexmon encodes each CSI report as a UDP datagram in the following
    structure (little-endian)::

        [8B magic: 0x11111111 11111111]
        [2B: core+spatial_stream index]
        [2B: channel number]
        [2B: bandwidth (20/40/80 MHz)]
        [2B: n_subcarriers]
        [n_subcarriers × 4B: complex32 (I: int16, Q: int16)]

    Amplitude is computed as ``sqrt(I² + Q²)``, phase as ``atan2(Q, I)``.

    Setup
    -----
    1. Flash the Nexmon firmware patch on the Broadcom chip.
    2. Configure ``nexutil`` to stream to this host's IP and port.
    3. Run this adapter::

           python capture_hardware.py --hardware nexmon --port 5600
    """

    _MAGIC = 0x1111111111111111
    _HEADER_FMT = "<Q2H2H"   # magic(uint64), core(uint16), chan(uint16), bw(uint16), n_sub(uint16)
    _HEADER_SIZE = struct.calcsize(_HEADER_FMT)

    def __init__(self) -> None:
        self._sock: Optional[socket.socket] = None

    def open(self, config: CaptureConfig) -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((config.host, config.port))
        self._sock.settimeout(0.5)
        print(f"[Nexmon] Listening on {config.host}:{config.port} …")

    def close(self) -> None:
        if self._sock is not None:
            self._sock.close()
            self._sock = None

    def read_packet(self) -> Optional[RawPacket]:
        if self._sock is None:
            raise IOError("Adapter not opened.")
        try:
            data, _ = self._sock.recvfrom(65535)
        except socket.timeout:
            return None

        if len(data) < self._HEADER_SIZE:
            return None

        header = struct.unpack(self._HEADER_FMT, data[: self._HEADER_SIZE])
        magic, _core, _chan, _bw, n_sub = header

        if magic != self._MAGIC:
            return None  # not a Nexmon CSI packet

        payload = data[self._HEADER_SIZE:]
        expected = n_sub * 4  # n_sub complex32 (2× int16)
        if len(payload) < expected:
            return None

        iq_values = struct.unpack(f"<{n_sub * 2}h", payload[:expected])
        amplitudes = []
        phases = []
        for i in range(n_sub):
            I = iq_values[2 * i]
            Q = iq_values[2 * i + 1]
            amplitudes.append(math.sqrt(I * I + Q * Q))
            phases.append(math.atan2(Q, I))

        return RawPacket(
            timestamp_s=time.time(),
            subcarrier_amplitudes=amplitudes,
            subcarrier_phases=phases,
        )


# ---------------------------------------------------------------------------
# Mock adapter  (software-simulated, for CI / dry-run)
# ---------------------------------------------------------------------------

class MockAdapter(HardwareAdapter):
    """
    Software-simulated CSI source that mimics the mock data generator.

    Produces packets at ``fs_hz`` packets/second with the same signal model
    as ``generate_mock_data.py``, including breathing and cardiac components.
    Useful for validating the capture pipeline without real hardware.
    """

    # Matching generate_mock_data defaults
    FS_HZ: float = 20.0
    N_SUBCARRIERS: int = 30
    BREATH_FREQ_HZ: float = 0.25
    CARDIAC_FREQ_HZ: float = 1.1   # ~66 BPM
    BREATH_AMP: float = 0.05
    CARDIAC_AMP: float = 0.008
    NOISE_STD: float = 0.5

    def __init__(self) -> None:
        self._start_time: float = 0.0
        self._next_tick: float = 0.0
        self._sample: int = 0
        self._rng = random.Random(42)
        self._profiles: list = []

    def open(self, config: CaptureConfig) -> None:
        self._start_time = time.time()
        self._next_tick = self._start_time
        self._sample = 0
        self._profiles = [
            {
                "static_amp": self._rng.gauss(5.0, 1.0),
                "static_phase": self._rng.uniform(-math.pi, math.pi),
                "phi_breath": self._rng.uniform(0, 2 * math.pi),
                "phi_cardiac": self._rng.uniform(0, 2 * math.pi),
            }
            for _ in range(self.N_SUBCARRIERS)
        ]
        print(f"[Mock] Simulated hardware adapter running at {self.FS_HZ} Hz …")

    def close(self) -> None:
        pass

    def read_packet(self) -> Optional[RawPacket]:
        now = time.time()
        if now < self._next_tick:
            time.sleep(max(0.0, self._next_tick - now))

        t = self._sample / self.FS_HZ
        self._next_tick += 1.0 / self.FS_HZ
        self._sample += 1

        amplitudes = []
        phases = []
        for p in self._profiles:
            b_ang = 2 * math.pi * self.BREATH_FREQ_HZ * t + p["phi_breath"]
            c_ang = 2 * math.pi * self.CARDIAC_FREQ_HZ * t + p["phi_cardiac"]
            amp = (
                p["static_amp"]
                + self.BREATH_AMP * math.sin(b_ang)
                + self.CARDIAC_AMP * math.sin(c_ang)
                + self._rng.gauss(0, self.NOISE_STD)
            )
            phase = (
                p["static_phase"]
                + self.BREATH_AMP * 1.6 * math.sin(b_ang + math.pi / 4)
                + self.CARDIAC_AMP * 1.6 * math.sin(c_ang + math.pi / 4)
                + self._rng.gauss(0, self.NOISE_STD * 0.8)
            )
            amplitudes.append(amp)
            phases.append(phase)

        return RawPacket(
            timestamp_s=self._start_time + t,
            subcarrier_amplitudes=amplitudes,
            subcarrier_phases=phases,
        )


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

_ADAPTERS: dict[str, type] = {
    "esp32": ESP32Adapter,
    "intel5300": Intel5300Adapter,
    "nexmon": NexmonAdapter,
    "mock": MockAdapter,
}


def get_adapter(name: str) -> HardwareAdapter:
    """
    Instantiate a hardware adapter by name.

    Parameters
    ----------
    name : str
        One of ``'esp32'``, ``'intel5300'``, ``'nexmon'``, ``'mock'``.

    Returns
    -------
    HardwareAdapter

    Raises
    ------
    ValueError
        If ``name`` is not a known adapter.
    """
    cls = _ADAPTERS.get(name.lower())
    if cls is None:
        raise ValueError(
            f"Unknown hardware adapter {name!r}.  "
            f"Choose from: {list(_ADAPTERS.keys())}"
        )
    return cls()


# ---------------------------------------------------------------------------
# CSV writer
# ---------------------------------------------------------------------------

class CSVWriter:
    """
    Streaming CSV writer that appends rows in the standard pipeline schema.

    Flushes on every write so partial captures are valid CSVs even if the
    capture is interrupted by Ctrl-C.
    """

    _FIELDNAMES = ["timestamp_s", "subcarrier_idx", "amplitude", "phase_rad"]

    def __init__(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._path = path
        self._fh = open(path, "w", newline="", encoding="utf-8")  # noqa: WPS515
        self._writer = csv.DictWriter(self._fh, fieldnames=self._FIELDNAMES)
        self._writer.writeheader()
        self._fh.flush()
        self._n_rows = 0

    def write_packet(self, packet: RawPacket) -> None:
        """Write all subcarriers of a single CSI packet as individual rows."""
        for k in range(packet.n_subcarriers):
            self._writer.writerow(
                {
                    "timestamp_s": round(packet.timestamp_s, 6),
                    "subcarrier_idx": k,
                    "amplitude": round(packet.subcarrier_amplitudes[k], 6),
                    "phase_rad": round(packet.subcarrier_phases[k], 6),
                }
            )
        self._n_rows += packet.n_subcarriers
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()

    @property
    def n_rows(self) -> int:
        return self._n_rows


# ---------------------------------------------------------------------------
# Main capture loop
# ---------------------------------------------------------------------------

def capture(adapter: HardwareAdapter, config: CaptureConfig) -> int:
    """
    Run the capture loop: read packets → write CSV rows.

    Parameters
    ----------
    adapter : HardwareAdapter
        Opened hardware adapter.
    config : CaptureConfig
        Capture parameters.

    Returns
    -------
    int
        Total number of CSV rows written.
    """
    writer = CSVWriter(config.output_path)
    n_packets = 0
    deadline = time.time() + config.duration_s if config.duration_s > 0 else float("inf")

    print(
        f"Capturing CSI data → {config.output_path}  "
        f"(duration: {'unlimited' if config.duration_s <= 0 else f'{config.duration_s:.0f} s'})"
    )
    print("Press Ctrl-C to stop early.")

    try:
        while time.time() < deadline:
            packet = adapter.read_packet()
            if packet is None:
                continue
            writer.write_packet(packet)
            n_packets += 1
            if config.verbose and n_packets % 100 == 0:
                print(
                    f"\r  {n_packets} packets captured "
                    f"({writer.n_rows:,} rows) …",
                    end="",
                    flush=True,
                )
    except KeyboardInterrupt:
        print("\n[capture] Interrupted by user.")
    finally:
        writer.close()
        adapter.close()

    print(
        f"\n[capture] Done: {n_packets} packets → "
        f"{writer.n_rows:,} rows → {config.output_path}"
    )
    return writer.n_rows


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Hardware-agnostic Wi-Fi CSI capture script.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--hardware",
        choices=list(_ADAPTERS.keys()),
        default="mock",
        help="Hardware adapter to use.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=60.0,
        help="Capture duration in seconds. 0 = run until Ctrl-C.",
    )
    parser.add_argument(
        "--output",
        default=os.path.join(
            os.path.dirname(__file__), "..", "data", "raw", "hardware_csi.csv"
        ),
        help="Output CSV path.",
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Local IP to bind the UDP socket on (ESP32/Nexmon).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=5500,
        help="UDP port to listen on (ESP32/Nexmon).",
    )
    parser.add_argument(
        "--pipe",
        default="/tmp/csi_pipe",
        help="Named pipe / proc endpoint path (Intel 5300).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-packet progress output.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    config = CaptureConfig(
        duration_s=args.duration,
        output_path=os.path.abspath(args.output),
        host=args.host,
        port=args.port,
        pipe_path=args.pipe,
        verbose=not args.quiet,
    )
    adapter = get_adapter(args.hardware)
    adapter.open(config)
    capture(adapter, config)


if __name__ == "__main__":
    main()
