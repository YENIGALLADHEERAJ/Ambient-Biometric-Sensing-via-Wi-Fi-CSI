"""
dashboard.py
============
Phase 7: Real-time vital-sign monitoring dashboard for edge deployment.

This script runs a lightweight Flask web server that:
* Continuously ingests CSI data from a configurable source (live hardware
  capture, replay from CSV, or simulated mock data).
* Runs the dual-vital DSP pipeline on a rolling window.
* Serves a live dashboard at http://localhost:5000 showing:
    - Current respiration rate (BPM) + confidence
    - Current heart rate (BPM) + confidence
    - Motion classification result
    - Time-series plots via Server-Sent Events (SSE)
* Triggers configurable alerts when vital signs leave the normal range.

Usage
-----
    # Run with mock data (no hardware required):
    python dashboard.py

    # Run against a live ESP32 hardware capture:
    python dashboard.py --hardware esp32 --port 5500

    # Replay an existing CSV:
    python dashboard.py --replay /path/to/capture.csv

    # Change alert thresholds:
    python dashboard.py --resp-low 8 --resp-high 30 --hr-low 40 --hr-high 120

    # Change server port:
    python dashboard.py --server-port 8080

Requirements
------------
Flask must be installed::

    pip install flask

Dependencies on the rest of the pipeline are automatically satisfied when
the project is installed.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, asdict
from typing import Deque, Optional, Tuple

import numpy as np

# Ensure project root is on path when invoked directly
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

try:
    from flask import Flask, Response, render_template_string, jsonify
except ImportError as _flask_err:
    raise ImportError(
        "Flask is required for the dashboard.  "
        "Install with: pip install flask"
    ) from _flask_err


# ---------------------------------------------------------------------------
# Alert configuration
# ---------------------------------------------------------------------------

@dataclass
class AlertConfig:
    """
    Configurable thresholds that trigger alerts.

    An alert is triggered when an estimated rate falls outside [low, high].
    """

    resp_low_bpm: float = 8.0    # < 8 BPM → bradypnea (too slow)
    resp_high_bpm: float = 30.0  # > 30 BPM → tachypnea (too fast)
    hr_low_bpm: float = 40.0     # < 40 BPM → bradycardia
    hr_high_bpm: float = 180.0   # > 180 BPM → tachycardia
    min_confidence: float = 2.0  # below this confidence → "low quality" alert

    def check_resp(self, bpm: float, confidence: float) -> Optional[str]:
        """Return an alert string if the respiratory rate is out of range."""
        if confidence < self.min_confidence:
            return f"LOW_CONFIDENCE_RESP (conf={confidence:.1f})"
        if bpm < self.resp_low_bpm:
            return f"BRADYPNEA ({bpm:.1f} BPM < {self.resp_low_bpm})"
        if bpm > self.resp_high_bpm:
            return f"TACHYPNEA ({bpm:.1f} BPM > {self.resp_high_bpm})"
        return None

    def check_hr(self, bpm: float, confidence: float) -> Optional[str]:
        """Return an alert string if the heart rate is out of range."""
        if confidence < self.min_confidence:
            return f"LOW_CONFIDENCE_HR (conf={confidence:.1f})"
        if bpm < self.hr_low_bpm:
            return f"BRADYCARDIA ({bpm:.1f} BPM < {self.hr_low_bpm})"
        if bpm > self.hr_high_bpm:
            return f"TACHYCARDIA ({bpm:.1f} BPM > {self.hr_high_bpm})"
        return None


# ---------------------------------------------------------------------------
# Shared state (thread-safe via deques and a lock)
# ---------------------------------------------------------------------------

_MAX_HISTORY = 120  # seconds of history at ~1 estimate per second

@dataclass
class VitalReading:
    timestamp: float
    resp_bpm: float
    resp_conf: float
    hr_bpm: float
    hr_conf: float
    motion_type: str
    resp_alert: Optional[str]
    hr_alert: Optional[str]


class DashboardState:
    """Thread-safe shared state for the dashboard."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._history: Deque[VitalReading] = deque(maxlen=_MAX_HISTORY)
        self._latest: Optional[VitalReading] = None
        self._sse_queue: queue.Queue = queue.Queue(maxsize=50)

    def push(self, reading: VitalReading) -> None:
        with self._lock:
            self._history.append(reading)
            self._latest = reading
        # Non-blocking put to SSE queue
        try:
            self._sse_queue.put_nowait(reading)
        except queue.Full:
            pass

    def latest(self) -> Optional[VitalReading]:
        with self._lock:
            return self._latest

    def history(self) -> list:
        with self._lock:
            return list(self._history)

    def sse_events(self):
        """Generator that yields SSE data strings."""
        while True:
            try:
                reading = self._sse_queue.get(timeout=5.0)
                data = json.dumps(asdict(reading))
                yield f"data: {data}\n\n"
            except queue.Empty:
                # Heartbeat to keep the connection alive
                yield ": heartbeat\n\n"


# ---------------------------------------------------------------------------
# Pipeline worker (runs in a background thread)
# ---------------------------------------------------------------------------

def _pipeline_worker(
    state: DashboardState,
    alert_config: AlertConfig,
    hardware: str,
    port: int,
    replay_path: Optional[str],
    window_s: float = 30.0,
    step_s: float = 1.0,
    fs_hz: float = 20.0,
) -> None:
    """
    Background thread: ingest CSI data, run pipeline, push readings.

    Uses a rolling window approach:
    * Accumulate ``window_s`` seconds of samples.
    * Every ``step_s`` seconds, process the most recent window and push a
      :class:`VitalReading` to the shared state.
    """
    from csi_pipeline.pipeline.filters import FilterConfig, CardiacFilterConfig
    from csi_pipeline.pipeline.processor import run_dual_pipeline
    from csi_pipeline.pipeline.motion_classifier import classify_motion
    from csi_pipeline.pipeline.feature_extraction import extract_features
    from csi_pipeline.pipeline.ingestion import CSIFrame

    # ---- Choose data source ----
    if replay_path is not None:
        rows_iter = _replay_csv_rows(replay_path, fs_hz)
    else:
        rows_iter = _live_capture_rows(hardware, port, fs_hz)

    # Rolling buffers: (T,) arrays for one subcarrier (subcarrier 0)
    window_samples = int(window_s * fs_hz)
    n_subcarriers = 30  # will be updated from first packet
    amp_buffer: Deque[np.ndarray] = deque(maxlen=window_samples)
    phase_buffer: Deque[np.ndarray] = deque(maxlen=window_samples)
    ts_buffer: Deque[float] = deque(maxlen=window_samples)

    last_estimate_time = 0.0
    t_start = time.time()

    for ts, amp_row, phase_row in rows_iter:
        n_subcarriers = len(amp_row)
        amp_buffer.append(amp_row)
        phase_buffer.append(phase_row)
        ts_buffer.append(ts)

        now = time.time()
        # Process at most once per step_s
        if (now - last_estimate_time) < step_s:
            continue
        if len(amp_buffer) < window_samples:
            continue

        last_estimate_time = now

        try:
            amp_mat = np.array(amp_buffer)     # (T, K)
            phase_mat = np.array(phase_buffer)  # (T, K)
            ts_arr = np.array(ts_buffer)

            # Build a CSIFrame from the rolling window
            sub_indices = np.arange(n_subcarriers, dtype=np.int32)
            frame = CSIFrame(
                timestamps=ts_arr,
                subcarrier_indices=sub_indices,
                amplitude=amp_mat,
                phase=phase_mat,
                fs_hz=fs_hz,
                source_path="live",
            )

            # Motion classification
            from csi_pipeline.pipeline.feature_extraction import extract_features
            from csi_pipeline.pipeline.filters import filter_csi_frame
            resp_filtered = filter_csi_frame(
                frame, FilterConfig(lowcut_hz=0.1, highcut_hz=0.5)
            )
            fused = extract_features(resp_filtered, method="pca")
            motion = classify_motion(amp_mat, fused.signal, fs_hz)

            # Dual-vital estimation
            import tempfile, csv as _csv
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".csv", delete=False, newline=""
            ) as tmp:
                writer = _csv.DictWriter(
                    tmp,
                    fieldnames=["timestamp_s", "subcarrier_idx", "amplitude", "phase_rad"],
                )
                writer.writeheader()
                for t_idx, t_val in enumerate(ts_arr):
                    for k in range(n_subcarriers):
                        writer.writerow({
                            "timestamp_s": t_val,
                            "subcarrier_idx": k,
                            "amplitude": amp_mat[t_idx, k],
                            "phase_rad": phase_mat[t_idx, k],
                        })
                tmp_path = tmp.name

            result = run_dual_pipeline(
                tmp_path,
                verbose=False,
            )
            os.unlink(tmp_path)

            resp_alert = alert_config.check_resp(
                result.resp_estimate.rate_bpm, result.resp_estimate.confidence
            )
            hr_alert = alert_config.check_hr(
                result.cardiac_estimate.rate_bpm, result.cardiac_estimate.confidence
            )

            reading = VitalReading(
                timestamp=now - t_start,
                resp_bpm=round(result.resp_estimate.rate_bpm, 1),
                resp_conf=round(result.resp_estimate.confidence, 2),
                hr_bpm=round(result.cardiac_estimate.rate_bpm, 1),
                hr_conf=round(result.cardiac_estimate.confidence, 2),
                motion_type=motion.motion_type,
                resp_alert=resp_alert,
                hr_alert=hr_alert,
            )

            state.push(reading)

            if resp_alert or hr_alert:
                print(f"\n⚠️  ALERT: resp={resp_alert}  hr={hr_alert}")

        except Exception as exc:  # noqa: BLE001
            print(f"[pipeline_worker] Error: {exc}", file=sys.stderr)


def _live_capture_rows(hardware: str, port: int, fs_hz: float):
    """Yield (timestamp, amp_row, phase_row) from live hardware."""
    from csi_pipeline.scripts.capture_hardware import get_adapter, CaptureConfig
    config = CaptureConfig(port=port, duration_s=0)  # 0 = run forever
    adapter = get_adapter(hardware)
    adapter.open(config)
    try:
        while True:
            packet = adapter.read_packet()
            if packet is None:
                continue
            yield (
                packet.timestamp_s,
                np.array(packet.subcarrier_amplitudes),
                np.array(packet.subcarrier_phases),
            )
    finally:
        adapter.close()


def _replay_csv_rows(csv_path: str, target_fs: float):
    """Yield (timestamp, amp_row, phase_row) from a CSV file, at real-time pace."""
    import pandas as pd
    df = pd.read_csv(csv_path)
    df_sorted = df.sort_values(["timestamp_s", "subcarrier_idx"])
    timestamps = df_sorted["timestamp_s"].unique()
    timestamps.sort()

    start_wall = time.time()
    first_ts = float(timestamps[0])

    for ts in timestamps:
        subset = df_sorted[df_sorted["timestamp_s"] == ts].sort_values("subcarrier_idx")
        amp_row = subset["amplitude"].to_numpy(dtype=np.float64)
        phase_row = subset["phase_rad"].to_numpy(dtype=np.float64)

        # Pace replay to match real-time
        elapsed_data = float(ts) - first_ts
        elapsed_wall = time.time() - start_wall
        sleep_time = elapsed_data - elapsed_wall
        if sleep_time > 0:
            time.sleep(sleep_time)

        yield float(ts), amp_row, phase_row


# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------

_DASHBOARD_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <title>Wi-Fi CSI Vital Signs Dashboard</title>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: 'Segoe UI', sans-serif; background: #0d1117; color: #c9d1d9; }
    h1 { text-align: center; padding: 20px; color: #58a6ff; font-size: 1.5rem; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 16px; padding: 16px; }
    .card { background: #161b22; border-radius: 10px; padding: 20px; border: 1px solid #30363d; }
    .card h2 { font-size: 0.9rem; color: #8b949e; margin-bottom: 8px; text-transform: uppercase; letter-spacing: 1px; }
    .big-num { font-size: 3rem; font-weight: bold; color: #58a6ff; }
    .unit { font-size: 1rem; color: #8b949e; margin-left: 4px; }
    .conf { font-size: 0.8rem; color: #8b949e; margin-top: 4px; }
    .alert-box { margin-top: 8px; padding: 6px 10px; border-radius: 6px; font-size: 0.85rem; background: #3d1a1a; color: #ff7b72; border: 1px solid #f85149; display: none; }
    .alert-box.active { display: block; }
    .motion-badge { display: inline-block; margin-top: 10px; padding: 4px 12px; border-radius: 20px; font-size: 0.8rem; font-weight: bold; background: #21262d; border: 1px solid #30363d; }
    .motion-static { border-color: #3fb950; color: #3fb950; }
    .motion-periodic { border-color: #d29922; color: #d29922; }
    .motion-walking { border-color: #58a6ff; color: #58a6ff; }
    .motion-no_person { border-color: #8b949e; color: #8b949e; }
    #chart-section { padding: 16px; }
    #chart-section canvas { max-width: 100%; background: #161b22; border-radius: 10px; border: 1px solid #30363d; }
    #status { text-align: center; padding: 8px; font-size: 0.75rem; color: #8b949e; }
  </style>
</head>
<body>
  <h1>📡 Wi-Fi CSI Vital Signs Monitor</h1>
  <div class="grid">
    <div class="card">
      <h2>🫁 Respiration Rate</h2>
      <div>
        <span class="big-num" id="resp-val">--</span>
        <span class="unit">BPM</span>
      </div>
      <div class="conf" id="resp-conf">Confidence: --</div>
      <div class="alert-box" id="resp-alert"></div>
    </div>
    <div class="card">
      <h2>❤️ Heart Rate</h2>
      <div>
        <span class="big-num" id="hr-val">--</span>
        <span class="unit">BPM</span>
      </div>
      <div class="conf" id="hr-conf">Confidence: --</div>
      <div class="alert-box" id="hr-alert"></div>
    </div>
    <div class="card">
      <h2>🏃 Motion</h2>
      <div id="motion-badge" class="motion-badge">--</div>
      <div class="conf" style="margin-top:10px" id="motion-info">Waiting for data …</div>
    </div>
  </div>

  <div id="chart-section">
    <canvas id="vital-chart" height="80"></canvas>
  </div>

  <div id="status">Connected — waiting for readings …</div>

  <script>
    const respVals = [], hrVals = [], labels = [];
    const MAX_POINTS = 60;

    const evtSource = new EventSource('/stream');
    evtSource.onmessage = function(e) {
      const d = JSON.parse(e.data);

      // Update vital sign cards
      document.getElementById('resp-val').textContent = d.resp_bpm.toFixed(1);
      document.getElementById('resp-conf').textContent = 'Confidence: ' + d.resp_conf.toFixed(1);
      document.getElementById('hr-val').textContent = d.hr_bpm.toFixed(1);
      document.getElementById('hr-conf').textContent = 'Confidence: ' + d.hr_conf.toFixed(1);

      // Alerts
      const ra = document.getElementById('resp-alert');
      if (d.resp_alert) { ra.textContent = '⚠️ ' + d.resp_alert; ra.classList.add('active'); }
      else { ra.classList.remove('active'); }
      const ha = document.getElementById('hr-alert');
      if (d.hr_alert) { ha.textContent = '⚠️ ' + d.hr_alert; ha.classList.add('active'); }
      else { ha.classList.remove('active'); }

      // Motion badge
      const badge = document.getElementById('motion-badge');
      badge.textContent = d.motion_type;
      badge.className = 'motion-badge motion-' + d.motion_type;
      document.getElementById('motion-info').textContent = 'Suitable for vitals: ' + (
        ['static','periodic'].includes(d.motion_type) ? '✅ Yes' : '❌ No'
      );

      // History for chart
      labels.push(d.timestamp.toFixed(0) + 's');
      respVals.push(d.resp_bpm);
      hrVals.push(d.hr_bpm);
      if (labels.length > MAX_POINTS) { labels.shift(); respVals.shift(); hrVals.shift(); }

      renderChart();

      document.getElementById('status').textContent =
        'Last update: t=' + d.timestamp.toFixed(1) + 's';
    };

    evtSource.onerror = function() {
      document.getElementById('status').textContent = '⚠️ Connection lost — retrying …';
    };

    // Minimal ASCII-art chart using canvas 2D
    function renderChart() {
      const canvas = document.getElementById('vital-chart');
      const ctx = canvas.getContext('2d');
      canvas.width = canvas.offsetWidth;
      canvas.height = 160;
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      const all = respVals.concat(hrVals);
      if (all.length === 0) return;
      const minV = Math.min(...all) - 2, maxV = Math.max(...all) + 2;

      function project(val, idx) {
        const x = (idx / (MAX_POINTS - 1)) * canvas.width;
        const y = canvas.height - ((val - minV) / (maxV - minV + 0.01)) * canvas.height;
        return [x, y];
      }

      function drawLine(vals, color) {
        ctx.beginPath(); ctx.strokeStyle = color; ctx.lineWidth = 2;
        vals.forEach((v, i) => {
          const [x, y] = project(v, i + (MAX_POINTS - vals.length));
          i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
        });
        ctx.stroke();
      }

      // Grid lines
      ctx.strokeStyle = '#21262d'; ctx.lineWidth = 1;
      for (let g = 0; g <= 4; g++) {
        const y = (g / 4) * canvas.height;
        ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(canvas.width, y); ctx.stroke();
      }

      drawLine(respVals, '#58a6ff');  // resp: blue
      drawLine(hrVals, '#f0883e');    // HR: orange

      // Legend
      ctx.fillStyle = '#58a6ff'; ctx.fillRect(10, 10, 12, 3);
      ctx.fillStyle = '#c9d1d9'; ctx.font = '12px sans-serif';
      ctx.fillText('Respiration', 26, 18);
      ctx.fillStyle = '#f0883e'; ctx.fillRect(120, 10, 12, 3);
      ctx.fillStyle = '#c9d1d9'; ctx.fillText('Heart Rate', 136, 18);
    }
  </script>
</body>
</html>
"""


def create_app(state: DashboardState) -> Flask:
    """Create and configure the Flask application."""
    app = Flask(__name__)

    @app.route("/")
    def index():
        return render_template_string(_DASHBOARD_HTML)

    @app.route("/stream")
    def stream():
        """Server-Sent Events endpoint for live vital-sign data."""
        return Response(
            state.sse_events(),
            mimetype="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @app.route("/api/latest")
    def api_latest():
        """JSON API: latest vital-sign reading."""
        reading = state.latest()
        if reading is None:
            return jsonify({"status": "no_data"}), 204
        return jsonify(asdict(reading))

    @app.route("/api/history")
    def api_history():
        """JSON API: last N vital-sign readings."""
        return jsonify([asdict(r) for r in state.history()])

    return app


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-time Wi-Fi CSI vital-signs dashboard.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--hardware",
        choices=["esp32", "intel5300", "nexmon", "mock"],
        default="mock",
        help="CSI hardware adapter (ignored if --replay is set).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=5500,
        help="UDP port for ESP32/Nexmon hardware adapters.",
    )
    parser.add_argument(
        "--replay",
        default=None,
        help="Replay a recorded CSI CSV instead of live capture.",
    )
    parser.add_argument(
        "--window",
        type=float,
        default=30.0,
        help="Rolling window size in seconds for vital-sign estimation.",
    )
    parser.add_argument(
        "--step",
        type=float,
        default=2.0,
        help="Estimation step (update interval) in seconds.",
    )
    parser.add_argument(
        "--server-port",
        type=int,
        default=5000,
        help="Port for the Flask web server.",
    )
    parser.add_argument(
        "--resp-low",
        type=float,
        default=8.0,
        help="Minimum normal respiration rate (BPM) before bradypnea alert.",
    )
    parser.add_argument(
        "--resp-high",
        type=float,
        default=30.0,
        help="Maximum normal respiration rate (BPM) before tachypnea alert.",
    )
    parser.add_argument(
        "--hr-low",
        type=float,
        default=40.0,
        help="Minimum normal heart rate (BPM) before bradycardia alert.",
    )
    parser.add_argument(
        "--hr-high",
        type=float,
        default=180.0,
        help="Maximum normal heart rate (BPM) before tachycardia alert.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    alert_config = AlertConfig(
        resp_low_bpm=args.resp_low,
        resp_high_bpm=args.resp_high,
        hr_low_bpm=args.hr_low,
        hr_high_bpm=args.hr_high,
    )

    state = DashboardState()

    # Start background pipeline thread
    worker_thread = threading.Thread(
        target=_pipeline_worker,
        kwargs=dict(
            state=state,
            alert_config=alert_config,
            hardware=args.hardware,
            port=args.port,
            replay_path=args.replay,
            window_s=args.window,
            step_s=args.step,
        ),
        daemon=True,
    )
    worker_thread.start()

    app = create_app(state)
    print(f"\n🌐 Dashboard running at http://localhost:{args.server_port}")
    print("Press Ctrl-C to stop.\n")
    app.run(host="0.0.0.0", port=args.server_port, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
