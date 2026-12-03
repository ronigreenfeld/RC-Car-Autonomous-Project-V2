"""KISS Web UI & Non-Blocking MJPEG Streaming Server (FastAPI).

Single-command launch:
    uvicorn src.app:app --host 0.0.0.0 --port 8000

Architecture (Decoupled Producer-Consumer + Async Disk Writer):
1. Producer: Dedicated daemon threading.Thread running `run_simulation_loop()`
   at exact wall-clock 1.0x speed (hybrid Windows-accurate pacer).
2. Disk Writer: Dedicated background Queue thread for MP4/CSV logging so
   video encoding never stalls the live loop.
3. Consumer: Non-blocking async `/video_feed` StreamingResponse yielding
   `latest_jpeg_frame` with `await asyncio.sleep(0.03)`.
"""

from __future__ import annotations

import asyncio
import csv
import glob
import os
from pathlib import Path
import queue
import shutil
import threading
import time
from typing import AsyncGenerator, Optional

import cv2
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
import numpy as np
from pydantic import BaseModel

from src.simulator import LabTrackEnvironment, RCVehicle, TrackEnvironment, WhiteLabTrackEnvironment
from src.vision_core import LaneController


RUN_DIR = Path("runs/web_run")
DATA_DIR = Path("data")
ALLOWED_ARTIFACTS = {"telemetry.csv", "overlay.mp4", "raw.mp4"}

# Global atomic frame buffer (Producer writes, Consumer reads without locking)
latest_jpeg_frame: Optional[bytes] = None

# Shared state read/written across ASGI endpoints and background thread
_state_lock = threading.Lock()
_stop_event = threading.Event()
_worker_thread: Optional[threading.Thread] = None

_state: dict = {
    "running": False,
    "mode": "simulator",
    "wheel": 50.0,
    "speed": 0.0,
    "laps": 0,
    "off_track": 0,
    "elapsed_s": 0.0,
    "fps": 0.0,
    "frame": 0,
}


def _make_standby_jpeg() -> bytes:
    """Create a clean standby JPEG frame."""
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    img[:, :] = (24, 28, 36)
    cv2.putText(
        img,
        "READY - PRESS START RACE",
        (115, 185),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (0, 230, 140),
        2,
        cv2.LINE_AA,
    )
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])
    return buf.tobytes() if ok else b""


latest_jpeg_frame = _make_standby_jpeg()


def _list_videos() -> list[str]:
    if not DATA_DIR.exists():
        return []
    return sorted(Path(p).name for p in glob.glob(str(DATA_DIR / "*.mp4")))


_cached_videos: list[str] = _list_videos()


class ModeRequest(BaseModel):
    """Payload for switching source mode."""

    mode: str


def _pace_until(target_time: float) -> None:
    """Wait until target_time accurately even with Windows 15.6ms sleep ticks."""
    while True:
        remaining = target_time - time.perf_counter()
        if remaining <= 0.0:
            return
        if remaining > 0.018:
            time.sleep(remaining - 0.016)
        else:
            time.sleep(0)


def _compose_fast_pip(
    fpv_overlay: np.ndarray,
    mini_map: np.ndarray,
    laps: int,
    on_track: bool,
    off_track_events: int = 0,
) -> np.ndarray:
    """Compose a fast 640x360 PiP frame."""
    canvas = fpv_overlay
    mh, mw = mini_map.shape[:2]
    x0, y0 = 640 - mw - 10, 10
    cv2.rectangle(canvas, (x0 - 2, y0 - 2), (x0 + mw + 2, y0 + mh + 2), (255, 255, 255), 1)
    canvas[y0:y0 + mh, x0:x0 + mw] = mini_map
    col = (0, 230, 120) if on_track else (0, 80, 255)
    cv2.putText(
        canvas,
        f"LAPS: {laps} | OFF: {off_track_events}",
        (x0, y0 + mh + 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        col,
        2,
        cv2.LINE_AA,
    )
    return canvas


def _link_or_copy_raw(src: Path, dst: Path) -> None:
    """Create an instant hardlink for raw.mp4, falling back to async copy across drives."""
    try:
        if dst.exists():
            dst.unlink()
        os.link(src, dst)
    except OSError:
        threading.Thread(target=shutil.copy2, args=(src, dst), daemon=True).start()


def _disk_writer_worker(
    q: queue.Queue,
    raw_writer: Optional[cv2.VideoWriter],
    overlay_writer: cv2.VideoWriter,
    csv_path: Path,
) -> None:
    """Background I/O worker so MP4 encoding never stalls the real-time loop."""
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        csv_writer = csv.writer(f)
        csv_writer.writerow(["time", "frame", "wheel", "speed"])
        while True:
            item = q.get()
            if item is None:
                break
            t_val, idx, wheel, speed, raw_f, ov_f = item
            if raw_writer is not None and raw_f is not None:
                raw_writer.write(raw_f)
            overlay_writer.write(ov_f)
            csv_writer.writerow([f"{t_val:.4f}", idx, f"{wheel:.2f}", f"{speed:.2f}"])


def run_simulation_loop() -> None:
    """Background Producer: runs simulator or video at exact 1.0x real-time speed."""
    global latest_jpeg_frame

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    controller = LaneController()

    with _state_lock:
        mode = _state["mode"]

    log_q: queue.Queue = queue.Queue(maxsize=120)

    if mode in ("simulator", "simulator:lab", "simulator:original", "simulator:white"):
        if mode == "simulator:original":
            env: TrackEnvironment = TrackEnvironment()
        elif mode == "simulator:white":
            env = WhiteLabTrackEnvironment()
        else:
            env = LabTrackEnvironment()
        sx, sy, stheta = env.spawn_pose()
        car = RCVehicle(x=sx, y=sy, theta=stheta, v=0.0)
        dt = 0.033
        fps = 1.0 / dt

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        raw_writer = cv2.VideoWriter(
            str(RUN_DIR / "raw.mp4"), fourcc, fps, (env.fpv_width, env.fpv_height)
        )
        overlay_writer = cv2.VideoWriter(
            str(RUN_DIR / "overlay.mp4"), fourcc, fps, (env.fpv_width, env.fpv_height)
        )
        io_thread = threading.Thread(
            target=_disk_writer_worker,
            args=(log_q, raw_writer, overlay_writer, RUN_DIR / "telemetry.csv"),
            daemon=True,
        )
        io_thread.start()

        step = 0
        t_start = time.perf_counter()
        next_tick = t_start
        fps_t0 = t_start
        fps_frames = 0
        measured_fps = 30.0

        while not _stop_event.is_set():
            fpv = env.render_fpv(car.x, car.y, car.theta)
            res = controller.process_frame(fpv, dt=dt, draw_overlay=True)
            car.update(res.wheel, res.speed, dt)
            on_track, laps = env.check_state(car.x, car.y)

            mini = env.render_global_map(car.x, car.y, car.theta, size=128)
            pip = _compose_fast_pip(
                res.overlay_frame, mini, laps, on_track, env.off_track_events
            )

            ok, buf = cv2.imencode(".jpg", pip, [cv2.IMWRITE_JPEG_QUALITY, 70])
            if ok:
                latest_jpeg_frame = buf.tobytes()

            if not log_q.full():
                log_q.put((step * dt, step, res.wheel, res.speed, fpv, pip.copy()))

            next_tick += dt
            _pace_until(next_tick)

            now = time.perf_counter()
            fps_frames += 1
            if now - fps_t0 >= 0.5:
                measured_fps = fps_frames / (now - fps_t0)
                fps_t0 = now
                fps_frames = 0

            with _state_lock:
                _state["wheel"] = round(res.wheel, 1)
                _state["speed"] = round(res.speed, 1)
                _state["laps"] = laps
                _state["off_track"] = env.off_track_events
                _state["elapsed_s"] = round(now - t_start, 1)
                _state["fps"] = round(measured_fps, 1)
                _state["frame"] = step

            step += 1

        try:
            log_q.put(None, timeout=1.0)
        except queue.Full:
            pass
        io_thread.join(timeout=5.0)
        raw_writer.release()
        overlay_writer.release()
    else:
        vid_name = mode.split(":", 1)[1]
        vid_path = DATA_DIR / vid_name
        cap = cv2.VideoCapture(str(vid_path))
        if cap.isOpened():
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            dt = 1.0 / fps

            # Instant hardlink (0ms) or async copy for raw.mp4 so startup never stalls
            _link_or_copy_raw(vid_path, RUN_DIR / "raw.mp4")

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            overlay_writer = cv2.VideoWriter(
                str(RUN_DIR / "overlay.mp4"), fourcc, fps, (640, 360)
            )
            io_thread = threading.Thread(
                target=_disk_writer_worker,
                args=(log_q, None, overlay_writer, RUN_DIR / "telemetry.csv"),
                daemon=True,
            )
            io_thread.start()

            step = 0
            t_start = time.perf_counter()
            next_tick = t_start
            fps_t0 = t_start
            fps_frames = 0
            measured_fps = fps

            while not _stop_event.is_set():
                ok_read, frame = cap.read()
                if not ok_read:
                    break

                # Resize once to 640x360 so vision + overlay + streaming stay < 10ms
                small = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
                res = controller.process_frame(small, dt=dt, draw_overlay=True)
                ok_enc, buf = cv2.imencode(
                    ".jpg", res.overlay_frame, [cv2.IMWRITE_JPEG_QUALITY, 70]
                )
                if ok_enc:
                    latest_jpeg_frame = buf.tobytes()

                if not log_q.full():
                    log_q.put((step * dt, step, res.wheel, res.speed, None, res.overlay_frame))

                next_tick += dt
                _pace_until(next_tick)

                now = time.perf_counter()
                fps_frames += 1
                if now - fps_t0 >= 0.5:
                    measured_fps = fps_frames / (now - fps_t0)
                    fps_t0 = now
                    fps_frames = 0

                with _state_lock:
                    _state["wheel"] = round(res.wheel, 1)
                    _state["speed"] = round(res.speed, 1)
                    _state["laps"] = 0
                    _state["elapsed_s"] = round(now - t_start, 1)
                    _state["fps"] = round(measured_fps, 1)
                    _state["frame"] = step

                step += 1

            cap.release()
            try:
                log_q.put(None, timeout=1.0)
            except queue.Full:
                pass
            io_thread.join(timeout=5.0)
            overlay_writer.release()

    with _state_lock:
        _state["running"] = False


app = FastAPI(title="Autonomous RC Control — KISS Dashboard", version="1.2.0")


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0" />
  <title>Autonomous RC Control</title>
  <style>
    :root {
      --bg: #0f131a;
      --card: #181e29;
      --border: #263042;
      --text: #eef2f7;
      --muted: #8b98ad;
      --accent: #10b981;
      --danger: #ef4444;
      --primary: #3b82f6;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      padding: 12px;
      max-width: 920px;
      margin: 0 auto;
    }
    header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 12px;
    }
    h1 { font-size: 1.15rem; font-weight: 600; letter-spacing: 0.2px; }
    .badge {
      font-size: 0.78rem;
      padding: 4px 10px;
      border-radius: 999px;
      background: #1f2937;
      color: var(--muted);
      border: 1px solid var(--border);
    }
    .badge.live { background: rgba(16,185,129,0.16); color: var(--accent); border-color: var(--accent); }
    .tabs { display: flex; gap: 8px; margin-bottom: 12px; }
    .tab-btn {
      flex: 1;
      padding: 10px;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: var(--card);
      color: var(--muted);
      font-weight: 600;
      cursor: pointer;
    }
    .tab-btn.active { background: var(--primary); color: #fff; border-color: var(--primary); }
    .panel { display: none; }
    .panel.active { display: block; }
    .video-box {
      background: #000;
      border: 1px solid var(--border);
      border-radius: 12px;
      overflow: hidden;
      aspect-ratio: 16 / 9;
      margin-bottom: 12px;
    }
    .video-box img { width: 100%; height: 100%; object-fit: contain; display: block; }
    .telemetry {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 8px;
      margin-bottom: 12px;
    }
    .stat {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 8px;
      text-align: center;
    }
    .stat .label { font-size: 0.72rem; color: var(--muted); text-transform: uppercase; }
    .stat .val { font-size: 1.15rem; font-weight: 700; margin-top: 2px; }
    .controls {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 12px;
      display: flex;
      flex-direction: column;
      gap: 10px;
    }
    select {
      width: 100%;
      padding: 12px;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: var(--bg);
      color: var(--text);
      font-size: 0.95rem;
    }
    .btn-row { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
    .btn {
      padding: 15px 12px;
      border: none;
      border-radius: 10px;
      font-size: 1rem;
      font-weight: 700;
      cursor: pointer;
      color: #fff;
      touch-action: manipulation;
    }
    .btn-start { background: var(--accent); }
    .btn-stop { background: var(--danger); }
    .btn:disabled { opacity: 0.45; cursor: not-allowed; }
    .dl-list { display: flex; flex-direction: column; gap: 10px; }
    .dl-card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 14px;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .dl-link {
      padding: 9px 14px;
      border-radius: 8px;
      background: var(--primary);
      color: #fff;
      text-decoration: none;
      font-weight: 600;
      font-size: 0.9rem;
    }
    .dl-link.disabled { background: #263042; color: var(--muted); pointer-events: none; }
  </style>
</head>
<body>
  <header>
    <h1>Autonomous RC Control</h1>
    <span id="statusBadge" class="badge">STANDBY</span>
  </header>

  <div class="tabs">
    <button class="tab-btn active" onclick="showTab('live', this)">Live Control</button>
    <button class="tab-btn" onclick="showTab('logs', this)">Logs &amp; Downloads</button>
  </div>

  <div id="tab-live" class="panel active">
    <div class="video-box">
      <img src="/video_feed" alt="Live FPV Overlay Stream" />
    </div>

    <div class="telemetry">
      <div class="stat"><div class="label">Wheel</div><div id="vWheel" class="val">50%</div></div>
      <div class="stat"><div class="label">Speed</div><div id="vSpeed" class="val">0%</div></div>
      <div class="stat"><div class="label">Laps</div><div id="vLaps" class="val">0</div></div>
      <div class="stat"><div class="label">Off-Track</div><div id="vOffTrack" class="val">0</div></div>
      <div class="stat"><div class="label">Time</div><div id="vTime" class="val">0.0s</div></div>
    </div>

    <div class="controls">
      <select id="modeSelect" onchange="changeMode()"></select>
      <div class="btn-row">
        <button id="btnStart" class="btn btn-start" onclick="startRace()">Start Race</button>
        <button id="btnStop" class="btn btn-stop" onclick="stopRace()">Stop Race</button>
      </div>
    </div>
  </div>

  <div id="tab-logs" class="panel">
    <div class="dl-list">
      <div class="dl-card">
        <div><strong>telemetry.csv</strong><br><small style="color:var(--muted)">&lt;time, frame, wheel, speed&gt;</small></div>
        <a id="dlCsv" class="dl-link disabled" href="/download/telemetry.csv">Download</a>
      </div>
      <div class="dl-card">
        <div><strong>overlay.mp4</strong><br><small style="color:var(--muted)">Processed FPV + HUD Video</small></div>
        <a id="dlOverlay" class="dl-link disabled" href="/download/overlay.mp4">Download</a>
      </div>
      <div class="dl-card">
        <div><strong>raw.mp4</strong><br><small style="color:var(--muted)">Original FPV Feed</small></div>
        <a id="dlRaw" class="dl-link disabled" href="/download/raw.mp4">Download</a>
      </div>
    </div>
  </div>

  <script>
    function showTab(name, btn) {
      document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.getElementById('tab-' + name).classList.add('active');
      btn.classList.add('active');
    }

    async function changeMode() {
      const mode = document.getElementById('modeSelect').value;
      await fetch('/api/mode', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mode })
      });
    }

    async function startRace() {
      await fetch('/api/start', { method: 'POST' });
      refreshStatus();
    }

    async function stopRace() {
      await fetch('/api/stop', { method: 'POST' });
      refreshStatus();
    }

    function syncModes(videos, currentMode) {
      const sel = document.getElementById('modeSelect');
        const expected = ['simulator', 'simulator:original', 'simulator:white', ...videos.map(v => 'video:' + v)];
        const existing = Array.from(sel.options).map(o => o.value);
        if (JSON.stringify(expected) !== JSON.stringify(existing)) {
          sel.innerHTML = '';
          const simLabOpt = document.createElement('option');
          simLabOpt.value = 'simulator';
          simLabOpt.textContent = 'Mode: FPV Simulator (Lab Mat)';
          sel.appendChild(simLabOpt);
          const simOrigOpt = document.createElement('option');
          simOrigOpt.value = 'simulator:original';
          simOrigOpt.textContent = 'Mode: FPV Simulator (Original Track)';
          sel.appendChild(simOrigOpt);
          const simWhiteOpt = document.createElement('option');
          simWhiteOpt.value = 'simulator:white';
          simWhiteOpt.textContent = 'Mode: FPV Simulator (Track 3 - White/Black)';
          sel.appendChild(simWhiteOpt);
        videos.forEach(v => {
          const opt = document.createElement('option');
          opt.value = 'video:' + v;
          opt.textContent = 'Mode: Recorded Video (' + v + ')';
          sel.appendChild(opt);
        });
      }
      sel.value = currentMode;
    }

    async function refreshStatus() {
      try {
        const res = await fetch('/api/status');
        const data = await res.json();
        document.getElementById('vWheel').textContent = data.wheel + '%';
        document.getElementById('vSpeed').textContent = data.speed + '%';
        document.getElementById('vLaps').textContent = data.laps;
        document.getElementById('vOffTrack').textContent = data.off_track ?? 0;
        document.getElementById('vTime').textContent = data.elapsed_s.toFixed(1) + 's';

        const badge = document.getElementById('statusBadge');
        badge.textContent = data.running ? ('LIVE ' + data.fps.toFixed(0) + ' FPS') : 'STANDBY';
        badge.className = data.running ? 'badge live' : 'badge';

        document.getElementById('btnStart').disabled = data.running;
        document.getElementById('btnStop').disabled = !data.running;
        syncModes(data.available_videos || [], data.mode);

        const art = data.artifacts || {};
        document.getElementById('dlCsv').classList.toggle('disabled', !art['telemetry.csv']);
        document.getElementById('dlOverlay').classList.toggle('disabled', !art['overlay.mp4']);
        document.getElementById('dlRaw').classList.toggle('disabled', !art['raw.mp4']);
      } catch (_) {}
    }

    refreshStatus();
    setInterval(refreshStatus, 250);
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    """Serve the minimalist smartphone-friendly KISS dashboard."""
    return HTMLResponse(DASHBOARD_HTML)


@app.get("/video_feed")
async def video_feed() -> StreamingResponse:
    """Non-blocking MJPEG consumer reading global `latest_jpeg_frame`."""
    async def frame_generator() -> AsyncGenerator[bytes, None]:
        while True:
            frame_bytes = latest_jpeg_frame
            if frame_bytes:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
                )
            await asyncio.sleep(0.03)

    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/api/status")
async def api_status() -> dict:
    """Return live telemetry, run state, and artifact readiness."""
    with _state_lock:
        snapshot = dict(_state)
    snapshot["available_videos"] = _cached_videos
    snapshot["artifacts"] = {
        name: (RUN_DIR / name).exists() and not snapshot["running"]
        for name in ALLOWED_ARTIFACTS
    }
    return snapshot


@app.post("/api/mode")
async def api_set_mode(req: ModeRequest) -> dict:
    """Switch between Simulator Mode and Recorded Video Mode."""
    global _cached_videos
    _cached_videos = _list_videos()
    if req.mode not in ("simulator", "simulator:lab", "simulator:original", "simulator:white"):
        if not req.mode.startswith("video:"):
            raise HTTPException(status_code=400, detail="Invalid mode")
        vid_name = req.mode.split(":", 1)[1]
        if not (DATA_DIR / vid_name).exists():
            raise HTTPException(status_code=400, detail=f"Video not found: {vid_name}")

    await api_stop()
    with _state_lock:
        _state["mode"] = req.mode
    return {"ok": True, "mode": req.mode}


@app.post("/api/start")
async def api_start() -> dict:
    """Start the background Producer thread."""
    global _worker_thread
    with _state_lock:
        if _state["running"]:
            return {"ok": True, "running": True}
        _stop_event.clear()
        _state["running"] = True
        _state["laps"] = 0
        _state["off_track"] = 0
        _state["elapsed_s"] = 0.0
        _state["frame"] = 0
        _state["wheel"] = 50.0
        _state["speed"] = 0.0
        _worker_thread = threading.Thread(target=run_simulation_loop, daemon=True)
        _worker_thread.start()
    return {"ok": True, "running": True}


@app.post("/api/stop")
async def api_stop() -> dict:
    """Stop the background Producer thread and finalize output files."""
    global _worker_thread
    _stop_event.set()
    if _worker_thread is not None and _worker_thread.is_alive():
        await asyncio.to_thread(_worker_thread.join, 3.0)
    with _state_lock:
        _state["running"] = False
        _worker_thread = None
    return {"ok": True, "running": False}


@app.get("/download/{filename}")
async def download_artifact(filename: str) -> FileResponse:
    """Download telemetry.csv, overlay.mp4, or raw.mp4 from the latest run."""
    if filename not in ALLOWED_ARTIFACTS:
        raise HTTPException(status_code=404, detail="Unknown artifact")
    path = RUN_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="Artifact not generated yet")
    return FileResponse(path=str(path), filename=filename)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.app:app", host="0.0.0.0", port=8000, reload=False)
