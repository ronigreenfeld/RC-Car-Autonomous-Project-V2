"""KISS Web UI & Non-Blocking MJPEG Streaming Server (FastAPI).

Single-command launch:
    python -m src.app
    # or: uvicorn src.app:app --host 0.0.0.0 --port 8000

Architecture (Decoupled Producer-Consumer + Async Disk Writer):
1. Producer: Dedicated daemon threading.Thread running `run_simulation_loop()`
   for Simulator (5 tracks: 3 legacy + 2 realistic), Recorded Video, or Live WiFi
   FPV RC Car (Manual with Watchdog + optional Real-Time Vision Overlay, or
   Autonomous with adjustable Speed Cap, default 16%, max 40%).
2. Disk Writer: Dedicated background Queue thread for MP4/CSV logging so
   video encoding never stalls the live loop.
3. Consumer: Event-driven async `/video_feed` StreamingResponse waking on
   `_jpeg_cond` (`_wait_next_jpeg`) for minimal streaming latency.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import csv
import glob
import io
import math
from pathlib import Path
import queue
import re
import shutil
import sys
import threading
import time
from typing import AsyncGenerator, Optional
import zipfile

import cv2
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
import numpy as np
from pydantic import BaseModel

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parent.parent)
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

from src.hardware import (
    CalibrationProfile,
    CarController,
    VideoStream,
    format_calibration_summary,
    load_calibration,
)
from src.hardware.car_control import throttle_pct_to_raw
from src.realistic_sim import (
    LatencyQueue,
    RealisticTrackEnvironment,
    RealisticVehicle,
    RealisticVehicleConfig,
)
from src.overhead_drive.authority import ControlOwner, get_control_authority, get_shared_car_registry
from src.overhead_drive.router import overhead_drive_router
from src.overhead_drive.service import get_overhead_drive_service, shutdown_overhead_drive
from src.referee.router import referee_router, shutdown_referee
from src.simulator import LabTrackEnvironment, RCVehicle, TrackEnvironment, WhiteLabTrackEnvironment
from src.vision_core import LaneController, VisionConfig

RUN_DIR = Path("runs/web_run")
DATA_DIR = Path("data")
ALLOWED_ARTIFACTS = {"telemetry.csv", "overlay.mp4", "raw.mp4", "snapshot.jpg"}
VALID_STATIC_MODES = {
    "simulator",
    "simulator:lab",
    "simulator:original",
    "simulator:white",
    "simulator:pink_realistic",
    "simulator:white_realistic",
    "live:manual",
    "live:auto",
}
LIVE_SPEED_CAP = 17.0
LIVE_CORNER_FLOOR = 14.8
LIVE_CORNER_FLOOR_MIN = 14.0
LIVE_CORNER_FLOOR_MAX = 16.0
LIVE_SPEED_CAP_MIN = 5.0
LIVE_SPEED_CAP_MAX = 40.0
PRE_CORNER_COAST_HIGH_PCT = 16.5
PRE_CORNER_COAST_LOOKBACK_FRAMES = 3
PRE_CORNER_COAST_PULSE_FRAMES = 0  # Disabled by default (0% PWM drops cause RC gear stiction stalls)
MANUAL_SPEED_DEFAULT = 40.0
MANUAL_SPEED_MIN = 10.0
MANUAL_SPEED_MAX = 100.0
MANUAL_WATCHDOG_S = 0.35
LIVE_STALE_FRAME_MS = 150.0
LIVE_FRAME_TIMEOUT_S = 0.50
LIVE_TRACK_LOST_STOP_S = 0.35

# Global latest JPEG frame (Consumer waits on _jpeg_cond for zero-poll streaming)
latest_jpeg_frame: Optional[bytes] = None
_jpeg_cond = threading.Condition()
_latest_jpeg_seq: int = 0


def _publish_jpeg(data: bytes) -> None:
    """Publish a newly encoded JPEG frame and immediately wake waiting MJPEG clients."""
    global latest_jpeg_frame, _latest_jpeg_seq
    with _jpeg_cond:
        latest_jpeg_frame = data
        _latest_jpeg_seq += 1
        _jpeg_cond.notify_all()


def _wait_next_jpeg(last_seq: int, timeout_s: float = 0.25) -> tuple[int, Optional[bytes]]:
    """Block until a JPEG newer than `last_seq` is published or `timeout_s` elapses."""
    with _jpeg_cond:
        if _latest_jpeg_seq != last_seq and latest_jpeg_frame is not None:
            return _latest_jpeg_seq, latest_jpeg_frame
        _jpeg_cond.wait_for(lambda: _latest_jpeg_seq != last_seq, timeout=timeout_s)
        if _latest_jpeg_seq != last_seq and latest_jpeg_frame is not None:
            return _latest_jpeg_seq, latest_jpeg_frame
        return last_seq, None

# Thread synchronization & run state
_state_lock = threading.Lock()
_manual_dispatch_lock = threading.Lock()
_stop_event = threading.Event()
_worker_thread: Optional[threading.Thread] = None
_raw_copy_thread: Optional[threading.Thread] = None
_active_car: Optional[CarController] = None
_active_calibration: CalibrationProfile = load_calibration(enabled=True)
print(format_calibration_summary(_active_calibration), flush=True)
_live_vcfg_boot = VisionConfig.for_live_camera(calibration=_active_calibration)
print(
    f"[LiveVision] wheelbase={_live_vcfg_boot.wheelbase_m:.3f}m | "
    f"blind_spot={_live_vcfg_boot.camera_blind_spot_m:.4f}m | "
    f"y_bot={_live_vcfg_boot.ipm_bot_y_ratio:.2f} | "
    f"bev={_live_vcfg_boot.bev_width}x{_live_vcfg_boot.bev_height} (k={_live_vcfg_boot.bev_width / 320.0:.2f}) | "
    f"steer_gain={_live_vcfg_boot.steer_gain:.2f} | "
    f"alpha={_live_vcfg_boot.progressive_steer_alpha:.1f} | "
    f"border_hold_cap={_live_vcfg_boot.wall_hold_border_max_frames}f (walls>={_live_vcfg_boot.wall_hold_min_walls_px}) | "
    f"live_corner_floor={_active_calibration.live_corner_floor:.1f}%",
    flush=True,
)

_manual_throttle: float = 0.0
_manual_steering: float = 50.0
_manual_cmd_ts: float = 0.0
_last_dispatched_manual: tuple[float, float] = (0.0, 50.0)

_state: dict = {
    "running": False,
    "paused": False,
    "mode": "simulator",
    "wheel": 50.0,
    "speed": 0.0,
    "algo_speed": 0.0,
    "laps": 0,
    "off_track": 0,
    "elapsed_s": 0.0,
    "fps": 0.0,
    "ctrl_fps": 0.0,
    "stream_fps": 0.0,
    "dt_ms": 0.0,
    "frame": 0,
    "show_overlay": True,
    "record_live": True,
    "speed_cap": LIVE_SPEED_CAP,
    "corner_floor": float(
        np.clip(_active_calibration.live_corner_floor, LIVE_CORNER_FLOOR_MIN, LIVE_CORNER_FLOOR_MAX)
    ),
    "manual_speed": MANUAL_SPEED_DEFAULT,
    "sim_direction": "cw",
    "sim_speed_mult": 1.0,
    "rtsp_status": "",
    "rtsp_transport": "",
    "rtsp_last_error": "",
}


def _make_standby_jpeg(text: str = "READY - PRESS START") -> bytes:
    """Create a clean standby JPEG frame."""
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    img[:, :] = (24, 28, 36)
    cv2.putText(
        img,
        text,
        (145, 188),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (180, 210, 240),
        2,
        cv2.LINE_AA,
    )
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])
    return buf.tobytes() if ok else b""


_publish_jpeg(_make_standby_jpeg())


def _list_videos() -> list[str]:
    """List available .mp4 files in data/."""
    if not DATA_DIR.exists():
        return []
    return sorted(Path(p).name for p in glob.glob(str(DATA_DIR / "*.mp4")))


_cached_videos: list[str] = _list_videos()


class ModeRequest(BaseModel):
    mode: str


class OptionsRequest(BaseModel):
    show_overlay: Optional[bool] = None
    record_live: Optional[bool] = None
    speed_cap: Optional[float] = None
    corner_floor: Optional[float] = None
    manual_speed: Optional[float] = None
    sim_direction: Optional[str] = None
    sim_speed_mult: Optional[float] = None


class PreCornerCoastBrake:
    """Brief 0% PWM coast pulse when braking from a high-speed straight (>=16.5%) into a corner.

    Prevents high-momentum turn-entry overshoot under ~200 ms RTSP latency without ever
    firing during normal cornering, Wall-Hold, or slow (<16.5%) driving.
    """

    def __init__(
        self,
        high_speed_thresh_pct: float = PRE_CORNER_COAST_HIGH_PCT,
        lookback_frames: int = PRE_CORNER_COAST_LOOKBACK_FRAMES,
        pulse_frames: int = PRE_CORNER_COAST_PULSE_FRAMES,
    ) -> None:
        self.high_speed_thresh_pct = float(high_speed_thresh_pct)
        self.lookback_frames = max(1, int(lookback_frames))
        self.pulse_frames = max(0, int(pulse_frames))
        self._recent_high_countdown: int = 0
        self._pulse_remaining: int = 0

    def reset(self) -> None:
        self._recent_high_countdown = 0
        self._pulse_remaining = 0

    def apply(
        self,
        raw_cmd_speed: float,
        *,
        corner_floor: float,
        algo_speed: float,
        min_algo_speed: float,
        track_lost: bool,
        in_wall_hold: bool,
    ) -> tuple[float, bool]:
        """Return `(final_cmd_speed, is_coasting)` for the current control frame."""
        if self.pulse_frames <= 0 or track_lost or in_wall_hold:
            self._pulse_remaining = 0
            self._recent_high_countdown = 0
            return float(raw_cmd_speed), False

        is_braking_to_floor = (
            algo_speed <= (min_algo_speed + 0.5)
            and raw_cmd_speed <= (corner_floor + 0.15)
        )

        # If a coast pulse is already active, continue unless the straight resumes
        if self._pulse_remaining > 0:
            if not is_braking_to_floor and raw_cmd_speed > (corner_floor + 0.3):
                self._pulse_remaining = 0
            else:
                self._pulse_remaining -= 1
                return 0.0, True

        # Trigger a fresh coast pulse on transition from >=16.5% straight burst -> corner floor
        if is_braking_to_floor and self._recent_high_countdown > 0:
            self._recent_high_countdown = 0
            self._pulse_remaining = self.pulse_frames - 1
            return 0.0, True

        # Update recent high-speed window
        if raw_cmd_speed >= self.high_speed_thresh_pct:
            self._recent_high_countdown = self.lookback_frames
        elif self._recent_high_countdown > 0:
            self._recent_high_countdown -= 1

        return float(raw_cmd_speed), False


class ManualCmdRequest(BaseModel):
    throttle: float
    steering: float


def _pace_until(target_time: float) -> None:
    """Windows-accurate hybrid sleep so 1.0x pacing stays locked to 30 FPS."""
    while True:
        remaining = target_time - time.perf_counter()
        if remaining <= 0.0:
            break
        if remaining > 0.015:
            time.sleep(0.005)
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


def _wait_raw_copy(timeout_s: float = 5.0) -> None:
    """Wait for any in-flight background raw.mp4 copy thread to finish."""
    global _raw_copy_thread
    with _state_lock:
        thread = _raw_copy_thread
    if thread is None:
        return
    if thread.is_alive():
        thread.join(timeout=timeout_s)
    with _state_lock:
        if _raw_copy_thread is thread and not thread.is_alive():
            _raw_copy_thread = None


def _copy_raw_async(src: Path, dst: Path) -> threading.Thread:
    """Copy source video to raw.mp4 in a tracked background thread so playback never stalls."""
    global _raw_copy_thread
    _wait_raw_copy(timeout_s=5.0)

    def _worker() -> None:
        try:
            shutil.copy2(src, dst)
        except OSError:
            pass

    thread = threading.Thread(target=_worker, daemon=True)
    with _state_lock:
        _raw_copy_thread = thread
    thread.start()
    return thread


def _disk_writer_worker(
    q: queue.Queue,
    raw_writer: Optional[cv2.VideoWriter],
    overlay_writer: cv2.VideoWriter,
    csv_path: Path,
) -> None:
    """Background I/O worker so MP4 encoding never stalls the real-time loop."""
    try:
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
    finally:
        if raw_writer is not None:
            raw_writer.release()
        if overlay_writer is not None:
            overlay_writer.release()


def _stop_io_worker(
    log_q: queue.Queue,
    io_thread: Optional[threading.Thread],
    raw_writer: Optional[cv2.VideoWriter],
    overlay_writer: Optional[cv2.VideoWriter],
) -> None:
    """Safely flush and close background video/CSV writers without deadlocking."""
    if io_thread is not None:
        try:
            log_q.put(None, timeout=1.0)
        except queue.Full:
            try:
                log_q.get_nowait()
            except queue.Empty:
                pass
            try:
                log_q.put_nowait(None)
            except queue.Full:
                pass
        io_thread.join(timeout=5.0)
    else:
        if raw_writer is not None:
            raw_writer.release()
        if overlay_writer is not None:
            overlay_writer.release()


class _ActiveCarGuard:
    """Bind/unbind _active_car inside the CarController context so it clears before car.stop()."""

    def __init__(self, car: CarController) -> None:
        self._car = car

    def __enter__(self) -> None:
        global _active_car
        with _manual_dispatch_lock:
            with _state_lock:
                _active_car = self._car
        get_shared_car_registry().register_external(self._car, owner_tag="live_control")

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        global _active_car
        get_shared_car_registry().unregister_external(self._car)
        with _manual_dispatch_lock:
            with _state_lock:
                if _active_car is self._car:
                    _active_car = None


def _run_live_car_loop(
    mode: str,
    controller: LaneController,
    calibration: Optional[CalibrationProfile] = None,
) -> None:
    """Live WiFi FPV RC car loop for both Manual (with Watchdog) and Autonomous modes."""
    global _active_car, _last_dispatched_manual
    cal = calibration or load_calibration(enabled=True)
    corner_floor = cal.live_corner_floor

    with _state_lock:
        record_live = bool(_state["record_live"])
        _state["rtsp_status"] = "CONNECTING"

    _publish_jpeg(_make_standby_jpeg("CONNECTING TO CAR WIFI..."))

    log_q: queue.Queue = queue.Queue(maxsize=120)
    raw_writer: Optional[cv2.VideoWriter] = None
    overlay_writer: Optional[cv2.VideoWriter] = None
    io_thread: Optional[threading.Thread] = None
    had_error = False

    if record_live:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        raw_writer = cv2.VideoWriter(str(RUN_DIR / "raw.mp4"), fourcc, 25.0, (640, 360))
        overlay_writer = cv2.VideoWriter(str(RUN_DIR / "overlay.mp4"), fourcc, 25.0, (640, 360))
        io_thread = threading.Thread(
            target=_disk_writer_worker,
            args=(log_q, raw_writer, overlay_writer, RUN_DIR / "telemetry.csv"),
            daemon=True,
        )
        io_thread.start()

    try:
        with CarController(config=cal.to_car_config()) as car, _ActiveCarGuard(car), VideoStream(width=640, height=360) as stream:
            car.clear_estop()
            last_id = 0
            step = 0
            t_start = time.perf_counter()
            last_frame_t = t_start
            fps_t0 = t_start
            fps_frames = 0
            coast_brake = PreCornerCoastBrake()
            measured_fps = 0.0
            track_lost_since: Optional[float] = None

            while not _stop_event.is_set():
                now = time.perf_counter()
                # Serialize manual watchdog stop with _apply_manual_command to prevent
                # out-of-order UDP delivery leaving the car moving after timeout.
                with _manual_dispatch_lock:
                    watchdog_stop = False
                    with _state_lock:
                        show_overlay = bool(_state["show_overlay"])
                        m_throttle = _manual_throttle
                        m_steering = _manual_steering
                        m_ts = _manual_cmd_ts
                        if mode == "live:manual" and (now - m_ts) > MANUAL_WATCHDOG_S:
                            m_throttle = 0.0
                            m_steering = 50.0
                            if (
                                _last_dispatched_manual != (0.0, 50.0)
                                or car.get_state().throttle_pct != 0.0
                            ):
                                _last_dispatched_manual = (0.0, 50.0)
                                watchdog_stop = True

                    # Only dispatch on watchdog timeout transition; key changes dispatch
                    # immediately in _apply_manual_command (avoids 200Hz UDP flood)
                    if watchdog_stop:
                        car.drive(throttle_pct=0.0, steering_pct=50.0)

                pkt = stream.wait_for_next_packet(last_id, timeout_s=0.05)
                now = time.perf_counter()
                if pkt is None:
                    if mode == "live:auto" and step > 0 and (now - last_frame_t) > LIVE_FRAME_TIMEOUT_S:
                        car.drive(0.0, 50.0)
                        st = stream.get_stats()
                        with _state_lock:
                            _state["wheel"] = 50.0
                            _state["speed"] = 0.0
                            _state["fps"] = 0.0
                            _state["ctrl_fps"] = 0.0
                            _state["stream_fps"] = round(st.fps, 1)
                            _state["dt_ms"] = round((now - last_frame_t) * 1000.0, 1)
                            _state["rtsp_status"] = "TIMEOUT - STOPPED"
                            _state["rtsp_transport"] = st.transport
                            _state["rtsp_last_error"] = st.last_error
                    continue

                last_id = pkt.frame_id
                if mode == "live:auto" and pkt.age_ms > LIVE_STALE_FRAME_MS:
                    if (now - last_frame_t) > LIVE_FRAME_TIMEOUT_S:
                        car.drive(0.0, 50.0)
                        st = stream.get_stats()
                        with _state_lock:
                            _state["wheel"] = 50.0
                            _state["speed"] = 0.0
                            _state["fps"] = 0.0
                            _state["ctrl_fps"] = 0.0
                            _state["stream_fps"] = round(st.fps, 1)
                            _state["dt_ms"] = round((now - last_frame_t) * 1000.0, 1)
                            _state["rtsp_status"] = f"STALE ({pkt.age_ms:.0f}ms)"
                            _state["rtsp_transport"] = st.transport
                            _state["rtsp_last_error"] = st.last_error
                    continue

                raw_dt_s = max(0.0, now - last_frame_t)
                raw_dt_ms = (raw_dt_s * 1000.0) if step > 0 else 40.0
                dt = max(0.01, min(0.15, raw_dt_s))
                last_frame_t = now
                raw_frame = pkt.frame

                if mode == "live:auto":
                    with _state_lock:
                        speed_cap = float(_state["speed_cap"])
                        corner_floor = float(_state["corner_floor"])
                    # Critical path: run pure vision+control WITHOUT overlay, then actuate immediately
                    res = controller.process_frame(raw_frame, dt=dt, draw_overlay=False)
                    in_wall_hold = bool(getattr(controller, "_wall_fallback_hold_frames", 0) > 0)
                    is_coasting = False
                    if res.track_lost:
                        if track_lost_since is None:
                            track_lost_since = now
                        coast_brake.reset()
                        if res.speed <= 0.0 or (now - track_lost_since) >= LIVE_TRACK_LOST_STOP_S:
                            cmd_speed = 0.0
                            cmd_wheel = 50.0
                        else:
                            cmd_speed = min(speed_cap, corner_floor)
                            cmd_wheel = res.wheel
                    else:
                        track_lost_since = None
                        # Clean corner braking: calibrated corner floor in hairpins (never stalling)
                        # ramping smoothly up to speed_cap on straights.
                        min_turn_speed = min(speed_cap, corner_floor)
                        lo_s = controller.cfg.min_speed
                        hi_s = max(lo_s + 1.0, controller.cfg.max_speed)
                        speed_norm = float(np.clip((res.speed - lo_s) / (hi_s - lo_s), 0.0, 1.0))
                        raw_cmd_speed = min_turn_speed + speed_norm * (speed_cap - min_turn_speed)
                        cmd_speed, is_coasting = coast_brake.apply(
                            raw_cmd_speed,
                            corner_floor=min_turn_speed,
                            algo_speed=res.speed,
                            min_algo_speed=lo_s,
                            track_lost=False,
                            in_wall_hold=in_wall_hold,
                        )
                        cmd_wheel = res.wheel
                    algo_speed = 0.0 if (res.track_lost and cmd_speed == 0.0) else res.speed
                    car.drive(throttle_pct=cmd_speed, steering_pct=cmd_wheel)
                    # Render visual overlay AFTER UDP command is already on the wire
                    vis_frame = (
                        controller.render_last_overlay(raw_frame)
                        if show_overlay
                        else raw_frame.copy()
                    )
                    coast_tag = " (COAST)" if is_coasting else ""
                    label_auto = (
                        f"LIVE AUTO | TRACK LOST - STOPPED"
                        if (res.track_lost and cmd_speed == 0.0)
                        else f"LIVE AUTO | CAP {int(round(speed_cap))}% | FLR {corner_floor:.1f}% | OUT {cmd_speed:.1f}%{coast_tag}"
                    )
                    cv2.putText(
                        vis_frame,
                        label_auto,
                        (12, 52),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 80, 255) if (res.track_lost and cmd_speed == 0.0) else (0, 220, 255),
                        2,
                        cv2.LINE_AA,
                    )
                else:
                    cmd_speed = m_throttle
                    cmd_wheel = m_steering
                    algo_speed = cmd_speed
                    if show_overlay:
                        res = controller.process_frame(raw_frame, dt=dt, draw_overlay=True)
                        vis_frame = res.overlay_frame
                    else:
                        vis_frame = raw_frame.copy()
                    cv2.putText(
                        vis_frame,
                        f"LIVE MANUAL | THR {cmd_speed:+.0f}% | STR {cmd_wheel:.0f}%",
                        (12, 52),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (100, 255, 160),
                        2,
                        cv2.LINE_AA,
                    )

                ok_enc, buf = cv2.imencode(".jpg", vis_frame, [cv2.IMWRITE_JPEG_QUALITY, 68])
                if ok_enc:
                    _publish_jpeg(buf.tobytes())

                if record_live and not log_q.full():
                    log_q.put((now - t_start, step, cmd_wheel, cmd_speed, raw_frame, vis_frame.copy()))

                fps_frames += 1
                if now - fps_t0 >= 0.5:
                    measured_fps = fps_frames / (now - fps_t0)
                    fps_t0 = now
                    fps_frames = 0

                st = stream.get_stats()
                ctrl_fps_val = round(measured_fps, 1)
                stream_fps_val = round(st.fps, 1)
                with _state_lock:
                    _state["wheel"] = round(cmd_wheel, 1)
                    _state["speed"] = round(cmd_speed, 1)
                    _state["algo_speed"] = round(algo_speed, 1)
                    _state["elapsed_s"] = round(now - t_start, 1)
                    _state["fps"] = ctrl_fps_val
                    _state["ctrl_fps"] = ctrl_fps_val
                    _state["stream_fps"] = stream_fps_val
                    _state["dt_ms"] = round(raw_dt_ms, 1)
                    _state["frame"] = step
                    _state["rtsp_status"] = f"LIVE ({pkt.age_ms:.0f}ms)"
                    _state["rtsp_transport"] = st.transport
                    _state["rtsp_last_error"] = st.last_error

                step += 1
    except Exception as exc:
        had_error = True
        _publish_jpeg(_make_standby_jpeg("CAR CONNECTION ERROR"))
        with _state_lock:
            _state["rtsp_status"] = f"ERROR: {type(exc).__name__}"
    finally:
        with _state_lock:
            _active_car = None
            if not had_error:
                _state["rtsp_status"] = ""
        _stop_io_worker(log_q, io_thread, raw_writer, overlay_writer)


def run_simulation_loop() -> None:
    """Background Producer: runs simulator, recorded video, or live WiFi FPV car."""
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    with _state_lock:
        mode = _state["mode"]

    # Use A4-calibrated live-camera IPM for real car / realistic sim / recorded videos; keep sim IPM for legacy sims
    is_realistic_sim = mode in ("simulator:pink_realistic", "simulator:white_realistic")
    if mode.startswith("simulator") and not is_realistic_sim:
        controller = LaneController()
    elif mode in ("live:manual", "live:auto"):
        global _active_calibration
        _active_calibration = load_calibration(enabled=True)
        print(format_calibration_summary(_active_calibration), flush=True)
        controller = LaneController(VisionConfig.for_live_camera(calibration=_active_calibration))
        _run_live_car_loop(mode, controller, _active_calibration)
        with _state_lock:
            _state["running"] = False
            _state["paused"] = False
        return
    else:
        controller = LaneController(VisionConfig.for_live_camera(use_calibration=False))

    log_q: queue.Queue = queue.Queue(maxsize=120)

    try:
        if mode in (
            "simulator",
            "simulator:lab",
            "simulator:original",
            "simulator:white",
            "simulator:pink_realistic",
            "simulator:white_realistic",
        ):
            with _state_lock:
                sim_dir = str(_state.get("sim_direction", "cw"))
                speed_cap_sim = float(_state.get("speed_cap", LIVE_SPEED_CAP))

            cmd_queue: Optional[LatencyQueue[tuple[float, float]]] = None
            track_lost_since_sim: Optional[float] = None
            if is_realistic_sim:
                r_theme = "pink_realistic" if mode == "simulator:pink_realistic" else "white_realistic"
                vcfg_r = controller.cfg
                env = RealisticTrackEnvironment(
                    theme=r_theme,
                    direction=sim_dir,
                    live_vision_cfg=vcfg_r,
                )
                sx, sy, stheta = env.spawn_pose()
                veh_cfg = RealisticVehicleConfig(
                    wheelbase_m=vcfg_r.wheelbase_m,
                    camera_blind_spot_m=vcfg_r.camera_blind_spot_m,
                    min_turn_radius_right_m=vcfg_r.min_turn_radius_right_m,
                    min_turn_radius_left_m=vcfg_r.min_turn_radius_left_m,
                )
                car = RealisticVehicle(x=sx, y=sy, theta=stheta, v=0.0, config=veh_cfg)
                dt = 0.04
                fps = 25.0
                cmd_queue = LatencyQueue(5)  # 200ms FIFO latency @ 25 FPS
            else:
                if mode == "simulator:original":
                    env = TrackEnvironment()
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
                str(RUN_DIR / "overlay.mp4"), fourcc, fps, (640, 360)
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
            coast_brake = PreCornerCoastBrake()
            measured_fps = fps

            try:
                while not _stop_event.is_set():
                    with _state_lock:
                        paused = bool(_state["paused"])
                        sim_mult = float(_state.get("sim_speed_mult", 1.0))
                        speed_cap_sim = float(_state.get("speed_cap", LIVE_SPEED_CAP))
                    if paused:
                        time.sleep(0.03)
                        next_tick = time.perf_counter()
                        continue

                    sim_time_s = step * dt
                    fpv = env.render_fpv(car.x, car.y, car.theta)
                    res = controller.process_frame(fpv, dt=dt, draw_overlay=True)

                    if is_realistic_sim:
                        if res.track_lost:
                            if track_lost_since_sim is None:
                                track_lost_since_sim = sim_time_s
                            if res.speed <= 0.0 or (sim_time_s - track_lost_since_sim) >= LIVE_TRACK_LOST_STOP_S:
                                cmd_speed, cmd_wheel = 0.0, 50.0
                            else:
                                cmd_speed, cmd_wheel = min(speed_cap_sim, LIVE_CORNER_FLOOR), res.wheel
                        else:
                            track_lost_since_sim = None
                            min_ts = min(speed_cap_sim, LIVE_CORNER_FLOOR)
                            lo_s = controller.cfg.min_speed
                            hi_s = max(lo_s + 1.0, controller.cfg.max_speed)
                            sn = float(np.clip((res.speed - lo_s) / (hi_s - lo_s), 0.0, 1.0))
                            cmd_speed = min_ts + sn * (speed_cap_sim - min_ts)
                            cmd_wheel = res.wheel
                        delayed = cmd_queue.push_pop((cmd_wheel, cmd_speed)) if cmd_queue is not None else (cmd_wheel, cmd_speed)
                        act_w, act_s = delayed if delayed is not None else (50.0, 0.0)
                        car.update(act_w, act_s, dt)
                        log_wheel, log_speed, algo_spd = cmd_wheel, cmd_speed, res.speed
                    else:
                        car.update(res.wheel, res.speed, dt)
                        log_wheel, log_speed, algo_spd = res.wheel, res.speed, res.speed

                    on_track, laps = env.check_state(car.x, car.y)

                    mini = env.render_global_map(car.x, car.y, car.theta, size=128)
                    pip = _compose_fast_pip(
                        res.overlay_frame, mini, laps, on_track, env.off_track_events
                    )
                    if is_realistic_sim:
                        tag = f"REALISTIC | {sim_dir.upper()} | 200ms | {sim_mult:g}x"
                        cv2.putText(pip, tag, (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 220, 255), 1, cv2.LINE_AA)

                    ok, buf = cv2.imencode(".jpg", pip, [cv2.IMWRITE_JPEG_QUALITY, 70])
                    if ok:
                        _publish_jpeg(buf.tobytes())

                    if not log_q.full():
                        log_q.put((sim_time_s, step, log_wheel, log_speed, fpv, pip.copy()))

                    next_tick += dt / max(0.5, sim_mult)
                    _pace_until(next_tick)

                    now = time.perf_counter()
                    fps_frames += 1
                    if now - fps_t0 >= 0.5:
                        measured_fps = fps_frames / (now - fps_t0)
                        fps_t0 = now
                        fps_frames = 0

                    with _state_lock:
                        _state["wheel"] = round(log_wheel, 1)
                        _state["speed"] = round(log_speed, 1)
                        _state["algo_speed"] = round(algo_spd, 1)
                        _state["laps"] = laps
                        _state["off_track"] = env.off_track_events
                        _state["elapsed_s"] = round(sim_time_s, 1)
                        _state["fps"] = round(measured_fps, 1)
                        _state["ctrl_fps"] = round(measured_fps, 1)
                        _state["stream_fps"] = round(measured_fps, 1)
                        _state["dt_ms"] = round(1000.0 / max(measured_fps, 0.1), 1)
                        _state["frame"] = step

                    step += 1
            finally:
                _stop_io_worker(log_q, io_thread, raw_writer, overlay_writer)
        else:
            vid_name = mode.split(":", 1)[1]
            vid_path = DATA_DIR / vid_name
            cap = cv2.VideoCapture(str(vid_path), cv2.CAP_FFMPEG)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(str(vid_path))
            if not cap.isOpened():
                cap.release()
            else:
                raw_fps = cap.get(cv2.CAP_PROP_FPS)
                fps = raw_fps if (raw_fps and raw_fps > 1.0) else 25.0
                dt = 1.0 / fps

                # Copy source video in background so startup never stalls (no hardlink overwrite risk)
                _copy_raw_async(vid_path, RUN_DIR / "raw.mp4")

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

                try:
                    while not _stop_event.is_set():
                        with _state_lock:
                            paused = bool(_state["paused"])
                        if paused:
                            time.sleep(0.03)
                            next_tick = time.perf_counter()
                            continue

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
                            _publish_jpeg(buf.tobytes())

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
                            _state["algo_speed"] = round(res.speed, 1)
                            _state["laps"] = 0
                            _state["elapsed_s"] = round(step * dt, 1)
                            _state["fps"] = round(measured_fps, 1)
                            _state["ctrl_fps"] = round(measured_fps, 1)
                            _state["stream_fps"] = round(measured_fps, 1)
                            _state["dt_ms"] = round(1000.0 / max(measured_fps, 0.1), 1)
                            _state["frame"] = step

                        step += 1
                finally:
                    cap.release()
                    _stop_io_worker(log_q, io_thread, None, overlay_writer)
    finally:
        with _state_lock:
            _state["running"] = False
            _state["paused"] = False
        auth = get_control_authority()
        auth.release(ControlOwner.FPV_AUTO)
        auth.release(ControlOwner.FPV_MANUAL)


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    try:
        yield
    finally:
        shutdown_overhead_drive()
        shutdown_referee()


app = FastAPI(
    title="Autonomous RC Control — KISS Dashboard",
    version="2.0.0",
    lifespan=_lifespan,
)
app.include_router(referee_router)
app.include_router(overhead_drive_router)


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
      --warn: #f59e0b;
      --danger: #ef4444;
      --primary: #3b82f6;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      padding: 8px 12px;
      max-width: 900px;
      margin: 0 auto;
    }
    header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 6px;
      gap: 8px;
    }
    h1 { font-size: 1.05rem; font-weight: 600; letter-spacing: 0.2px; }
    .header-right { display: flex; align-items: center; gap: 8px; }
    .mute-btn {
      padding: 4px 10px;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: var(--card);
      color: var(--text);
      font-size: 0.78rem;
      font-weight: 600;
      cursor: pointer;
    }
    .mute-btn.muted { color: var(--muted); opacity: 0.7; }
    .badge {
      font-size: 0.78rem;
      padding: 4px 10px;
      border-radius: 999px;
      background: #1f2937;
      color: var(--muted);
      border: 1px solid var(--border);
    }
    .badge.warn {
      background: #78350f;
      color: #fde68a;
      border-color: var(--warn);
      font-weight: 700;
    }
    .badge.live { background: rgba(16,185,129,0.16); color: var(--accent); border-color: var(--accent); }
    .badge.paused { background: rgba(245,158,11,0.16); color: var(--warn); border-color: var(--warn); }
    .tabs { display: flex; gap: 6px; margin-bottom: 6px; }
    .tab-btn {
      flex: 1;
      padding: 7px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--card);
      color: var(--muted);
      font-size: 0.86rem;
      font-weight: 600;
      cursor: pointer;
    }
    .tab-btn.active { background: var(--primary); color: #fff; border-color: var(--primary); }
    .panel { display: none; }
    .panel.active { display: block; }
    .video-box {
      position: relative;
      background: #000;
      border: 1px solid var(--border);
      border-radius: 10px;
      overflow: hidden;
      width: 100%;
      height: min(46vh, 420px);
      margin-bottom: 6px;
    }
    .video-box img { width: 100%; height: 100%; object-fit: contain; display: block; }
    .countdown-overlay {
      position: absolute;
      inset: 0;
      display: none;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      gap: 12px;
      background: rgba(10, 14, 22, 0.62);
      backdrop-filter: blur(2px);
      z-index: 5;
    }
    .countdown-overlay.active { display: flex; }
    .f1-lights {
      display: flex;
      gap: 14px;
      padding: 10px 18px;
      border-radius: 999px;
      background: rgba(15, 19, 26, 0.9);
      border: 1px solid #334155;
    }
    .f1-bulb {
      width: 26px;
      height: 26px;
      border-radius: 50%;
      background: #263042;
      border: 2px solid #3f4e68;
      transition: background 0.12s, box-shadow 0.12s;
    }
    .f1-bulb.red { background: #ef4444; border-color: #fca5a5; box-shadow: 0 0 18px #ef4444; }
    .f1-bulb.green { background: #10b981; border-color: #6ee7b7; box-shadow: 0 0 22px #10b981; }
    .countdown-text {
      font-size: 2.6rem;
      font-weight: 900;
      letter-spacing: 2px;
      color: #fff;
      text-shadow: 0 2px 14px rgba(0, 0, 0, 0.8);
    }
    .countdown-text.go { color: #34d399; }
    .race-bar-wrap {
      display: flex;
      align-items: center;
      gap: 8px;
      margin-bottom: 6px;
    }
    .race-bar-track {
      flex: 1;
      height: 6px;
      background: #1f2937;
      border-radius: 999px;
      overflow: hidden;
      border: 1px solid var(--border);
    }
    .race-bar-fill {
      height: 100%;
      width: 0%;
      background: linear-gradient(90deg, #3b82f6, #10b981);
      transition: width 0.25s linear;
    }
    .race-bar-fill.done { background: linear-gradient(90deg, #10b981, #f59e0b); }
    .race-bar-label {
      font-size: 0.72rem;
      font-weight: 700;
      color: var(--muted);
      min-width: 72px;
      text-align: right;
      font-variant-numeric: tabular-nums;
    }
    .race-bar-label.done { color: var(--accent); }
    .cockpit {
      display: grid;
      grid-template-columns: 112px 1fr 130px;
      gap: 6px;
      align-items: stretch;
      margin-bottom: 6px;
    }
    .gauge-card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 4px 6px;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      gap: 1px;
    }
    .gauge-title { font-size: 0.62rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.5px; }
    .gauge-digital { font-size: 0.88rem; font-weight: 800; font-variant-numeric: tabular-nums; }
    .gauge-sub { font-size: 0.62rem; color: var(--warn); font-weight: 700; min-height: 11px; }
    .steer-wheel-g { transform-origin: 50px 50px; transition: transform 0.12s ease-out; }
    .speed-needle { transform-origin: 60px 66px; transition: transform 0.14s ease-out; }
    .center-stats {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 6px;
    }
    .stat {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 6px 4px;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      text-align: center;
    }
    .stat .label { font-size: 0.65rem; color: var(--muted); text-transform: uppercase; }
    .stat .val { font-size: 1.05rem; font-weight: 800; margin-top: 2px; font-variant-numeric: tabular-nums; }
    @media (max-width: 540px) {
      .video-box { height: auto; aspect-ratio: 16 / 9; }
      .cockpit { grid-template-columns: 1fr 1fr; }
      .center-stats { grid-column: 1 / -1; order: 3; }
    }
    .controls {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 8px 10px;
      display: flex;
      flex-direction: column;
      gap: 6px;
    }
    .cat-bar {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 6px;
    }
    .cat-btn {
      padding: 7px 6px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--bg);
      color: var(--muted);
      font-size: 0.84rem;
      font-weight: 700;
      cursor: pointer;
      transition: all 0.12s ease;
    }
    .cat-btn.active {
      background: var(--primary);
      border-color: var(--primary);
      color: #fff;
    }
    .sub-bar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 6px;
      padding: 6px 8px;
      border-radius: 8px;
      background: var(--bg);
      border: 1px solid var(--border);
    }
    .sub-btn {
      padding: 5px 9px;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: var(--card);
      color: var(--text);
      font-size: 0.78rem;
      font-weight: 700;
      cursor: pointer;
    }
    .sub-btn.active {
      background: var(--accent);
      border-color: var(--accent);
      color: #0b1220;
    }
    .sub-btn.alt {
      background: #1e293b;
      border-color: #38bdf8;
      color: #7dd3fc;
    }
    .sub-pill {
      margin-left: auto;
      font-size: 0.73rem;
      color: var(--muted);
      font-variant-numeric: tabular-nums;
    }
    select {
      width: 100%;
      padding: 8px 10px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--bg);
      color: var(--text);
      font-size: 0.88rem;
    }
    .btn-row { display: grid; grid-template-columns: repeat(5, 1fr); gap: 6px; }
    .btn {
      padding: 9px 6px;
      border: none;
      border-radius: 8px;
      font-size: 0.84rem;
      font-weight: 700;
      cursor: pointer;
      color: #fff;
      touch-action: manipulation;
    }
    .btn-start { background: var(--accent); }
    .btn-pause { background: var(--warn); color: #111827; }
    .btn-estop-inline { background: #b91c1c; display: none; }
    .btn-restart { background: #6366f1; }
    .btn-stop { background: var(--danger); }
    .btn-snap { background: var(--primary); }
    .live-flex-row {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }
    .options-bar {
      display: flex;
      flex-wrap: wrap;
      gap: 10px 14px;
      align-items: center;
      font-size: 0.84rem;
      color: var(--muted);
      flex: 1;
    }
    .options-bar label { display: flex; align-items: center; gap: 5px; cursor: pointer; color: var(--text); }
    .manual-pad {
      display: none;
      flex-direction: column;
      align-items: center;
      gap: 4px;
    }
    .pad-row { display: flex; gap: 5px; }
    .pad-btn {
      width: 56px;
      height: 36px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: #232c3d;
      color: #fff;
      font-size: 0.9rem;
      font-weight: 700;
      user-select: none;
      touch-action: none;
      cursor: pointer;
    }
    .pad-btn.active { background: var(--primary); border-color: var(--primary); }
    .hotkey-legend {
      display: flex;
      flex-wrap: wrap;
      justify-content: center;
      gap: 6px 10px;
      font-size: 0.7rem;
      color: var(--muted);
      padding-top: 4px;
      border-top: 1px solid rgba(38, 48, 66, 0.7);
    }
    .hotkey-legend kbd {
      background: #1f2937;
      border: 1px solid #334155;
      border-radius: 4px;
      padding: 1px 5px;
      font-family: inherit;
      font-size: 0.68rem;
      font-weight: 700;
      color: #e2e8f0;
    }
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
    .toast { font-size: 0.8rem; color: var(--accent); text-align: center; display: none; }
    .toast.show { display: block; }
    body.referee-wide { max-width: 1180px; }
    .ref-grid {
      display: grid;
      grid-template-columns: minmax(0, 1.85fr) minmax(290px, 1fr);
      gap: 10px;
      align-items: start;
    }
    .ref-stage {
      background: #000;
      border: 1px solid var(--border);
      border-radius: 10px;
      overflow: hidden;
      position: relative;
      aspect-ratio: 16 / 9;
      cursor: crosshair;
    }
    .ref-stage img { width: 100%; height: 100%; object-fit: contain; display: none; user-select: none; }
    .ref-stage img.live { display: block; }
    .ref-offline {
      position: absolute;
      inset: 0;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      gap: 6px;
      background: radial-gradient(circle at center, #141b27 0%, #0a0e16 100%);
      color: var(--muted);
      font-size: 0.84rem;
      text-align: center;
      padding: 16px;
      pointer-events: none;
    }
    .ref-offline.hidden { display: none; }
    .ref-offline strong { color: var(--text); font-size: 0.94rem; }
    .ref-hint {
      position: absolute;
      bottom: 6px;
      left: 8px;
      right: 8px;
      background: rgba(15, 19, 26, 0.82);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 4px 8px;
      font-size: 0.74rem;
      color: var(--text);
      display: flex;
      justify-content: space-between;
      gap: 8px;
      pointer-events: none;
    }
    .ref-side {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 8px;
      display: flex;
      flex-direction: column;
      gap: 7px;
      max-height: calc(100vh - 96px);
      overflow-y: auto;
    }
    .ref-subtabs { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
    .ref-subbtn {
      padding: 5px 8px;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: #10151f;
      color: var(--muted);
      font-size: 0.78rem;
      font-weight: 600;
      cursor: pointer;
    }
    .ref-subbtn.active { background: var(--primary); color: #fff; border-color: var(--primary); }
    .ref-subpanel { display: none; flex-direction: column; gap: 7px; }
    .ref-subpanel.active { display: flex; }
    .ref-row { display: flex; gap: 6px; align-items: center; }
    .ref-row > * { flex: 1; }
    .ref-select, .ref-input {
      background: #0f131a;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 5px 7px;
      font-size: 0.78rem;
    }
    .ref-btn {
      padding: 6px 8px;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: #222b3a;
      color: var(--text);
      font-size: 0.76rem;
      font-weight: 600;
      cursor: pointer;
    }
    .ref-btn.primary { background: var(--primary); border-color: var(--primary); color: #fff; }
    .ref-btn.accent { background: var(--accent); border-color: var(--accent); color: #08120e; }
    .ref-btn.danger { background: var(--danger); border-color: var(--danger); color: #fff; }
    .ref-btn.mode-applied { background: rgba(59, 130, 246, 0.28); border-color: var(--primary); color: #bfdbfe; box-shadow: 0 0 0 1px rgba(59,130,246,0.45); }
    .ref-btn.mode-running { background: rgba(245, 158, 11, 0.22); border-color: var(--warn); color: #fde68a; }
    .ref-btn.mode-warn { background: rgba(239, 68, 68, 0.22); border-color: var(--danger); color: #fecaca; }
    .ref-btn.active-tool { outline: 2px solid var(--warn); background: #2d2616; color: #fde68a; }
    .ref-cal-feedback {
      font-size: 0.71rem;
      padding: 4px 7px;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: #101622;
      color: var(--muted);
      line-height: 1.25;
      min-height: 22px;
    }
    .ref-cal-feedback.ok { border-color: var(--accent); color: #a7f3d0; background: rgba(16, 185, 129, 0.12); }
    .ref-cal-feedback.warn { border-color: var(--warn); color: #fde68a; background: rgba(245, 158, 11, 0.14); }
    .ref-cal-feedback.info { border-color: var(--primary); color: #bfdbfe; background: rgba(59, 130, 246, 0.14); }
    .ref-car-card {
      background: #111722;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 7px 9px;
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 3px 8px;
      font-size: 0.76rem;
    }
    .ref-car-card.offtrack { border-color: var(--danger); background: rgba(239, 68, 68, 0.12); }
    .ref-car-title { font-weight: 700; font-size: 0.84rem; }
    .ref-car-meta { color: var(--muted); font-size: 0.72rem; }
    .ref-winner {
      background: rgba(16, 185, 129, 0.16);
      border: 1px solid var(--accent);
      color: #a7f3d0;
      border-radius: 8px;
      padding: 6px 8px;
      font-size: 0.78rem;
      font-weight: 700;
      text-align: center;
      display: none;
    }
    .ref-winner.show { display: block; }
    .ref-slider-row { display: grid; grid-template-columns: 1fr auto; gap: 4px; font-size: 0.74rem; color: var(--muted); }
    .ref-slider-row input { grid-column: 1 / -1; width: 100%; accent-color: var(--primary); }
    @media (max-width: 820px) { .ref-grid { grid-template-columns: 1fr; } }
    .od-top-grid {
      display: grid;
      grid-template-columns: minmax(0, 2.85fr) minmax(245px, 1fr);
      gap: 8px;
      align-items: stretch;
      margin-bottom: 6px;
    }
    .od-stage {
      background: #000;
      border: 1px solid var(--border);
      border-radius: 10px;
      overflow: hidden;
      position: relative;
      height: min(50vh, 430px);
    }
    .od-stage img.od-main-img { width: 100%; height: 100%; object-fit: contain; display: none; user-select: none; }
    .od-stage img.od-main-img.live { display: block; }
    .od-pip {
      position: absolute;
      right: 8px;
      bottom: 32px;
      width: 24%;
      min-width: 140px;
      background: #0d121b;
      border: 1px solid #3b4b66;
      border-radius: 7px;
      overflow: hidden;
      box-shadow: 0 4px 14px rgba(0,0,0,0.6);
      z-index: 4;
    }
    .od-pip.minimized { width: auto; min-width: 0; }
    .od-pip.minimized img { display: none; }
    .od-pip-hdr {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 2px 6px;
      background: rgba(15, 21, 32, 0.92);
      font-size: 0.65rem;
      font-weight: 700;
      color: #cbd5e1;
      gap: 6px;
    }
    .od-pip-btn {
      background: none;
      border: none;
      color: var(--muted);
      cursor: pointer;
      font-size: 0.68rem;
      padding: 0 2px;
      font-weight: 700;
    }
    .od-pip img { width: 100%; aspect-ratio: 16 / 9; object-fit: cover; display: block; }
    .od-side {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 8px;
      display: flex;
      flex-direction: column;
      gap: 6px;
      height: min(50vh, 430px);
      overflow-y: auto;
    }
    .od-adv {
      background: #101622;
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 4px 7px;
    }
    .od-adv summary {
      cursor: pointer;
      font-size: 0.72rem;
      font-weight: 700;
      color: var(--muted);
      user-select: none;
    }
    .od-adv[open] summary { margin-bottom: 5px; color: var(--text); }
    .od-kpi-row {
      display: grid;
      grid-template-columns: 112px repeat(3, 1fr) 130px;
      gap: 6px;
      margin-bottom: 6px;
    }
    .od-actions-row {
      display: grid;
      grid-template-columns: repeat(5, 1fr);
      gap: 6px;
      margin-bottom: 5px;
    }
    /* Mechanical vertical gated D / R gear shifter */
    .od-dir-gear-row {
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 6px;
      align-items: stretch;
    }
    .od-dir-col {
      display: flex;
      flex-direction: column;
      gap: 5px;
      justify-content: space-between;
    }
    .od-shifter {
      position: relative;
      width: 68px;
      height: 56px;
      background: linear-gradient(180deg, #0d1320 0%, #151e30 50%, #0b101b 100%);
      border: 1px solid #2b3952;
      border-radius: 8px;
      box-shadow: inset 0 2px 6px rgba(0, 0, 0, 0.72);
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      padding: 3px 4px;
      user-select: none;
      transition: border-color 0.18s ease, box-shadow 0.18s ease, opacity 0.15s ease;
    }
    .od-shifter.gear-d {
      border-color: rgba(34, 211, 238, 0.55);
      box-shadow: inset 0 2px 6px rgba(0, 0, 0, 0.72), 0 0 8px rgba(34, 211, 238, 0.18);
    }
    .od-shifter.gear-r {
      border-color: rgba(245, 158, 11, 0.85);
      box-shadow: inset 0 2px 6px rgba(0, 0, 0, 0.72), 0 0 10px rgba(239, 68, 68, 0.32);
    }
    .od-shifter.locked {
      opacity: 0.62;
      cursor: not-allowed;
    }
    .od-shifter-track {
      position: absolute;
      left: 11px;
      top: 9px;
      bottom: 9px;
      width: 6px;
      border-radius: 3px;
      background: #05080f;
      box-shadow: inset 0 0 3px rgba(0, 0, 0, 0.95);
      pointer-events: none;
    }
    .od-shifter-knob {
      position: absolute;
      left: 6px;
      top: 6px;
      width: 16px;
      height: 16px;
      border-radius: 50%;
      background: radial-gradient(circle at 35% 30%, #f8fafc 0%, #94a3b8 55%, #334155 100%);
      border: 1.5px solid #22d3ee;
      box-shadow: 0 2px 5px rgba(0, 0, 0, 0.85), 0 0 6px rgba(34, 211, 238, 0.6);
      transition: transform 0.18s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.18s ease, box-shadow 0.18s ease;
      pointer-events: none;
    }
    .od-shifter.gear-r .od-shifter-knob {
      transform: translateY(26px);
      border-color: #f59e0b;
      box-shadow: 0 2px 5px rgba(0, 0, 0, 0.85), 0 0 8px rgba(239, 68, 68, 0.78);
    }
    .od-gear-slot {
      background: transparent;
      border: 0;
      margin-left: 22px;
      padding: 2px 4px;
      border-radius: 4px;
      font-size: 0.72rem;
      font-weight: 800;
      letter-spacing: 0.04em;
      color: #64748b;
      text-align: center;
      cursor: pointer;
      transition: color 0.15s ease, background 0.15s ease, text-shadow 0.15s ease;
    }
    .od-shifter.locked .od-gear-slot { cursor: not-allowed; }
    .od-gear-slot.active-d {
      color: #34d399;
      background: rgba(34, 211, 238, 0.14);
      text-shadow: 0 0 6px rgba(52, 211, 153, 0.75);
    }
    .od-gear-slot.active-r {
      color: #fbbf24;
      background: rgba(239, 68, 68, 0.24);
      text-shadow: 0 0 6px rgba(245, 158, 11, 0.85);
    }
    .od-rev-badge {
      display: inline-block;
      margin-left: 4px;
      padding: 1px 4px;
      border-radius: 3px;
      font-size: 0.60rem;
      font-weight: 800;
      letter-spacing: 0.05em;
      color: #fff;
      background: linear-gradient(135deg, #f59e0b, #ef4444);
      vertical-align: middle;
    }
    @media (max-width: 820px) { .od-top-grid { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <header>
    <h1>Autonomous RC Control</h1>
    <div class="header-right">
      <button id="btnMute" class="mute-btn" onclick="toggleMute()" title="Toggle Sound &amp; Voice">🔊 Sound</button>
      <span id="fpsBadge" class="badge" style="display:none;">-- FPS</span>
      <span id="statusBadge" class="badge">STANDBY</span>
    </div>
  </header>

  <div class="tabs">
    <button class="tab-btn active" onclick="showTab('live', this)">Live Control</button>
    <button class="tab-btn" onclick="showTab('logs', this)">Logs &amp; Downloads</button>
    <button class="tab-btn" onclick="showTab('referee', this)">Overhead Referee</button>
    <button class="tab-btn" onclick="showTab('overhead-drive', this)">Overhead Drive</button>
  </div>

  <div id="tab-live" class="panel active">
    <div class="video-box">
      <img id="liveVideo" src="/video_feed" alt="Live FPV Overlay Stream" />
      <div id="countdownOverlay" class="countdown-overlay">
        <div class="f1-lights">
          <div id="f1b1" class="f1-bulb"></div>
          <div id="f1b2" class="f1-bulb"></div>
          <div id="f1b3" class="f1-bulb"></div>
        </div>
        <div id="countdownText" class="countdown-text">3</div>
      </div>
    </div>

    <div class="race-bar-wrap">
      <div class="race-bar-track"><div id="raceBarFill" class="race-bar-fill"></div></div>
      <div id="raceBarLabel" class="race-bar-label">0.0s / 60s</div>
    </div>

    <div class="cockpit">
      <div class="gauge-card">
        <div class="gauge-title">Steering</div>
        <svg viewBox="0 0 100 100" width="46" height="46" aria-label="Steering Wheel">
          <g id="steerWheelG" class="steer-wheel-g">
            <circle cx="50" cy="50" r="40" fill="none" stroke="#3b4963" stroke-width="10" />
            <circle cx="50" cy="50" r="40" fill="none" stroke="#94a3b8" stroke-width="2" opacity="0.45" />
            <rect x="46" y="5" width="8" height="10" rx="2" fill="#ef4444" />
            <line x1="50" y1="50" x2="14" y2="56" stroke="#475569" stroke-width="8" stroke-linecap="round" />
            <line x1="50" y1="50" x2="86" y2="56" stroke="#475569" stroke-width="8" stroke-linecap="round" />
            <line x1="50" y1="50" x2="50" y2="88" stroke="#475569" stroke-width="8" stroke-linecap="round" />
            <circle cx="50" cy="50" r="12" fill="#1e293b" stroke="#3b82f6" stroke-width="2.5" />
          </g>
        </svg>
        <div id="vWheel" class="gauge-digital">50%</div>
      </div>

      <div class="center-stats">
        <div class="stat"><div class="label">Laps</div><div id="vLaps" class="val">0</div></div>
        <div class="stat"><div class="label">Off-Track</div><div id="vOffTrack" class="val">0</div></div>
        <div class="stat"><div class="label">Time</div><div id="vTime" class="val">0.0s</div></div>
      </div>

      <div class="gauge-card">
        <div class="gauge-title">Speed</div>
        <svg viewBox="0 0 120 76" width="80" height="48" aria-label="Speedometer">
          <defs>
            <linearGradient id="spdGrad" x1="0%" y1="0%" x2="100%" y2="0%">
              <stop offset="0%" stop-color="#10b981" />
              <stop offset="55%" stop-color="#f59e0b" />
              <stop offset="100%" stop-color="#ef4444" />
            </linearGradient>
          </defs>
          <path d="M 14 66 A 46 46 0 0 1 106 66" fill="none" stroke="#263042" stroke-width="10" stroke-linecap="round" />
          <path d="M 14 66 A 46 46 0 0 1 106 66" fill="none" stroke="url(#spdGrad)" stroke-width="8" stroke-linecap="round" opacity="0.9" />
          <g id="speedNeedle" class="speed-needle" style="transform: rotate(-90deg);">
            <line x1="60" y1="66" x2="60" y2="22" stroke="#f8fafc" stroke-width="3.2" stroke-linecap="round" />
            <circle cx="60" cy="66" r="6" fill="#3b82f6" stroke="#f8fafc" stroke-width="2" />
          </g>
          <text x="12" y="75" fill="#8b98ad" font-size="8" font-weight="700">0</text>
          <text x="54" y="13" fill="#8b98ad" font-size="8" font-weight="700">50</text>
          <text x="98" y="75" fill="#8b98ad" font-size="8" font-weight="700">100</text>
        </svg>
        <div id="vSpeed" class="gauge-digital">0%</div>
        <div id="vSpeedOut" class="gauge-sub"></div>
      </div>
    </div>

    <div class="controls">
      <div class="cat-bar">
        <button id="catDrive" class="cat-btn" onclick="selectCategory('drive')">Live Drive</button>
        <button id="catSim" class="cat-btn active" onclick="selectCategory('sim')">Simulator</button>
        <button id="catVideo" class="cat-btn" onclick="selectCategory('video')">Recorded Video</button>
      </div>

      <div id="subDrive" class="sub-bar" style="display:none;">
        <button id="btnModeManual" class="sub-btn" onclick="setModeDirect('live:manual')">Manual (W/A/S/D)</button>
        <button id="btnModeAuto" class="sub-btn" onclick="setModeDirect('live:auto')">Autonomous</button>
        <span id="calPill" class="sub-pill">Profile: default</span>
      </div>

      <div id="subSim" class="sub-bar">
        <button id="btnSim1" class="sub-btn" onclick="setModeDirect('simulator')">[1] Lab</button>
        <button id="btnSim2" class="sub-btn" onclick="setModeDirect('simulator:original')">[2] Orig</button>
        <button id="btnSim3" class="sub-btn" onclick="setModeDirect('simulator:white')">[3] White</button>
        <button id="btnSim4" class="sub-btn" onclick="setModeDirect('simulator:pink_realistic')">[4] Pink-Real</button>
        <button id="btnSim5" class="sub-btn" onclick="setModeDirect('simulator:white_realistic')">[5] White-Real</button>
        <button id="btnSimDir" class="sub-btn alt" style="display:none;" onclick="toggleSimDirection()" title="Toggle CW / CCW (Key D)">[D] CW</button>
        <button id="btnSimSpeed" class="sub-btn alt" onclick="toggleSimSpeed()" title="Toggle 1x / 2x playback (Key X)">[X] 1x</button>
      </div>

      <div id="subVideo" class="sub-bar" style="display:none;">
        <select id="videoSelect" onchange="selectRecordedVideo()" style="flex:1;min-width:180px;"></select>
        <button class="sub-btn alt" onclick="document.getElementById('videoUploadInput').click()">+ Upload MP4</button>
        <input id="videoUploadInput" type="file" accept=".mp4,video/mp4" style="display:none;" onchange="uploadNewVideo(this)" />
      </div>

      <div class="btn-row">
        <button id="btnStart" class="btn btn-start" onclick="startRace()">Start</button>
        <button id="btnPause" class="btn btn-pause" onclick="togglePause()">Pause</button>
        <button id="btnEstop" class="btn btn-estop-inline" onclick="emergencyStop()">E-STOP</button>
        <button id="btnRestart" class="btn btn-restart" onclick="restartRace()">Restart</button>
        <button id="btnStop" class="btn btn-stop" onclick="stopRace()">Stop</button>
        <button id="btnSnap" class="btn btn-snap" onclick="takeSnapshot()">Snapshot</button>
      </div>

      <div id="liveRow" class="live-flex-row" style="display:none;">
        <div id="liveOptions" class="options-bar">
          <label><input type="checkbox" id="chkOverlay" checked onchange="updateOptions()" /> Overlay</label>
          <label><input type="checkbox" id="chkRecord" checked onchange="updateOptions()" /> Record</label>
          <label>
            <span id="capLabel">Cap:</span> <strong id="capVal" style="color:var(--warn)">17%</strong>
            <input type="range" id="speedCapSlider" min="5" max="40" step="1" value="17" oninput="onCapInput()" onchange="updateOptions()" style="width:96px;accent-color:var(--warn);" />
          </label>
          <label id="floorOptLabel">
            <span>Flr:</span> <strong id="floorVal" style="color:var(--accent)">14.8% (0x93)</strong>
            <input type="range" id="cornerFloorSlider" min="14.0" max="16.0" step="0.1" value="14.8" oninput="onFloorInput()" onchange="updateOptions()" style="width:82px;accent-color:var(--accent);" />
          </label>
        </div>

        <div id="manualPad" class="manual-pad">
          <div class="pad-row">
            <button class="pad-btn" data-key="w">▲ W</button>
          </div>
          <div class="pad-row">
            <button class="pad-btn" data-key="a">◀ A</button>
            <button class="pad-btn" data-key="s">▼ S</button>
            <button class="pad-btn" data-key="d">▶ D</button>
          </div>
        </div>
      </div>

      <div id="hotkeyLegend" class="hotkey-legend"></div>
      <div id="toast" class="toast"></div>
    </div>
  </div>

  <div id="tab-logs" class="panel">
    <div class="dl-list">
      <div class="dl-card" style="border-color: var(--accent);">
        <div><strong>All Run Artifacts (rc_run_artifacts.zip)</strong><br><small style="color:var(--muted)">Bundle all available CSV, videos &amp; snapshot in one ZIP</small></div>
        <a id="dlAllZip" class="dl-link disabled" style="background: var(--accent);" href="/download/all.zip">Download ZIP</a>
      </div>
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
      <div class="dl-card">
        <div><strong>snapshot.jpg</strong><br><small style="color:var(--muted)">Latest Captured Frame</small></div>
        <a id="dlSnap" class="dl-link disabled" href="/download/snapshot.jpg">Download</a>
      </div>
    </div>
  </div>

  <div id="tab-referee" class="panel">
    <div class="ref-grid">
      <div class="ref-stage" id="refStage" onclick="onRefCanvasClick(event)" onmousedown="onRefMouseDown(event)" onmousemove="onRefMouseMove(event)" onmouseup="onRefMouseUp()" onmouseleave="onRefMouseUp()">
        <div id="refOfflineOverlay" class="ref-offline">
          <strong>Overhead Smart Referee — Offline</strong>
          <span>Select Synthetic Sim, USB Webcam, or click ⬆ Video to begin</span>
        </div>
        <img id="refVideo" alt="" />
        <div class="ref-hint">
          <span id="refToolHint">Mode: Passive Monitor (Click Start to begin)</span>
          <span id="refPerfMeta">OFFLINE</span>
        </div>
      </div>

      <div class="ref-side">
        <div class="ref-subtabs">
          <button id="btnRefSubRace" class="ref-subbtn active" onclick="showRefSubtab('race', this)">Race &amp; Scoreboard</button>
          <button id="btnRefSubCal" class="ref-subbtn" onclick="showRefSubtab('cal', this)">Calibration &amp; Config</button>
        </div>

        <div id="ref-sub-race" class="ref-subpanel active">
          <div class="ref-row">
            <select id="refSource" class="ref-select" onchange="refOnSourceChange()">
              <option value="synthetic">Synthetic Overhead Sim</option>
              <option value="usb:0">USB Webcam 0</option>
              <option value="usb:1">USB Webcam 1</option>
            </select>
            <button class="ref-btn primary" style="flex:0 0 auto;" onclick="refStartWorker()">Start</button>
            <button class="ref-btn danger" style="flex:0 0 auto;" onclick="refStopWorker()">Stop</button>
            <button class="ref-btn" style="flex:0 0 auto;" onclick="document.getElementById('refVideoUploadInput').click()" title="Upload overhead video (starts PAUSED on Frame 0)">⬆ Video</button>
            <input id="refVideoUploadInput" type="file" accept=".mp4,.avi,.mov,.mkv,video/*" style="display:none;" onchange="refUploadVideo(this)" />
          </div>

          <div class="ref-row">
            <select id="refParticipantMode" class="ref-select" onchange="refApplyConfig()">
              <option value="head_to_head">H2H (2 Cars)</option>
              <option value="solo">Solo (1 Car)</option>
            </select>
            <select id="refRaceMode" class="ref-select" onchange="refApplyConfig()">
              <option value="shared">Shared Line</option>
              <option value="pursuit">Pursuit</option>
            </select>
            <select id="refWinRule" class="ref-select" onchange="refApplyConfig()">
              <option value="laps:3">3 Laps</option>
              <option value="laps:5">5 Laps</option>
              <option value="timed:60">60s Timed</option>
            </select>
          </div>

          <div class="ref-row">
            <button class="ref-btn accent" onclick="refStartRace()">Start Race</button>
            <button class="ref-btn" onclick="refPost('/api/referee/race/reset', {})">Reset</button>
            <label style="flex:0 0 auto; display:flex; align-items:center; gap:4px; font-size:0.73rem; color:var(--muted); cursor:pointer;">
              <input id="chkRecordRace" type="checkbox" checked onchange="refApplyConfig()" />
              Rec MP4
            </label>
          </div>

          <div id="refVideoCtrls" style="display:none; flex-direction:column; gap:4px; background:#101622; border:1px solid var(--border); border-radius:6px; padding:5px 7px;">
            <div class="ref-row">
              <button id="btnRefPause" class="ref-btn" onclick="refPost('/api/referee/video_control', {command:'toggle_pause'})">▶ Play</button>
              <button class="ref-btn" style="flex:0 0 auto;" onclick="refPost('/api/referee/video_control', {command:'restart'})">⏮ 0s</button>
              <span id="refVideoFrameLbl" style="flex:0 0 auto; font-size:0.71rem; color:var(--muted); font-variant-numeric:tabular-nums;">0/0</span>
            </div>
            <input id="refVideoSeek" type="range" min="0" max="1" value="0" style="width:100%; accent-color:var(--primary);" oninput="refOnVideoSeekInput(this.value)" onchange="refOnVideoSeekCommit(this.value)" />
          </div>

          <div id="refWinnerBanner" class="ref-winner"></div>
          <div id="refScoreboard" style="display:flex; flex-direction:column; gap:6px;">
            <div class="ref-car-card"><div class="ref-car-title">Waiting for Referee...</div><div class="ref-car-meta">IDLE</div></div>
          </div>
          <div id="refExportBadge" style="display:none; align-items:center; justify-content:space-between; gap:6px; background:rgba(16,185,129,0.12); border:1px solid var(--accent); border-radius:6px; padding:5px 7px; font-size:0.71rem; color:var(--accent);"></div>
          <div id="refStatusMsg" style="font-size:0.73rem; color:#cbd5e1; background:#101622; border:1px solid var(--border); border-radius:6px; padding:4px 7px; min-height:24px;"></div>
        </div>

        <div id="ref-sub-cal" class="ref-subpanel">
          <div id="refReadinessBar" style="display:flex; flex-wrap:wrap; gap:4px; font-size:0.69rem; color:var(--muted);">
            <span id="rdBg">● BG</span><span id="rd4c">● 4C</span><span id="rdMask">● Mask</span><span id="rdCl">● CL</span><span id="rdSec">● S1-3</span><span id="rdCol">● Col</span>
          </div>
          <div id="refCalFeedback" class="ref-cal-feedback">Calibration ready</div>
          <div class="ref-row">
            <button class="ref-btn" onclick="refPost('/api/referee/capture_bg', {})">1. BG</button>
            <button id="btnAutoCorners" class="ref-btn" onclick="refRunAuto('corners')">Auto 4C</button>
            <button id="toolCorners" class="ref-btn" onclick="setRefTool('corners')">2. 4C</button>
          </div>
          <div class="ref-row">
            <button id="btnAutoMask" class="ref-btn" onclick="refRunAuto('mask')">Auto Mask</button>
            <button id="toolWand" class="ref-btn" onclick="setRefTool('wand')">3. Wand</button>
            <button id="toolErase" class="ref-btn" onclick="setRefTool('erase')">🧹</button>
            <button id="toolPaint" class="ref-btn" onclick="setRefTool('paint')">🖌</button>
          </div>
          <div class="ref-row">
            <button id="toolFinish" class="ref-btn" onclick="setRefTool('finish')">4a. Finish</button>
            <button id="toolSectors" class="ref-btn" onclick="setRefTool('sectors')">4b. S1-3</button>
            <button id="toolSampleA" class="ref-btn" onclick="setRefTool('sampleA')">5a. A</button>
            <button id="toolSampleB" class="ref-btn" onclick="setRefTool('sampleB')">5b. B</button>
          </div>
          <div class="ref-row">
            <select id="refClearStepSel" class="ref-select">
              <option value="corners">Clear: 4 Corners</option>
              <option value="mask">Clear: Track Mask</option>
              <option value="sectors">Clear: Sectors</option>
              <option value="shared_line">Clear: Finish Line</option>
              <option value="colors">Clear: Car Colors</option>
            </select>
            <button class="ref-btn danger" style="flex:0 0 auto;" onclick="refClearStep()">Clear</button>
          </div>

          <label style="display:flex; align-items:center; gap:6px; font-size:0.73rem; color:var(--muted); cursor:pointer;">
            <input id="chkFgOnly" type="checkbox" onchange="refApplyConfig()" />
            FG-Only Mode (no roof stickers)
          </label>

          <div class="ref-slider-row">
            <span>Off-Track Threshold</span><strong id="valOffThresh">80%</strong>
            <input id="slOffThresh" type="range" min="40" max="95" step="5" value="80" oninput="refApplyConfig()" />
          </div>
          <div class="ref-slider-row">
            <span>Parallax Margin</span><strong id="valParallax">10 px</strong>
            <input id="slParallax" type="range" min="0" max="25" step="1" value="10" oninput="refApplyConfig()" />
          </div>
          <div class="ref-slider-row">
            <span>Debounce Frames</span><strong id="valDebounce">3</strong>
            <input id="slDebounce" type="range" min="1" max="8" step="1" value="3" oninput="refApplyConfig()" />
          </div>
          <div class="ref-slider-row">
            <span>Sticker Hue Tolerance</span><strong id="valHueTol">14</strong>
            <input id="slHueTol" type="range" min="6" max="30" step="1" value="14" oninput="refApplyConfig()" />
          </div>

          <div class="ref-row">
            <input id="refProfileName" class="ref-input" type="text" placeholder="profile_name" value="lab_track" />
            <button class="ref-btn primary" onclick="refSaveProfile()">Save</button>
          </div>
          <div class="ref-row">
            <select id="refProfileList" class="ref-select"></select>
            <button class="ref-btn" onclick="refLoadProfile()">Load</button>
          </div>
        </div>
      </div>
    </div>
  </div>

  <div id="tab-overhead-drive" class="panel">
    <div class="od-top-grid">
      <div class="od-stage" id="odStage">
        <div id="odOfflineOverlay" class="ref-offline">
          <strong>Overhead Drive — Offline</strong>
          <span>Click Simulator or Live Overhead to connect</span>
        </div>
        <img id="odVideo" class="od-main-img" alt="" />
        <div id="odPipBox" class="od-pip">
          <div class="od-pip-hdr">
            <span>FPV</span>
            <button id="odPipToggle" class="od-pip-btn" onclick="odTogglePip()" title="Minimize / Show FPV PiP">—</button>
          </div>
          <img id="odFpvPipImg" alt="FPV Preview" />
        </div>
        <div class="ref-hint">
          <span id="odStageHint">Mode: IDLE — Verify CW/CCW arrows, press Enter to Start</span>
          <span id="odPerfMeta">OFFLINE</span>
        </div>
      </div>

      <div class="od-side">
        <div class="ref-row">
          <button id="odBtnModeSim" class="ref-btn mode-applied" onclick="odSwitchMode('sim')">Simulator</button>
          <button id="odBtnModeLive" class="ref-btn" onclick="odSwitchMode('live')">Live Overhead</button>
          <button id="odBtnSpeedMult" class="ref-btn" style="flex:0 0 auto;" onclick="odToggleSimSpeed()" title="Toggle 1x / 2x Simulator playback (Key X)">[X] 1x</button>
        </div>

        <div id="odCamRow" class="ref-row" style="display:none;">
          <select id="odCamSel" class="ref-select" onchange="odSwitchLiveCamera(this.value)" title="Select external USB overhead camera"></select>
        </div>

        <div class="ref-row" style="background:#101622; border:1px solid var(--border); border-radius:6px; padding:4px 7px; font-size:0.71rem;">
          <span id="odCalPill" style="color:var(--muted);">● Cal: Checking...</span>
          <button class="ref-btn" style="flex:0 0 auto; padding:2px 7px; font-size:0.69rem;" onclick="odJumpToCalibration()">Calibration →</button>
        </div>

        <div class="od-dir-gear-row">
          <div class="od-dir-col">
            <div class="ref-row">
              <button id="odBtnCw" class="ref-btn mode-applied" onclick="odSetDirection('cw')">↻ CW</button>
              <button id="odBtnCcw" class="ref-btn" onclick="odSetDirection('ccw')">↺ CCW</button>
            </div>
            <div class="ref-row" style="align-items:center; justify-content:space-between;">
              <span id="odFsmBadge" class="badge" style="flex:0 0 auto; font-size:0.70rem; padding:3px 8px;">IDLE</span>
              <span style="font-size:0.65rem; color:var(--muted);">Gear: <kbd style="font-size:0.63rem;">G</kbd></span>
            </div>
          </div>
          <div id="odGearShifter" class="od-shifter gear-d" title="Mechanical Gear Shifter (D = Drive, R = Reverse; Key G; shift only while stopped)">
            <div class="od-shifter-track"></div>
            <div id="odGearKnob" class="od-shifter-knob"></div>
            <button id="odBtnGearD" class="od-gear-slot active-d" onclick="odSetGear('D')">D</button>
            <button id="odBtnGearR" class="od-gear-slot" onclick="odSetGear('R')">R</button>
          </div>
        </div>

        <div class="ref-slider-row" title="Max throttle % sent to the car (Keys +/- adjust ±1%)">
          <span>Speed Cap <small style="opacity:0.72;">(±1%: +/-)</small></span><strong id="odValSpeedCap">56%</strong>
          <input id="odSlSpeedCap" type="range" min="10" max="100" step="1" value="56" oninput="odApplyConfig()" />
        </div>

        <div class="ref-row" style="font-size:0.71rem; color:var(--muted); gap:8px;">
          <label style="display:flex; align-items:center; gap:4px; cursor:pointer; color:var(--text);" title="Record overhead + FPV videos for ZIP export">
            <input id="odChkRecFpv" type="checkbox" checked onchange="odApplyConfig()" />
            Record Videos
          </label>
          <label style="display:flex; align-items:center; gap:4px; cursor:pointer; color:var(--text);" title="Toggle live FPV RTSP stream/PiP (turn OFF for zero car Wi-Fi RTSP traffic)">
            <input id="odChkFpvStream" type="checkbox" checked onchange="odApplyConfig()" />
            FPV Stream
          </label>
          <span id="odFpvStatus" style="flex:0 0 auto; font-size:0.66rem; color:var(--muted);">Ready</span>
        </div>

        <details id="odAdvDetails" class="od-adv">
          <summary>⚙ Advanced Tuning</summary>
          <div style="display:flex; flex-direction:column; gap:5px;">
            <div class="ref-slider-row" title="Farther = smoother on straights, Closer = tighter in hairpins">
              <span>Lookahead <small style="opacity:0.72;">(far/close)</small></span><strong id="odValLookahead">34 px</strong>
              <input id="odSlLookahead" type="range" min="18" max="80" step="2" value="34" oninput="odApplyConfig()" />
            </div>
            <div class="ref-slider-row" title="Higher = sharper turn response, Lower = calmer steering">
              <span>Steer Gain <small style="opacity:0.72;">(sharp/calm)</small></span><strong id="odValGain">1.05</strong>
              <input id="odSlGain" type="range" min="0.50" max="2.20" step="0.05" value="1.05" oninput="odApplyConfig()" />
            </div>
            <div id="odLatencyRow" class="ref-slider-row" title="Simulated camera + Wi-Fi command delay (Simulator only)">
              <span>Sim Latency <small style="opacity:0.72;">(sim only)</small></span><strong id="odValLatency">150 ms</strong>
              <input id="odSlLatency" type="range" min="0" max="250" step="10" value="150" oninput="odApplyConfig()" />
            </div>
            <button class="ref-btn" style="padding:3px 7px; font-size:0.69rem;" onclick="odResetDefaults()">↺ Restore Defaults</button>
          </div>
        </details>

        <div id="odStatusMsg" class="ref-cal-feedback" style="margin-top:auto;">Ready — click Simulator or Live Overhead</div>
      </div>
    </div>

    <div class="od-kpi-row">
      <div class="gauge-card">
        <div class="gauge-title">Steering</div>
        <svg viewBox="0 0 100 100" width="44" height="44" aria-label="Overhead Steering">
          <g id="odSteerWheelG" class="steer-wheel-g">
            <circle cx="50" cy="50" r="40" fill="none" stroke="#3b4963" stroke-width="10" />
            <rect x="46" y="5" width="8" height="10" rx="2" fill="#ef4444" />
            <line x1="50" y1="50" x2="14" y2="56" stroke="#475569" stroke-width="8" stroke-linecap="round" />
            <line x1="50" y1="50" x2="86" y2="56" stroke="#475569" stroke-width="8" stroke-linecap="round" />
            <line x1="50" y1="50" x2="50" y2="88" stroke="#475569" stroke-width="8" stroke-linecap="round" />
            <circle cx="50" cy="50" r="12" fill="#1e293b" stroke="#3b82f6" stroke-width="2.5" />
          </g>
        </svg>
        <div id="odWheelVal" class="gauge-digital">50%</div>
      </div>

      <div class="stat"><div class="label">Laps</div><div id="odLapsVal" class="val">0</div></div>
      <div class="stat"><div class="label">Off-Track</div><div id="odOffVal" class="val">0</div></div>
      <div class="stat"><div class="label">Time</div><div id="odTimeVal" class="val">0.0s</div></div>

      <div class="gauge-card">
        <div class="gauge-title">Speed <span id="odRevBadge" class="od-rev-badge" style="display:none;">REV</span></div>
        <svg viewBox="0 0 120 76" width="76" height="44" aria-label="Overhead Speed">
          <path d="M 14 66 A 46 46 0 0 1 106 66" fill="none" stroke="#263042" stroke-width="10" stroke-linecap="round" />
          <path d="M 14 66 A 46 46 0 0 1 106 66" fill="none" stroke="url(#spdGrad)" stroke-width="8" stroke-linecap="round" opacity="0.9" />
          <g id="odSpeedNeedle" class="speed-needle" style="transform: rotate(-90deg);">
            <line x1="60" y1="66" x2="60" y2="22" stroke="#f8fafc" stroke-width="3.2" stroke-linecap="round" />
            <circle cx="60" cy="66" r="6" fill="#3b82f6" stroke="#f8fafc" stroke-width="2" />
          </g>
        </svg>
        <div id="odSpeedVal" class="gauge-digital">0%</div>
        <div id="odCapSub" class="gauge-sub">Cap 56%</div>
      </div>
    </div>

    <div class="controls" style="padding:7px 10px;">
      <div class="od-actions-row">
        <button id="odBtnStart" class="btn btn-start" onclick="odStartDrive()">Start</button>
        <button id="odBtnEstop" class="btn btn-stop" onclick="odToggleEstop()">E-STOP</button>
        <button id="odBtnReset" class="btn btn-restart" onclick="odPost('/api/overhead_drive/reset', {})">Reset</button>
        <button id="odBtnFinish" class="btn btn-pause" onclick="odFinishRun()">Finish</button>
        <button id="odBtnDownloadZip" class="btn btn-snap" disabled onclick="odDownloadZip()">⬇ Download ZIP</button>
      </div>
      <div class="hotkey-legend">
        <span><kbd>Enter</kbd> Start</span>
        <span><kbd>SPACE</kbd> E-STOP/Clear</span>
        <span><kbd>R</kbd> Reset</span>
        <span><kbd>ESC</kbd> Finish</span>
        <span><kbd>G</kbd> Gear (D/R)</span>
        <span><kbd>+</kbd>/<kbd>-</kbd> Speed Cap (±1%)</span>
        <span><kbd>X</kbd> 1x/2x (Sim)</span>
        <span><kbd>D</kbd> CW/CCW</span>
      </div>
    </div>
  </div>

  <script>
    let activeMode = 'simulator';
    let activeCategory = 'sim';
    let lastLiveMode = 'live:auto';
    let lastSimMode = 'simulator';
    let lastVideoMode = '';
    let simDirection = 'cw';
    let simSpeedMult = 1.0;
    let isRunning = false;
    let currentSpeedCap = 17.0;
    let currentCornerFloor = 14.8;
    let currentManualSpeed = 40.0;
    const heldKeys = new Set();
    let manualWs = null;
    let manualInFlight = false;
    let statusInFlight = false;
    let soundMuted = false;
    let countdownActive = false;
    let countdownTimers = [];
    let finishChimePlayed = false;
    let audioCtx = null;

    function getAudioCtx() {
      if (!audioCtx) {
        const AC = window.AudioContext || window.webkitAudioContext;
        if (AC) audioCtx = new AC();
      }
      if (audioCtx && audioCtx.state === 'suspended') {
        audioCtx.resume().catch(() => {});
      }
      return audioCtx;
    }

    function playTone(freq, durationMs, gainVal = 0.16, type = 'sine') {
      if (soundMuted) return;
      try {
        const ctx = getAudioCtx();
        if (!ctx) return;
        const osc = ctx.createOscillator();
        const g = ctx.createGain();
        osc.type = type;
        osc.frequency.value = freq;
        g.gain.setValueAtTime(gainVal, ctx.currentTime);
        g.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + durationMs / 1000);
        osc.connect(g);
        g.connect(ctx.destination);
        osc.start();
        osc.stop(ctx.currentTime + durationMs / 1000);
      } catch (e) {}
    }

    function playFinishChime() {
      if (soundMuted) return;
      playTone(587.3, 140, 0.18, 'triangle');
      setTimeout(() => playTone(784.0, 140, 0.18, 'triangle'), 140);
      setTimeout(() => playTone(1046.5, 360, 0.22, 'triangle'), 280);
      speakText('One minute complete!');
    }

    function speakText(text) {
      if (soundMuted || !('speechSynthesis' in window)) return;
      try {
        window.speechSynthesis.cancel();
        const u = new SpeechSynthesisUtterance(text);
        u.lang = 'en-US';
        u.rate = 1.15;
        u.pitch = 1.05;
        window.speechSynthesis.speak(u);
      } catch (e) {}
    }

    function toggleMute() {
      soundMuted = !soundMuted;
      const btn = document.getElementById('btnMute');
      btn.textContent = soundMuted ? '🔇 Muted' : '🔊 Sound';
      btn.classList.toggle('muted', soundMuted);
      if (soundMuted && 'speechSynthesis' in window) {
        window.speechSynthesis.cancel();
      }
    }

    function cancelCountdown() {
      countdownTimers.forEach(id => clearTimeout(id));
      countdownTimers = [];
      countdownActive = false;
      const ov = document.getElementById('countdownOverlay');
      if (ov) ov.classList.remove('active');
    }

    function setF1Lights(step) {
      const ov = document.getElementById('countdownOverlay');
      const txt = document.getElementById('countdownText');
      const b1 = document.getElementById('f1b1');
      const b2 = document.getElementById('f1b2');
      const b3 = document.getElementById('f1b3');
      ov.classList.add('active');
      txt.classList.remove('go');
      [b1, b2, b3].forEach(b => { b.className = 'f1-bulb'; });
      if (step === 3) {
        b1.classList.add('red'); txt.textContent = '3';
      } else if (step === 2) {
        b1.classList.add('red'); b2.classList.add('red'); txt.textContent = '2';
      } else if (step === 1) {
        b1.classList.add('red'); b2.classList.add('red'); b3.classList.add('red'); txt.textContent = '1';
      } else if (step === 0) {
        [b1, b2, b3].forEach(b => b.classList.add('green'));
        txt.textContent = 'GO!';
        txt.classList.add('go');
      }
    }

    let activeTab = 'live';
    let refTool = 'none';
    let refPickedPts = [];
    let refPickedGates = [];
    let refStatusInFlight = false;
    let refBrushDown = false;
    let refLastBrushTs = 0;
    let refIsRunning = false;
    let refDiscoveredCams = null;
    let refSeekDragging = false;
    let refLastExportId = null;
    let refAutoBusy = { corners: false, mask: false };
    let refAutoWarnTimer = { corners: null, mask: null };

    function _setCalFeedback(text, level = '') {
      const el = document.getElementById('refCalFeedback');
      if (!el) return;
      el.textContent = text;
      el.className = 'ref-cal-feedback' + (level ? ' ' + level : '');
    }

    async function refDownloadExport() {
      if (!refLastExportId) return;
      const safeId = String(refLastExportId).split(/[\\/]/).pop();
      const btn = document.getElementById('btnRefDownloadZip');
      const msgEl = document.getElementById('refStatusMsg');
      if (btn) btn.disabled = true;
      try {
        const res = await fetch(`/api/referee/exports/${encodeURIComponent(safeId)}/download`);
        if (!res.ok) {
          let detail = `HTTP ${res.status}`;
          try {
            const j = await res.json();
            if (j && j.detail) detail += `: ${j.detail}`;
          } catch (_) {}
          if (msgEl) msgEl.textContent = `Download ZIP failed (${detail})`;
          return;
        }
        const blob = await res.blob();
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `${safeId}.zip`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 1500);
        if (msgEl) msgEl.textContent = `Downloaded ${safeId}.zip`;
      } catch (e) {
        if (msgEl) msgEl.textContent = `Download ZIP failed: ${e}`;
      } finally {
        if (btn) btn.disabled = false;
      }
    }

    async function refRunAuto(kind) {
      if (refAutoBusy[kind]) return;
      // Clear any active manual tool highlight immediately
      if (refTool !== 'none') setRefTool('none');
      const isCorners = kind === 'corners';
      const btn = document.getElementById(isCorners ? 'btnAutoCorners' : 'btnAutoMask');
      const origLabel = isCorners ? 'Auto 4C' : 'Auto Mask';
      refAutoBusy[kind] = true;
      if (refAutoWarnTimer[kind]) {
        clearTimeout(refAutoWarnTimer[kind]);
        refAutoWarnTimer[kind] = null;
      }
      if (btn) {
        btn.classList.remove('mode-warn', 'mode-applied');
        btn.classList.add('mode-running');
        btn.textContent = isCorners ? 'Auto 4C...' : 'Auto Mask...';
      }
      _setCalFeedback(isCorners ? 'Running Auto 4C (ArUco 0-3)...' : 'Running Auto Track Mask...', 'info');

      try {
        await refPost(isCorners ? '/api/referee/auto_corners' : '/api/referee/auto_mask', {});
        // Give worker one loop tick (~350ms) to process and push updated status
        await new Promise(r => setTimeout(r, 380));
        const res = await fetch('/api/referee/status');
        const st = await res.json();
        const ok = isCorners ? (st.corners_mode === 'auto') : (st.mask_mode === 'auto');
        if (btn) {
          btn.classList.remove('mode-running');
          btn.textContent = origLabel;
          if (ok) {
            btn.classList.add('mode-applied');
          } else {
            btn.classList.add('mode-warn');
            refAutoWarnTimer[kind] = setTimeout(() => {
              btn.classList.remove('mode-warn');
            }, 3500);
          }
        }
        if (ok) {
          _setCalFeedback(
            st.last_message || (isCorners ? 'Auto 4C active (ArUco 0-3)' : 'Auto Mask active'),
            'ok'
          );
        } else {
          _setCalFeedback(
            st.last_message || (isCorners ? 'Auto 4C failed — use manual 2. 4C' : 'Auto Mask failed — use manual 3. Wand'),
            'warn'
          );
        }
      } catch (e) {
        if (btn) {
          btn.classList.remove('mode-running');
          btn.textContent = origLabel;
        }
        _setCalFeedback(`${origLabel} request failed`, 'warn');
      } finally {
        refAutoBusy[kind] = false;
        setTimeout(refreshRefereeStatus, 100);
      }
    }

    function _setRefStreamVisible(live) {
      const img = document.getElementById('refVideo');
      const ov = document.getElementById('refOfflineOverlay');
      if (img) {
        img.classList.toggle('live', !!live);
        if (live) {
          if (activeTab === 'referee' && !img.src.includes('/referee/video_feed')) {
            img.src = '/referee/video_feed?t=' + Date.now();
          }
        } else {
          img.removeAttribute('src');
        }
      }
      if (ov) ov.classList.toggle('hidden', !!live);
    }

    async function loadRefereeCameras() {
      if (refDiscoveredCams !== null) return;
      try {
        const res = await fetch('/api/referee/cameras');
        const data = await res.json();
        refDiscoveredCams = data.cameras || [];
      } catch (e) {
        refDiscoveredCams = [
          { index: 0, name: 'USB Webcam 0' },
          { index: 1, name: 'USB Webcam 1' },
        ];
      }
    }

    function refClearStep() {
      const step = document.getElementById('refClearStepSel').value;
      if (step) refPost('/api/referee/clear_step', { step });
    }

    function _detachMjpeg(img) {
      if (!img) return;
      if (img.getAttribute('src')) {
        img.src = '';
        img.removeAttribute('src');
      }
    }

    function showTab(name, btn) {
      activeTab = name;
      document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.getElementById('tab-' + name).classList.add('active');
      btn.classList.add('active');
      document.body.classList.toggle('referee-wide', name === 'referee' || name === 'overhead-drive');

      const liveImg = document.getElementById('liveVideo');
      if (name === 'live') {
        if (liveImg && !String(liveImg.getAttribute('src') || '').includes('/video_feed')) {
          liveImg.src = '/video_feed?t=' + Date.now();
        }
        refreshStatus();
      } else {
        _detachMjpeg(liveImg);
      }

      if (name === 'referee') {
        _setRefStreamVisible(refIsRunning);
        loadRefereeCameras().then(() => refreshRefereeStatus());
      } else {
        _detachMjpeg(document.getElementById('refVideo'));
      }
      if (name === 'overhead-drive') {
        _setOdStreamVisible(odIsRunning);
        refreshOverheadDriveStatus();
      } else {
        _detachMjpeg(document.getElementById('odVideo'));
        _detachMjpeg(document.getElementById('odFpvPipImg'));
      }
    }

    function showRefSubtab(name, btn) {
      document.querySelectorAll('.ref-subpanel').forEach(p => p.classList.remove('active'));
      document.querySelectorAll('.ref-subbtn').forEach(b => b.classList.remove('active'));
      document.getElementById('ref-sub-' + name).classList.add('active');
      btn.classList.add('active');
    }

    async function refPost(url, body) {
      try {
        const res = await fetch(url, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body || {})
        });
        const data = await res.json();
        setTimeout(refreshRefereeStatus, 120);
        return data;
      } catch (e) {
        return { ok: false };
      }
    }

    function refOnSourceChange() {
      if (refIsRunning) {
        refStartWorker();
      }
    }

    async function refStartWorker() {
      const src = document.getElementById('refSource').value;
      document.getElementById('refPerfMeta').textContent = 'CONNECTING...';
      await refPost('/api/referee/start', { source: src });
      await refApplyConfig();
      refIsRunning = true;
      _setRefStreamVisible(true);
    }

    function refStopWorker() {
      refIsRunning = false;
      _setRefStreamVisible(false);
      refPost('/api/referee/stop', {});
    }

    async function refStartRace() {
      if (!refIsRunning) {
        await refStartWorker();
      } else {
        await refApplyConfig();
      }
      await refPost('/api/referee/race/start', {});
    }

    async function refUploadVideo(input) {
      const file = input && input.files && input.files[0];
      if (!file) return;
      const msgEl = document.getElementById('refStatusMsg');
      if (msgEl) msgEl.textContent = `Uploading ${file.name}...`;
      const fd = new FormData();
      fd.append('file', file);
      try {
        const res = await fetch('/api/referee/upload_video', { method: 'POST', body: fd });
        const data = await res.json();
        if (!res.ok || !data.ok) {
          if (msgEl) msgEl.textContent = `Upload failed: ${data.detail || 'error'}`;
        } else {
          refIsRunning = true;
          _setRefStreamVisible(true);
          const srcSel = document.getElementById('refSource');
          if (srcSel) {
            srcSel.dataset.vids = '';
          }
          setTimeout(refreshRefereeStatus, 180);
        }
      } catch (e) {
        if (msgEl) msgEl.textContent = 'Upload failed: network error';
      } finally {
        input.value = '';
      }
    }

    function refOnVideoSeekInput(val) {
      refSeekDragging = true;
      const lbl = document.getElementById('refVideoFrameLbl');
      const sl = document.getElementById('refVideoSeek');
      if (lbl && sl) lbl.textContent = `${val}/${sl.max}`;
    }

    function refOnVideoSeekCommit(val) {
      refSeekDragging = false;
      refPost('/api/referee/video_seek', { frame: Number(val) });
    }

    function setRefTool(tool) {
      refTool = (refTool === tool) ? 'none' : tool;
      refPickedPts = [];
      refPickedGates = [];
      ['toolCorners', 'toolWand', 'toolErase', 'toolPaint', 'toolFinish', 'toolSectors', 'toolSampleA', 'toolSampleB'].forEach(id => {
        const el = document.getElementById(id);
        if (el) el.classList.remove('active-tool');
      });
      const map = {
        corners: ['toolCorners', 'Click 4 mat corners on RAW view: TL → TR → BR → BL'],
        wand: ['toolWand', 'Click inside the road surface to build Track Mask'],
        erase: ['toolErase', 'Click & drag to ERASE unwanted areas from Track Mask (click button again when done)'],
        paint: ['toolPaint', 'Click & drag to ADD areas to Track Mask (click button again when done)'],
        finish: ['toolFinish', 'Click 2 points across the track to set Shared Finish Line (auto-places S1-S3)'],
        sectors: ['toolSectors', 'Click 2 points per sector gate (S1, S2, S3 = 6 clicks)'],
        sampleA: ['toolSampleA', 'Click directly on Car A roof sticker'],
        sampleB: ['toolSampleB', 'Click directly on Car B roof sticker'],
      };
      if (refTool !== 'none' && map[refTool]) {
        const el = document.getElementById(map[refTool][0]);
        if (el) el.classList.add('active-tool');
        document.getElementById('refToolHint').textContent = map[refTool][1];
        _setCalFeedback(map[refTool][1], 'info');
        if (refTool === 'corners') {
          const bAuto = document.getElementById('btnAutoCorners');
          if (bAuto) bAuto.classList.remove('mode-applied', 'mode-warn');
          refPost('/api/referee/view_mode', { view_mode: 'raw' });
        } else {
          if (refTool === 'wand' || refTool === 'erase' || refTool === 'paint') {
            const bMask = document.getElementById('btnAutoMask');
            if (bMask) bMask.classList.remove('mode-applied', 'mode-warn');
          }
          refPost('/api/referee/view_mode', { view_mode: 'topdown' });
        }
      } else {
        document.getElementById('refToolHint').textContent = 'Mode: Passive Monitor';
        refPost('/api/referee/view_mode', { view_mode: 'topdown' });
      }
    }

    function _sendBrushEvent(ev) {
      const now = performance.now();
      if (now - refLastBrushTs < 45) return;
      refLastBrushTs = now;
      const stage = document.getElementById('refStage');
      const rect = stage.getBoundingClientRect();
      const x = ((ev.clientX - rect.left) / rect.width) * 640.0;
      const y = ((ev.clientY - rect.top) / rect.height) * 360.0;
      refPost('/api/referee/mask/brush', {
        x,
        y,
        radius: 24,
        erase: refTool === 'erase',
      });
    }

    function onRefMouseDown(ev) {
      if (refTool !== 'erase' && refTool !== 'paint') return;
      ev.preventDefault();
      refBrushDown = true;
      refLastBrushTs = 0;
      _sendBrushEvent(ev);
    }

    function onRefMouseMove(ev) {
      if (!refBrushDown) return;
      if (refTool !== 'erase' && refTool !== 'paint') return;
      ev.preventDefault();
      _sendBrushEvent(ev);
    }

    function onRefMouseUp() {
      if (refBrushDown) {
        refBrushDown = false;
        refPost('/api/referee/recompute_centerline', {});
      }
    }

    function onRefCanvasClick(ev) {
      if (refTool === 'none' || refTool === 'erase' || refTool === 'paint') return;
      const stage = document.getElementById('refStage');
      const rect = stage.getBoundingClientRect();
      const x = ((ev.clientX - rect.left) / rect.width) * 640.0;
      const y = ((ev.clientY - rect.top) / rect.height) * 360.0;

      if (refTool === 'corners') {
        refPickedPts.push([x, y]);
        document.getElementById('refToolHint').textContent = `Corners picked: ${refPickedPts.length}/4`;
        if (refPickedPts.length === 4) {
          refPost('/api/referee/corners', { corners: refPickedPts });
          setRefTool('none');
        }
      } else if (refTool === 'wand') {
        refPost('/api/referee/mask/magic_wand', { x, y, tolerance: 28.0 });
        setRefTool('none');
      } else if (refTool === 'finish') {
        refPickedPts.push([x, y]);
        document.getElementById('refToolHint').textContent = `Finish line points: ${refPickedPts.length}/2`;
        if (refPickedPts.length === 2) {
          refPost('/api/referee/shared_line', {
            gate: { p1: refPickedPts[0], p2: refPickedPts[1], label: 'Finish' },
            auto_sectors: true,
          });
          setRefTool('none');
        }
      } else if (refTool === 'sectors') {
        refPickedPts.push([x, y]);
        if (refPickedPts.length === 2) {
          const idx = refPickedGates.length + 1;
          refPickedGates.push({ p1: refPickedPts[0], p2: refPickedPts[1], label: 'S' + idx });
          refPickedPts = [];
          document.getElementById('refToolHint').textContent = `Sector gates: ${refPickedGates.length}/3`;
          if (refPickedGates.length === 3) {
            refPost('/api/referee/sectors', { gates: refPickedGates });
            setRefTool('none');
          }
        }
      } else if (refTool === 'sampleA') {
        refPost('/api/referee/sample_color', { car_id: 'Car A', x, y });
        setRefTool('none');
      } else if (refTool === 'sampleB') {
        refPost('/api/referee/sample_color', { car_id: 'Car B', x, y });
        setRefTool('none');
      }
    }

    function refApplyConfig() {
      const offPct = Number(document.getElementById('slOffThresh').value);
      const parallax = Number(document.getElementById('slParallax').value);
      const debounce = Number(document.getElementById('slDebounce').value);
      const hTol = Number(document.getElementById('slHueTol').value);
      document.getElementById('valOffThresh').textContent = offPct + '%';
      document.getElementById('valParallax').textContent = parallax + ' px';
      document.getElementById('valDebounce').textContent = String(debounce);
      document.getElementById('valHueTol').textContent = String(hTol);

      const participantMode = document.getElementById('refParticipantMode').value;
      const raceMode = document.getElementById('refRaceMode').value;
      const [winCond, winVal] = document.getElementById('refWinRule').value.split(':');
      const fgOnlyEl = document.getElementById('chkFgOnly');
      const recEl = document.getElementById('chkRecordRace');
      const toolB = document.getElementById('toolSampleB');
      if (toolB) toolB.style.display = participantMode === 'solo' ? 'none' : '';
      const cfg = {
        participant_mode: participantMode,
        race_mode: raceMode,
        win_condition: winCond,
        target_laps: winCond === 'laps' ? Number(winVal) : 3,
        race_duration_s: winCond === 'timed' ? Number(winVal) : 60.0,
        off_track_threshold_pct: offPct / 100.0,
        parallax_margin_px: parallax,
        off_track_debounce_frames: debounce,
        fg_only_single_car: fgOnlyEl ? fgOnlyEl.checked : false,
        record_race: recEl ? recEl.checked : true,
        h_tol: hTol,
      };
      return refPost('/api/referee/config', { config: cfg });
    }

    function refSaveProfile() {
      const name = (document.getElementById('refProfileName').value || 'default').trim();
      refPost('/api/referee/profile/save', { name });
    }

    function refLoadProfile() {
      const name = document.getElementById('refProfileList').value;
      if (name) refPost('/api/referee/profile/load', { name });
    }

    async function refreshRefereeStatus() {
      if (activeTab !== 'referee' || refStatusInFlight) return;
      refStatusInFlight = true;
      try {
        const res = await fetch('/api/referee/status');
        const st = await res.json();
        refIsRunning = !!st.running;
        _setRefStreamVisible(refIsRunning);
        const meta = document.getElementById('refPerfMeta');
        const stateTag = st.race_state && st.race_state !== 'IDLE' ? ` | ${st.race_state}` : '';
        meta.textContent = st.running
          ? `${st.source} | ${st.fps} FPS (${st.proc_ms}ms) | ${st.race_elapsed_s.toFixed(1)}s${stateTag}`
          : 'OFFLINE';

        const msgEl = document.getElementById('refStatusMsg');
        if (msgEl) msgEl.textContent = st.last_message || 'Ready';

        const expEl = document.getElementById('refExportBadge');
        const cleanExportId = st.last_export_id
          ? String(st.last_export_id).split(/[\\/]/).pop()
          : null;
        if (expEl && cleanExportId !== refLastExportId) {
          refLastExportId = cleanExportId;
          if (cleanExportId) {
            expEl.innerHTML = `<span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">📁 ${cleanExportId}</span>` +
              `<button id="btnRefDownloadZip" class="ref-btn accent" style="flex:0 0 auto;padding:4px 8px;" onclick="refDownloadExport()">⬇ Download ZIP</button>`;
            expEl.style.display = 'flex';
          } else {
            expEl.innerHTML = '';
            expEl.style.display = 'none';
          }
        }

        // Mutually exclusive Auto vs Manual mode highlights (skip while Auto request is in-flight)
        const btnAuto4c = document.getElementById('btnAutoCorners');
        const btnMan4c = document.getElementById('toolCorners');
        const btnAutoM = document.getElementById('btnAutoMask');
        const btnManM = document.getElementById('toolWand');
        if (!refAutoBusy.corners) {
          if (btnAuto4c) btnAuto4c.classList.toggle('mode-applied', st.corners_mode === 'auto');
          if (btnMan4c) btnMan4c.classList.toggle('mode-applied', st.corners_mode === 'manual');
        }
        if (!refAutoBusy.mask) {
          if (btnAutoM) btnAutoM.classList.toggle('mode-applied', st.mask_mode === 'auto');
          if (btnManM) btnManM.classList.toggle('mode-applied', st.mask_mode === 'manual');
        }

        // Update compact calibration readiness dots
        const setDot = (id, ok) => {
          const el = document.getElementById(id);
          if (el) el.style.color = ok ? 'var(--accent)' : 'var(--muted)';
        };
        setDot('rdBg', !!st.has_bg);
        setDot('rd4c', !!st.has_homography);
        setDot('rdMask', !!st.has_mask);
        setDot('rdCl', !!st.has_centerline);
        setDot('rdSec', (st.sector_count || 0) >= 3);
        setDot('rdCol', (st.sampled_cars || []).length > 0 || st.participant_mode === 'solo');

        const winEl = document.getElementById('refWinnerBanner');
        if (st.winner) {
          winEl.textContent = `🏆 ${st.win_reason || ('Winner: ' + st.winner)}`;
          winEl.classList.add('show');
        } else {
          winEl.classList.remove('show');
        }

        const board = document.getElementById('refScoreboard');
        const cars = st.cars || {};
        const isSolo = (st.participant_mode || 'head_to_head') === 'solo';
        const toolB = document.getElementById('toolSampleB');
        if (toolB) toolB.style.display = isSolo ? 'none' : '';
        const ids = Object.keys(cars).sort().filter(cid => !isSolo || cid === 'Car A');
        if (ids.length > 0) {
          board.innerHTML = ids.map(cid => {
            const c = cars[cid];
            const best = c.best_lap_s != null ? c.best_lap_s.toFixed(2) + 's' : '--';
            const last = c.last_lap_s != null ? c.last_lap_s.toFixed(2) + 's' : '--';
            const lpmVal = c.final_lpm != null ? c.final_lpm : (c.lpm || 0);
            const lpmTxt = Number(lpmVal).toFixed(2);
            const offPct = Math.round((c.off_track_pct || 0) * 100);
            const evs = c.foul_events || [];
            const lastFoul = evs.length ? evs[evs.length - 1] : null;
            const foulSub = lastFoul
              ? `Last: ${lastFoul.foul_type} @${Number(lastFoul.race_elapsed_s).toFixed(1)}s`
              : `${c.status} (${offPct}% out)`;
            return `<div class="ref-car-card ${c.is_off_track ? 'offtrack' : ''}">
              <div>
                <div class="ref-car-title">${cid} · L${c.laps} · ${lpmTxt} LPM</div>
                <div class="ref-car-meta">Last: ${last} | Best: ${best} | S:${c.sectors_visited}/3</div>
              </div>
              <div style="text-align:right">
                <div style="font-weight:700; color:${c.fouls > 0 ? 'var(--danger)' : 'var(--accent)'}">Fouls: ${c.fouls}</div>
                <div class="ref-car-meta">${foulSub}</div>
              </div>
            </div>`;
          }).join('');
        }

        const sel = document.getElementById('refProfileList');
        const profs = st.profiles || [];
        if (sel && sel.options.length !== profs.length) {
          sel.innerHTML = profs.length
            ? profs.map(p => `<option value="${p}">${p}</option>`).join('')
            : '<option value="">(no saved profiles)</option>';
        }

        // Populate Synthetic, discovered USB cameras, and user-uploaded videos (no pre-loaded samples)
        const srcSel = document.getElementById('refSource');
        const vids = st.videos || [];
        const cams = refDiscoveredCams || [
          { index: 0, name: 'USB Webcam 0' },
          { index: 1, name: 'USB Webcam 1' },
        ];
        const sig = cams.map(c => `${c.index}:${c.name}`).join(',') + '||' + vids.join('|');
        if (srcSel && srcSel.dataset.vids !== sig) {
          const prevVal = srcSel.value;
          srcSel.dataset.vids = sig;
          let opts = '<option value="synthetic">Synthetic Overhead Sim</option>';
          cams.forEach(c => {
            opts += `<option value="usb:${c.index}">${c.name} (${c.index})</option>`;
          });
          vids.forEach(v => {
            opts += `<option value="upload:${v}">Uploaded: ${v}</option>`;
          });
          srcSel.innerHTML = opts;
          if (st.running && st.source && Array.from(srcSel.options).some(o => o.value === st.source)) {
            srcSel.value = st.source;
          } else if (prevVal && Array.from(srcSel.options).some(o => o.value === prevVal)) {
            srcSel.value = prevVal;
          }
        }

        const vidCtrls = document.getElementById('refVideoCtrls');
        if (vidCtrls) {
          const isVid = !!(st.running && st.source && (st.source.startsWith('upload:') || st.source.startsWith('video:')));
          vidCtrls.style.display = isVid ? 'flex' : 'none';
          const pBtn = document.getElementById('btnRefPause');
          if (pBtn) pBtn.textContent = st.video_paused ? '▶ Play' : '⏸ Pause';
          const seekEl = document.getElementById('refVideoSeek');
          const lblEl = document.getElementById('refVideoFrameLbl');
          const tot = Math.max(1, Number(st.video_total_frames || 0));
          const cur = Math.max(0, Number(st.video_frame || 0));
          if (seekEl && !refSeekDragging) {
            seekEl.max = String(Math.max(0, tot - 1));
            seekEl.value = String(Math.min(cur, Math.max(0, tot - 1)));
          }
          if (lblEl && !refSeekDragging) {
            lblEl.textContent = `${cur}/${tot}`;
          }
        }
      } catch (e) {} finally {
        refStatusInFlight = false;
      }
    }
    setInterval(refreshRefereeStatus, 300);

    // ------------------------------------------------------------------
    // Overhead Drive Tab Logic (Issue #3 — Cockpit & PiP)
    // ------------------------------------------------------------------
    let odIsRunning = false;
    let odMode = 'sim';
    let odFsmState = 'IDLE';
    let odDirection = 'cw';
    let odGear = 'D';
    let odSimMult = 1;
    let odLastExportId = null;
    let odExportReady = false;
    let odStatusInFlight = false;

    function _setOdStreamVisible(live) {
      const img = document.getElementById('odVideo');
      const pipImg = document.getElementById('odFpvPipImg');
      const ov = document.getElementById('odOfflineOverlay');
      const fpvStreamOn = !!(document.getElementById('odChkFpvStream') && document.getElementById('odChkFpvStream').checked);
      if (img) {
        img.classList.toggle('live', !!live);
        if (live) {
          if (activeTab === 'overhead-drive' && !String(img.getAttribute('src') || '').includes('/overhead_drive/video_feed')) {
            img.src = '/overhead_drive/video_feed?t=' + Date.now();
          }
        } else {
          _detachMjpeg(img);
        }
      }
      if (pipImg) {
        if (live && activeTab === 'overhead-drive' && fpvStreamOn) {
          if (!String(pipImg.getAttribute('src') || '').includes('/overhead_drive/fpv_pip_feed')) {
            pipImg.src = '/overhead_drive/fpv_pip_feed?t=' + Date.now();
          }
        } else {
          _detachMjpeg(pipImg);
        }
      }
      if (ov) ov.classList.toggle('hidden', !!live);
    }

    function odTogglePip() {
      const box = document.getElementById('odPipBox');
      const btn = document.getElementById('odPipToggle');
      if (!box) return;
      const min = box.classList.toggle('minimized');
      if (btn) btn.textContent = min ? '+' : '—';
    }

    async function odPost(url, body) {
      try {
        const res = await fetch(url, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body || {}),
        });
        const data = await res.json();
        setTimeout(refreshOverheadDriveStatus, 100);
        return data;
      } catch (e) {
        return { ok: false };
      }
    }

    function odSyncModeUi(modeOverride) {
      const mode = modeOverride || odMode;
      odMode = mode;
      const isLive = mode === 'live';
      const bSim = document.getElementById('odBtnModeSim');
      const bLive = document.getElementById('odBtnModeLive');
      const bMult = document.getElementById('odBtnSpeedMult');
      if (bSim) bSim.classList.toggle('mode-applied', !isLive);
      if (bLive) bLive.classList.toggle('mode-applied', isLive);
      if (bMult) {
        bMult.style.display = isLive ? 'none' : '';
        bMult.textContent = `[X] ${odSimMult}x`;
        bMult.classList.toggle('mode-applied', !isLive && odSimMult >= 2);
      }
      const camRow = document.getElementById('odCamRow');
      if (camRow) camRow.style.display = isLive ? 'flex' : 'none';
      if (isLive) odPopulateCameras();
      const row = document.getElementById('odLatencyRow');
      const sl = document.getElementById('odSlLatency');
      if (row) {
        row.style.opacity = isLive ? '0.38' : '1';
        row.style.pointerEvents = isLive ? 'none' : '';
      }
      if (sl) sl.disabled = isLive;
    }

    function odSyncGearUi(gearOverride, fsmOverride) {
      const g = (String(gearOverride || odGear).toUpperCase() === 'R') ? 'R' : 'D';
      odGear = g;
      const isRev = g === 'R';
      const fsm = fsmOverride || odFsmState;
      const locked = fsm === 'DRIVING' || fsm === 'SAFETY_PAUSE';
      const sh = document.getElementById('odGearShifter');
      const bD = document.getElementById('odBtnGearD');
      const bR = document.getElementById('odBtnGearR');
      const revBadge = document.getElementById('odRevBadge');
      if (sh) {
        sh.classList.toggle('gear-d', !isRev);
        sh.classList.toggle('gear-r', isRev);
        sh.classList.toggle('locked', locked);
      }
      if (bD) bD.classList.toggle('active-d', !isRev);
      if (bR) bR.classList.toggle('active-r', isRev);
      if (revBadge) revBadge.style.display = isRev ? 'inline-block' : 'none';
    }

    function odSyncSlidersFromCfg(cfg) {
      if (!cfg) return;
      const slCap = document.getElementById('odSlSpeedCap');
      const slLa = document.getElementById('odSlLookahead');
      const slGain = document.getElementById('odSlGain');
      const slLat = document.getElementById('odSlLatency');
      if (slCap && cfg.speed_cap != null) {
        const cap = Math.round(Number(cfg.speed_cap));
        slCap.value = String(cap);
        document.getElementById('odValSpeedCap').textContent = cap + '%';
        document.getElementById('odCapSub').textContent = 'Cap ' + cap + '%';
      }
      if (slLa && cfg.lookahead_px != null) {
        const la = Math.round(Number(cfg.lookahead_px));
        slLa.value = String(la);
        document.getElementById('odValLookahead').textContent = la + ' px';
      }
      if (slGain && cfg.steering_gain != null) {
        const gn = Number(cfg.steering_gain);
        slGain.value = gn.toFixed(2);
        document.getElementById('odValGain').textContent = gn.toFixed(2);
      }
      if (slLat && cfg.sim_latency_ms != null) {
        const lat = Math.round(Number(cfg.sim_latency_ms));
        slLat.value = String(lat);
        document.getElementById('odValLatency').textContent = lat + ' ms';
      }
    }

    async function odSetGear(gear) {
      const target = String(gear).toUpperCase() === 'R' ? 'R' : 'D';
      const data = await odPost('/api/overhead_drive/config', { config: { gear: target } });
      if (data && data.rejected) {
        const msgEl = document.getElementById('odStatusMsg');
        if (msgEl && data.message) {
          msgEl.textContent = data.message;
          msgEl.className = 'ref-cal-feedback warn';
        }
        return data;
      }
      if (data && data.config) {
        odSyncGearUi(data.config.gear || target, odFsmState);
        if (data.config.direction) {
          odDirection = data.config.direction === 'ccw' ? 'ccw' : 'cw';
          const btnCw = document.getElementById('odBtnCw');
          const btnCcw = document.getElementById('odBtnCcw');
          if (btnCw) btnCw.classList.toggle('mode-applied', odDirection === 'cw');
          if (btnCcw) btnCcw.classList.toggle('mode-applied', odDirection === 'ccw');
        }
        odSyncSlidersFromCfg(data.config);
      }
      return data;
    }

    function odResetDefaults() {
      const isSim = odMode === 'sim';
      const isRev = odGear === 'R';
      if (isSim) {
        document.getElementById('odSlSpeedCap').value = isRev ? '46' : '56';
        document.getElementById('odSlLookahead').value = isRev ? '34' : '44';
        document.getElementById('odSlGain').value = isRev ? '1.05' : '1.70';
        document.getElementById('odSlLatency').value = '150';
      } else {
        document.getElementById('odSlSpeedCap').value = isRev ? '17' : '16';
        document.getElementById('odSlLookahead').value = isRev ? '70' : '75';
        document.getElementById('odSlGain').value = isRev ? '0.60' : '0.65';
        document.getElementById('odSlLatency').value = '150';
      }
      odApplyConfig();
    }

    async function odPopulateCameras() {
      const sel = document.getElementById('odCamSel');
      if (!sel) return;
      await loadRefereeCameras();
      const cams = refDiscoveredCams || [
        { index: 0, name: 'USB Webcam 0' },
        { index: 1, name: 'USB Webcam 1' },
      ];
      const sig = cams.map(c => `${c.index}:${c.name}`).join(',');
      if (sel.dataset.cams !== sig) {
        sel.dataset.cams = sig;
        sel.innerHTML = cams.map(c => `<option value="${c.index}">Cam ${c.index}: ${c.name}</option>`).join('');
      }
    }

    function odSwitchLiveCamera(idx) {
      odPost('/api/overhead_drive/camera', { camera_index: Number(idx) });
    }

    async function odSwitchMode(mode) {
      odSyncModeUi(mode);
      const data = await odPost('/api/overhead_drive/connect', { mode });
      if (data.ok) {
        odIsRunning = true;
        _setOdStreamVisible(true);
        const cfg = data.config || {};
        odSyncGearUi(cfg.gear || 'D', 'IDLE');
        const slCap = document.getElementById('odSlSpeedCap');
        const slLa = document.getElementById('odSlLookahead');
        const slGain = document.getElementById('odSlGain');
        const slLat = document.getElementById('odSlLatency');
        if (slCap) slCap.value = mode === 'sim' ? '56' : '16';
        if (slLa && cfg.lookahead_px != null) slLa.value = String(Math.round(Number(cfg.lookahead_px)));
        if (slGain && cfg.steering_gain != null) slGain.value = Number(cfg.steering_gain).toFixed(2);
        if (slLat && cfg.sim_latency_ms != null) slLat.value = String(Math.round(Number(cfg.sim_latency_ms)));
        await odApplyConfig();
      }
    }

    function odToggleSimSpeed() {
      if (odMode !== 'sim') return;
      odSimMult = odSimMult >= 2 ? 1 : 2;
      odSyncModeUi('sim');
      odApplyConfig();
    }

    function odBumpSpeedCap(delta) {
      const sl = document.getElementById('odSlSpeedCap');
      if (!sl) return;
      const cur = Number(sl.value || 16);
      const next = Math.max(10, Math.min(100, Math.round(cur + delta)));
      sl.value = String(next);
      odApplyConfig();
    }

    async function odStartDrive() {
      if (!odIsRunning) {
        await odSwitchMode(odMode);
      }
      await odPost('/api/overhead_drive/start', {});
    }

    function odToggleEstop() {
      if (odFsmState === 'E_STOP') {
        odPost('/api/overhead_drive/clear_estop', {});
      } else {
        odPost('/api/overhead_drive/estop', { reason: 'Manual E-STOP' });
      }
    }

    async function odFinishRun() {
      await odPost('/api/overhead_drive/finish', {});
    }

    async function odDownloadZip() {
      if (!odExportReady || !odLastExportId) return;
      const safeId = String(odLastExportId).split(/[\\/]/).pop();
      const btn = document.getElementById('odBtnDownloadZip');
      const msgEl = document.getElementById('odStatusMsg');
      if (btn) btn.disabled = true;
      try {
        const res = await fetch(`/api/overhead_drive/exports/${encodeURIComponent(safeId)}/download`);
        if (!res.ok) {
          let detail = `HTTP ${res.status}`;
          try { const j = await res.json(); if (j && j.detail) detail += `: ${j.detail}`; } catch (_) {}
          if (msgEl) msgEl.textContent = `Download ZIP failed (${detail})`;
          return;
        }
        const blob = await res.blob();
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `${safeId}.zip`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 1500);
        if (msgEl) msgEl.textContent = `Downloaded ${safeId}.zip`;
      } catch (e) {
        if (msgEl) msgEl.textContent = `Download ZIP failed: ${e}`;
      } finally {
        if (btn) btn.disabled = !(odExportReady && odLastExportId);
      }
    }

    function odSetDirection(dir) {
      odDirection = dir === 'ccw' ? 'ccw' : 'cw';
      odApplyConfig();
    }

    function odJumpToCalibration() {
      const refTabBtn = Array.from(document.querySelectorAll('.tab-btn')).find(b => b.textContent.includes('Overhead Referee'));
      if (refTabBtn) showTab('referee', refTabBtn);
      const calBtn = document.getElementById('btnRefSubCal');
      if (calBtn) showRefSubtab('cal', calBtn);
    }

    function odApplyConfig() {
      const cap = Number(document.getElementById('odSlSpeedCap').value);
      const la = Number(document.getElementById('odSlLookahead').value);
      const gain = Number(document.getElementById('odSlGain').value);
      const lat = Number(document.getElementById('odSlLatency').value);
      const recFpv = !!document.getElementById('odChkRecFpv').checked;
      const fpvStream = !!(document.getElementById('odChkFpvStream') && document.getElementById('odChkFpvStream').checked);
      if (!fpvStream) {
        _detachMjpeg(document.getElementById('odFpvPipImg'));
      } else if (odIsRunning && activeTab === 'overhead-drive') {
        _setOdStreamVisible(true);
      }

      document.getElementById('odValSpeedCap').textContent = cap + '%';
      document.getElementById('odValLookahead').textContent = la + ' px';
      document.getElementById('odValGain').textContent = gain.toFixed(2);
      document.getElementById('odValLatency').textContent = lat + ' ms';
      document.getElementById('odCapSub').textContent = 'Cap ' + cap + '%';

      return odPost('/api/overhead_drive/config', {
        config: {
          speed_cap: cap,
          lookahead_px: la,
          steering_gain: gain,
          direction: odDirection,
          sim_latency_ms: lat,
          sim_speed_mult: odMode === 'sim' ? odSimMult : 1,
          record_fpv_video: recFpv,
          fpv_stream_enabled: fpvStream,
        },
      });
    }

    async function refreshOverheadDriveStatus() {
      if (activeTab !== 'overhead-drive' || odStatusInFlight) return;
      odStatusInFlight = true;
      try {
        const res = await fetch('/api/overhead_drive/status');
        const st = await res.json();
        odIsRunning = !!st.running;
        odFsmState = st.fsm_state || 'IDLE';
        odDirection = st.direction || 'cw';
        odSyncGearUi(st.gear || (st.config && st.config.gear) || 'D', odFsmState);
        if (st.running && st.mode) {
          odSimMult = Number(st.sim_speed_mult || 1);
          odSyncModeUi(st.mode);
        }
        _setOdStreamVisible(odIsRunning);

        const meta = document.getElementById('odPerfMeta');
        meta.textContent = st.running
          ? `${st.mode.toUpperCase()} | ${odGear} | ${st.control_fps} Hz | ${Number(st.vision_latency_ms || 0).toFixed(0)}ms`
          : 'OFFLINE';

        const hint = document.getElementById('odStageHint');
        if (hint) {
          hint.textContent = st.fsm_state === 'DRIVING'
            ? `DRIVING [${odGear}] (${odDirection.toUpperCase()}) | ${Number(st.lpm || 0).toFixed(1)} LPM | Owner: ${st.control_owner}`
            : st.stop_reason
              ? `${st.fsm_state}: ${st.stop_reason}`
              : `Mode: ${st.fsm_state} [${odGear}] — Verify ${odDirection.toUpperCase()} arrows, press Enter to Start`;
        }

        // 5 KPIs: Steering, Laps, Off-Track, Time, Speed
        const whl = Number(st.commanded_wheel ?? 50);
        const spd = Number(st.commanded_speed ?? 0);
        const deg = ((whl - 50.0) / 50.0) * 65.0;
        const wg = document.getElementById('odSteerWheelG');
        if (wg) wg.style.transform = `rotate(${deg.toFixed(1)}deg)`;
        document.getElementById('odWheelVal').textContent = Math.round(whl) + '%';

        const ndl = document.getElementById('odSpeedNeedle');
        if (ndl) {
          const ndeg = -90.0 + (Math.max(0, Math.min(100, Math.abs(spd))) / 100.0) * 180.0;
          ndl.style.transform = `rotate(${ndeg.toFixed(1)}deg)`;
        }
        const spdEl = document.getElementById('odSpeedVal');
        if (spdEl) {
          const capNow = st.config && st.config.speed_cap != null ? Math.round(Number(st.config.speed_cap)) : null;
          if (odGear === 'R') {
            spdEl.textContent = (spd < 0 ? spd.toFixed(1) : '0.0') + '%';
            spdEl.style.color = '#fbbf24';
          } else {
            spdEl.textContent = Math.round(spd) + '%';
            spdEl.style.color = '';
          }
          if (capNow !== null) {
            document.getElementById('odCapSub').textContent = (odGear === 'R' ? 'REV Cap ' : 'Cap ') + capNow + '%';
          }
        }

        document.getElementById('odLapsVal').textContent = String(st.laps ?? 0);
        document.getElementById('odOffVal').textContent = String(st.off_track_events ?? 0);
        document.getElementById('odTimeVal').textContent = Number(st.elapsed_s ?? 0).toFixed(1) + 's';

        const badge = document.getElementById('odFsmBadge');
        if (badge) {
          badge.textContent = st.fsm_state || 'IDLE';
          badge.className = 'badge' + (
            st.fsm_state === 'DRIVING' ? ' live'
            : st.fsm_state === 'SAFETY_PAUSE' ? ' paused' : ''
          );
          if (st.fsm_state === 'E_STOP') {
            badge.style.color = '#fecaca';
            badge.style.borderColor = 'var(--danger)';
            badge.style.background = 'rgba(239,68,68,0.22)';
          } else {
            badge.style.color = '';
            badge.style.borderColor = '';
            badge.style.background = '';
          }
        }

        // Action button states
        const btnStart = document.getElementById('odBtnStart');
        const btnEstop = document.getElementById('odBtnEstop');
        const btnDl = document.getElementById('odBtnDownloadZip');
        if (btnStart) btnStart.disabled = st.fsm_state === 'DRIVING' || st.fsm_state === 'E_STOP';
        if (btnEstop) btnEstop.textContent = st.fsm_state === 'E_STOP' ? 'Clear E-STOP' : 'E-STOP';

        odExportReady = !!st.export_ready;
        odLastExportId = st.last_export_id || null;
        if (btnDl) btnDl.disabled = !(odExportReady && odLastExportId);

        const btnCw = document.getElementById('odBtnCw');
        const btnCcw = document.getElementById('odBtnCcw');
        if (btnCw) btnCw.classList.toggle('mode-applied', odDirection === 'cw');
        if (btnCcw) btnCcw.classList.toggle('mode-applied', odDirection === 'ccw');

        const calPill = document.getElementById('odCalPill');
        if (calPill) {
          calPill.textContent = st.has_calibration ? '● Cal: Ready' : '● Cal: Required';
          calPill.style.color = st.has_calibration ? 'var(--accent)' : 'var(--warn)';
        }

        const fpvEl = document.getElementById('odFpvStatus');
        if (fpvEl) {
          const fpvTxt = st.fpv_recording_status || st.fpv_status || 'OFF';
          fpvEl.textContent = fpvTxt;
          fpvEl.style.color = st.fpv_recording ? 'var(--accent)'
            : (fpvTxt !== 'OFF' ? 'var(--warn)' : 'var(--muted)');
        }

        const msgEl = document.getElementById('odStatusMsg');
        if (msgEl) {
          msgEl.textContent = st.last_message || 'Ready';
          msgEl.className = 'ref-cal-feedback' + (
            st.fsm_state === 'E_STOP' || st.fsm_state === 'SAFETY_PAUSE' ? ' warn'
            : st.fsm_state === 'DRIVING' ? ' ok' : ''
          );
        }
      } catch (e) {} finally {
        odStatusInFlight = false;
      }
    }
    setInterval(refreshOverheadDriveStatus, 260);

    // Full scoped keyboard shortcuts strictly for Overhead Drive tab
    window.addEventListener('keydown', (e) => {
      if (activeTab !== 'overhead-drive') return;
      if (e.ctrlKey || e.altKey || e.metaKey) return;
      const tag = (document.activeElement && document.activeElement.tagName || '').toUpperCase();
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;

      const code = e.code || '';
      const key = (e.key || '').toLowerCase();
      if (code === 'Space' || key === ' ') {
        e.preventDefault();
        e.stopPropagation();
        if (document.activeElement && document.activeElement.blur) document.activeElement.blur();
        odToggleEstop();
      } else if (code === 'Enter' || key === 'enter') {
        e.preventDefault();
        e.stopPropagation();
        if (document.activeElement && document.activeElement.blur) document.activeElement.blur();
        // Enter starts ONLY from IDLE (never bypasses latched E_STOP!)
        if (odFsmState === 'IDLE') odStartDrive();
      } else if (code === 'KeyR' || key === 'r') {
        e.preventDefault();
        e.stopPropagation();
        odPost('/api/overhead_drive/reset', {});
      } else if (code === 'Escape' || key === 'escape') {
        e.preventDefault();
        e.stopPropagation();
        odFinishRun();
      } else if (key === '+' || key === '=' || code === 'NumpadAdd') {
        e.preventDefault();
        e.stopPropagation();
        odBumpSpeedCap(+1);
      } else if (key === '-' || key === '_' || code === 'NumpadSubtract') {
        e.preventDefault();
        e.stopPropagation();
        odBumpSpeedCap(-1);
      } else if (code === 'KeyX' || key === 'x') {
        e.preventDefault();
        e.stopPropagation();
        if (odMode === 'sim') odToggleSimSpeed();
      } else if (code === 'KeyD' || key === 'd') {
        e.preventDefault();
        e.stopPropagation();
        if (odFsmState === 'IDLE' || odFsmState === 'E_STOP') {
          odSetDirection(odDirection === 'cw' ? 'ccw' : 'cw');
        }
      } else if (code === 'KeyG' || key === 'g') {
        e.preventDefault();
        e.stopPropagation();
        odSetGear(odGear === 'R' ? 'D' : 'R');
      }
    }, true);

    function showToast(msg) {
      const el = document.getElementById('toast');
      el.textContent = msg;
      el.classList.add('show');
      setTimeout(() => {
        if (el.textContent === msg) {
          el.textContent = '';
          el.classList.remove('show');
        }
      }, 2500);
    }

    function updateHotkeyLegend(mode) {
      const el = document.getElementById('hotkeyLegend');
      el.style.display = 'flex';
      if (mode === 'live:manual') {
        el.innerHTML =
          '<span><kbd>W/A/S/D</kbd> Drive</span>' +
          '<span><kbd>+</kbd>/<kbd>-</kbd> Speed ±10%</span>' +
          '<span><kbd>1</kbd>-<kbd>0</kbd> Speed 10-100%</span>' +
          '<span><kbd>P</kbd> Snapshot</span>' +
          '<span><kbd>O</kbd> Overlay</span>' +
          '<span><kbd>SPACE</kbd> E-Stop</span>';
      } else if (mode === 'live:auto') {
        el.innerHTML =
          '<span><kbd>SPACE</kbd> E-Stop</span>' +
          '<span><kbd>R</kbd> Restart</span>' +
          '<span><kbd>P</kbd> Snapshot</span>' +
          '<span><kbd>O</kbd> Overlay</span>' +
          '<span><kbd>+</kbd>/<kbd>-</kbd> Cap ±1%</span>' +
          '<span><kbd>M</kbd> Mute</span>';
      } else if (mode.startsWith('video:')) {
        el.innerHTML =
          '<span><kbd>SPACE</kbd> Pause</span>' +
          '<span><kbd>R</kbd> Restart</span>' +
          '<span><kbd>P</kbd> Snapshot</span>' +
          '<span><kbd>M</kbd> Mute</span>' +
          '<span><kbd>ESC</kbd> Stop</span>';
      } else {
        const isReal = mode === 'simulator:pink_realistic' || mode === 'simulator:white_realistic';
        el.innerHTML =
          '<span><kbd>1</kbd>-<kbd>5</kbd> Tracks</span>' +
          (isReal ? '<span><kbd>D</kbd> CW/CCW</span>' : '') +
          '<span><kbd>X</kbd> 1x/2x</span>' +
          '<span><kbd>SPACE</kbd> Pause</span>' +
          '<span><kbd>R</kbd> Restart</span>' +
          '<span><kbd>P</kbd> Snapshot</span>' +
          '<span><kbd>ESC</kbd> Stop</span>';
      }
    }

    async function setModeDirect(mode, autoRestart = false) {
      cancelCountdown();
      if (document.activeElement) document.activeElement.blur();
      activeMode = mode;
      if (mode.startsWith('live:')) lastLiveMode = mode;
      else if (mode.startsWith('simulator')) lastSimMode = mode;
      else if (mode.startsWith('video:')) lastVideoMode = mode;
      heldKeys.clear();
      updatePadHighlights();
      await fetch('/api/mode', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mode })
      });
      if (autoRestart) {
        await fetch('/api/start', { method: 'POST' });
      }
      refreshStatus();
    }

    function selectCategory(cat) {
      activeCategory = cat;
      if (cat === 'drive') {
        setModeDirect(lastLiveMode);
      } else if (cat === 'sim') {
        setModeDirect(lastSimMode);
      } else if (cat === 'video') {
        const sel = document.getElementById('videoSelect');
        const target = lastVideoMode || (sel.options.length > 0 ? ('video:' + sel.options[0].value) : '');
        if (target) {
          setModeDirect(target);
        } else {
          const catIds = { drive: 'catDrive', sim: 'catSim', video: 'catVideo' };
          ['drive', 'sim', 'video'].forEach(c => {
            const btn = document.getElementById(catIds[c]);
            if (btn) btn.classList.toggle('active', c === 'video');
          });
          document.getElementById('subDrive').style.display = 'none';
          document.getElementById('subSim').style.display = 'none';
          document.getElementById('subVideo').style.display = 'flex';
          showToast('No .mp4 videos in data/ yet — click + Upload MP4');
        }
      }
    }

    function selectRecordedVideo() {
      const sel = document.getElementById('videoSelect');
      if (sel.value) {
        setModeDirect('video:' + sel.value);
      }
    }

    async function uploadNewVideo(inputEl) {
      const file = inputEl.files && inputEl.files[0];
      if (!file) return;
      const fd = new FormData();
      fd.append('file', file);
      showToast('Uploading ' + file.name + '...');
      try {
        const res = await fetch('/api/upload_video', { method: 'POST', body: fd });
        const data = await res.json();
        if (!res.ok) {
          showToast('Upload failed: ' + (data.detail || res.statusText));
          return;
        }
        showToast('Uploaded ' + data.filename);
        await setModeDirect('video:' + data.filename);
      } catch (e) {
        showToast('Upload error');
      } finally {
        inputEl.value = '';
      }
    }

    async function toggleSimDirection() {
      const nextDir = simDirection === 'cw' ? 'ccw' : 'cw';
      simDirection = nextDir;
      const wasRunning = isRunning;
      await fetch('/api/options', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sim_direction: nextDir })
      });
      showToast('Direction: ' + nextDir.toUpperCase());
      if (wasRunning) {
        await setModeDirect(activeMode, true);
      } else {
        refreshStatus();
      }
    }

    async function toggleSimSpeed() {
      const nextMult = simSpeedMult < 1.5 ? 2.0 : 1.0;
      simSpeedMult = nextMult;
      await fetch('/api/options', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sim_speed_mult: nextMult })
      });
      showToast('Simulator Speed: ' + nextMult + 'x');
      refreshStatus();
    }

    function onCapInput() {
      const val = parseFloat(document.getElementById('speedCapSlider').value);
      if (activeMode === 'live:manual') {
        currentManualSpeed = val || 40.0;
        document.getElementById('capVal').textContent = Math.round(currentManualSpeed) + '%';
      } else {
        currentSpeedCap = val || 17.0;
        document.getElementById('capVal').textContent = Math.round(currentSpeedCap) + '%';
      }
    }

    function formatFloorLabel(pct) {
      const raw = Math.max(0, Math.min(255, Math.round(128 + (pct / 100.0) * 127)));
      return pct.toFixed(1) + '% (0x' + raw.toString(16).toUpperCase().padStart(2, '0') + ')';
    }

    function onFloorInput() {
      const el = document.getElementById('cornerFloorSlider');
      if (!el) return;
      const val = parseFloat(el.value);
      currentCornerFloor = Number.isFinite(val) ? Math.round(val * 10) / 10 : 14.8;
      document.getElementById('floorVal').textContent = formatFloorLabel(currentCornerFloor);
    }

    async function updateOptions() {
      onCapInput();
      onFloorInput();
      if (document.activeElement) document.activeElement.blur();
      await fetch('/api/options', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          show_overlay: document.getElementById('chkOverlay').checked,
          record_live: document.getElementById('chkRecord').checked,
          speed_cap: currentSpeedCap,
          corner_floor: currentCornerFloor,
          manual_speed: currentManualSpeed
        })
      });
    }

    async function startRace() {
      if (document.activeElement) document.activeElement.blur();
      if (isRunning || countdownActive) return;
      finishChimePlayed = false;

      // Option A: 3-2-1-GO countdown in Simulator & Live Autonomous (skip in Manual)
      if (activeMode === 'live:manual') {
        await fetch('/api/start', { method: 'POST' });
        refreshStatus();
        return;
      }

      countdownActive = true;
      document.getElementById('btnStart').disabled = true;
      document.getElementById('btnStop').disabled = false;
      getAudioCtx();

      setF1Lights(3); playTone(440, 140, 0.16); speakText('3');
      countdownTimers.push(setTimeout(() => {
        if (!countdownActive) return;
        setF1Lights(2); playTone(440, 140, 0.16); speakText('2');
      }, 1000));
      countdownTimers.push(setTimeout(() => {
        if (!countdownActive) return;
        setF1Lights(1); playTone(440, 140, 0.16); speakText('1');
      }, 2000));
      countdownTimers.push(setTimeout(async () => {
        if (!countdownActive) return;
        setF1Lights(0); playTone(880, 280, 0.22); speakText('Go!');
        await fetch('/api/start', { method: 'POST' });
        refreshStatus();
        countdownTimers.push(setTimeout(() => cancelCountdown(), 450));
      }, 3000));
    }

    async function togglePause() {
      await fetch('/api/pause', { method: 'POST' });
      refreshStatus();
    }

    async function restartRace() {
      if (document.activeElement) document.activeElement.blur();
      cancelCountdown();
      heldKeys.clear();
      await fetch('/api/stop', { method: 'POST' });
      isRunning = false;
      await refreshStatus();
      startRace();
    }

    async function adjustSpeedCap(delta) {
      if (!activeMode.startsWith('live:')) return;
      const slider = document.getElementById('speedCapSlider');
      if (activeMode === 'live:manual') {
        const next = Math.max(10, Math.min(100, Math.round(currentManualSpeed + delta)));
        currentManualSpeed = next;
        slider.min = '10';
        slider.max = '100';
        slider.value = next;
        document.getElementById('capVal').textContent = next + '%';
        await updateOptions();
        showToast('Manual Speed: ' + next + '%');
      } else {
        const next = Math.max(5, Math.min(40, Math.round(currentSpeedCap + delta)));
        currentSpeedCap = next;
        slider.min = '5';
        slider.max = '40';
        slider.value = next;
        document.getElementById('capVal').textContent = next + '%';
        await updateOptions();
        showToast('Speed Cap: ' + next + '%');
      }
    }

    async function stopRace() {
      cancelCountdown();
      heldKeys.clear();
      await fetch('/api/stop', { method: 'POST' });
      refreshStatus();
    }

    async function emergencyStop() {
      cancelCountdown();
      heldKeys.clear();
      await fetch('/api/emergency_stop', { method: 'POST' });
      showToast('EMERGENCY STOP TRIGGERED');
      refreshStatus();
    }

    async function takeSnapshot() {
      const res = await fetch('/api/snapshot', { method: 'POST' });
      const data = await res.json();
      if (data.ok) {
        showToast('Snapshot saved! Downloading snapshot.jpg...');
        const a = document.createElement('a');
        a.href = data.url + '?t=' + Date.now();
        a.download = 'snapshot.jpg';
        a.click();
        refreshStatus();
      }
    }

    function computeManualCmd() {
      let throttle = 0.0;
      let steering = 50.0;
      if (heldKeys.has('w')) throttle += currentManualSpeed;
      if (heldKeys.has('s')) throttle -= currentManualSpeed;
      if (heldKeys.has('a')) steering -= 50.0;
      if (heldKeys.has('d')) steering += 50.0;
      return { throttle, steering };
    }

    function updatePadHighlights() {
      document.querySelectorAll('.pad-btn').forEach(btn => {
        btn.classList.toggle('active', heldKeys.has(btn.dataset.key));
      });
    }

    function ensureManualWs() {
      if (!isRunning || activeMode !== 'live:manual') {
        if (manualWs) {
          try { manualWs.close(); } catch (e) {}
          manualWs = null;
        }
        return;
      }
      if (manualWs && (manualWs.readyState === WebSocket.OPEN || manualWs.readyState === WebSocket.CONNECTING)) {
        return;
      }
      const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
      try {
        manualWs = new WebSocket(proto + '//' + location.host + '/ws/manual');
        manualWs.onopen = () => sendManualHeartbeat();
        manualWs.onclose = () => { manualWs = null; };
        manualWs.onerror = () => {};
      } catch (e) {
        manualWs = null;
      }
    }

    async function sendManualHeartbeat(isEdge = false) {
      if (!isRunning || activeMode !== 'live:manual') return;
      const cmd = computeManualCmd();
      if (manualWs && manualWs.readyState === WebSocket.OPEN) {
        manualWs.send(JSON.stringify(cmd));
        return;
      }
      ensureManualWs();
      if (manualInFlight && !isEdge) return;
      manualInFlight = true;
      try {
        await fetch('/api/manual', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(cmd)
        });
      } catch (e) {} finally {
        manualInFlight = false;
      }
    }

    function mapKeyEvent(e) {
      const c = e.code || '';
      if (c === 'KeyW' || c === 'ArrowUp') return 'w';
      if (c === 'KeyS' || c === 'ArrowDown') return 's';
      if (c === 'KeyA' || c === 'ArrowLeft') return 'a';
      if (c === 'KeyD' || c === 'ArrowRight') return 'd';
      const low = (e.key || '').toLowerCase();
      if (low === 'w' || e.key === "'") return 'w';
      if (low === 's' || e.key === 'ד') return 's';
      if (low === 'a' || e.key === 'ש') return 'a';
      if (low === 'd' || e.key === 'ג') return 'd';
      return null;
    }

    window.addEventListener('keydown', (e) => {
      const code = e.code || '';
      const tag = (e.target && e.target.tagName) ? e.target.tagName.toUpperCase() : '';
      const isLive = activeMode.startsWith('live:');

      // Safety keys always work immediately
      if (code === 'Space') {
        if (isLive && (isRunning || countdownActive)) {
          e.preventDefault();
          emergencyStop();
          return;
        }
        if (!isLive && isRunning && tag !== 'INPUT') {
          e.preventDefault();
          togglePause();
          return;
        }
      }
      if (code === 'Escape' && (isRunning || countdownActive)) {
        e.preventDefault();
        if (isLive) emergencyStop();
        else stopRace();
        return;
      }

      // Hold-to-drive keys take priority in live:manual
      if (isRunning && activeMode === 'live:manual') {
        const mk = mapKeyEvent(e);
        if (mk) {
          e.preventDefault();
          if (!heldKeys.has(mk)) {
            heldKeys.add(mk);
            updatePadHighlights();
            sendManualHeartbeat(true);
          }
          return;
        }
      }

      if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA' || e.repeat) return;

      if (code === 'KeyR') {
        e.preventDefault();
        restartRace();
      } else if (code === 'KeyP') {
        e.preventDefault();
        takeSnapshot();
      } else if (code === 'KeyM') {
        e.preventDefault();
        toggleMute();
      } else if (code === 'KeyO' && isLive) {
        e.preventDefault();
        const chk = document.getElementById('chkOverlay');
        chk.checked = !chk.checked;
        updateOptions();
        showToast('Vision Overlay: ' + (chk.checked ? 'ON' : 'OFF'));
      } else if (code === 'Enter' && !isRunning && !countdownActive) {
        e.preventDefault();
        startRace();
      } else if ((code === 'Equal' || code === 'NumpadAdd') && isLive) {
        e.preventDefault();
        const step = activeMode === 'live:manual' ? 10 : (e.shiftKey ? 5 : 1);
        adjustSpeedCap(step);
      } else if ((code === 'Minus' || code === 'NumpadSubtract') && isLive) {
        e.preventDefault();
        const step = activeMode === 'live:manual' ? -10 : (e.shiftKey ? -5 : -1);
        adjustSpeedCap(step);
      } else if (activeMode === 'live:manual' && /^Digit[0-9]$/.test(code)) {
        e.preventDefault();
        const d = parseInt(code.slice(5), 10);
        const preset = d === 0 ? 100 : d * 10;
        adjustSpeedCap(preset - currentManualSpeed);
      } else if (!isLive && (code === 'Digit1' || code === 'Digit2' || code === 'Digit3' || code === 'Digit4' || code === 'Digit5')) {
        e.preventDefault();
        const map = {
          Digit1: 'simulator',
          Digit2: 'simulator:original',
          Digit3: 'simulator:white',
          Digit4: 'simulator:pink_realistic',
          Digit5: 'simulator:white_realistic'
        };
        setModeDirect(map[code], isRunning);
      } else if ((activeMode === 'simulator:pink_realistic' || activeMode === 'simulator:white_realistic') && code === 'KeyD') {
        e.preventDefault();
        toggleSimDirection();
      } else if (activeMode.startsWith('simulator') && code === 'KeyX') {
        e.preventDefault();
        toggleSimSpeed();
      }
    });

    window.addEventListener('keyup', (e) => {
      const mk = mapKeyEvent(e);
      if (mk && heldKeys.has(mk)) {
        heldKeys.delete(mk);
        updatePadHighlights();
        sendManualHeartbeat(true);
      }
    });

    window.addEventListener('blur', () => {
      if (heldKeys.size > 0) {
        heldKeys.clear();
        updatePadHighlights();
        sendManualHeartbeat(true);
      }
    });

    document.querySelectorAll('.pad-btn').forEach(btn => {
      const k = btn.dataset.key;
      btn.addEventListener('pointerdown', (e) => {
        e.preventDefault();
        btn.classList.add('active');
        heldKeys.add(k);
        sendManualHeartbeat(true);
      });
      const release = () => {
        if (!heldKeys.has(k)) return;
        btn.classList.remove('active');
        heldKeys.delete(k);
        sendManualHeartbeat(true);
      };
      btn.addEventListener('pointerup', release);
      btn.addEventListener('pointerleave', release);
      btn.addEventListener('pointercancel', release);
    });

    function syncModes(currentMode, availableVideos = [], calInfo = null) {
      const isLive = currentMode.startsWith('live:');
      const isVid = currentMode.startsWith('video:');
      const isSim = currentMode.startsWith('simulator');
      if (isLive) activeCategory = 'drive';
      else if (isVid) activeCategory = 'video';
      else if (isSim) activeCategory = 'sim';

      document.getElementById('catDrive').classList.toggle('active', activeCategory === 'drive');
      document.getElementById('catSim').classList.toggle('active', activeCategory === 'sim');
      document.getElementById('catVideo').classList.toggle('active', activeCategory === 'video');

      document.getElementById('subDrive').style.display = activeCategory === 'drive' ? 'flex' : 'none';
      document.getElementById('subSim').style.display = activeCategory === 'sim' ? 'flex' : 'none';
      document.getElementById('subVideo').style.display = activeCategory === 'video' ? 'flex' : 'none';

      // Live sub-bar highlights + calibration pill
      document.getElementById('btnModeManual').classList.toggle('active', currentMode === 'live:manual');
      document.getElementById('btnModeAuto').classList.toggle('active', currentMode === 'live:auto');
      if (calInfo) {
        document.getElementById('calPill').textContent =
          `Profile: ${calInfo.profile_name} | trim ${calInfo.steering_trim_raw >= 0 ? '+' : ''}${calInfo.steering_trim_raw} | floor ${calInfo.live_corner_floor}%`;
      }

      // Simulator sub-bar highlights (1-5, D, X)
      document.getElementById('btnSim1').classList.toggle('active', currentMode === 'simulator' || currentMode === 'simulator:lab');
      document.getElementById('btnSim2').classList.toggle('active', currentMode === 'simulator:original');
      document.getElementById('btnSim3').classList.toggle('active', currentMode === 'simulator:white');
      document.getElementById('btnSim4').classList.toggle('active', currentMode === 'simulator:pink_realistic');
      document.getElementById('btnSim5').classList.toggle('active', currentMode === 'simulator:white_realistic');
      const isReal = currentMode === 'simulator:pink_realistic' || currentMode === 'simulator:white_realistic';
      const dirBtn = document.getElementById('btnSimDir');
      dirBtn.style.display = isReal ? 'inline-block' : 'none';
      dirBtn.textContent = '[D] ' + simDirection.toUpperCase();
      document.getElementById('btnSimSpeed').textContent = '[X] ' + simSpeedMult + 'x';

      // Video dropdown sync
      const sel = document.getElementById('videoSelect');
      const existing = Array.from(sel.options).map(o => o.value);
      if (JSON.stringify(availableVideos) !== JSON.stringify(existing)) {
        sel.innerHTML = '';
        availableVideos.forEach(v => {
          const opt = document.createElement('option');
          opt.value = v;
          opt.textContent = v;
          sel.appendChild(opt);
        });
      }
      if (isVid) {
        const curName = currentMode.slice(6);
        if (availableVideos.includes(curName)) sel.value = curName;
      }
    }

    async function refreshStatus() {
      if ((activeTab !== 'live' && activeTab !== 'logs') || statusInFlight) return;
      statusInFlight = true;
      try {
        const res = await fetch('/api/status');
        const data = await res.json();
        activeMode = data.mode;
        isRunning = data.running;
        ensureManualWs();

        const wheelVal = Number(data.wheel ?? 50);
        const algoSpd = Number(data.algo_speed ?? data.speed ?? 0);
        const motorSpd = Number(data.speed ?? 0);
        const elapsed = Number(data.elapsed_s ?? 0);
        const isLive = data.mode.startsWith('live:');

        // Update SVG Steering Wheel (-90 deg full left .. +90 deg full right)
        const wheelDeg = ((wheelVal - 50.0) / 50.0) * 90.0;
        document.getElementById('steerWheelG').style.transform = `rotate(${wheelDeg.toFixed(1)}deg)`;
        document.getElementById('vWheel').textContent = Math.round(wheelVal) + '%';

        // Update SVG Speedometer (0%..100% mapped to -90..+90 deg; shows algorithm speed)
        const spdAbs = Math.max(0, Math.min(100, Math.abs(algoSpd)));
        const needleDeg = -90.0 + (spdAbs / 100.0) * 180.0;
        document.getElementById('speedNeedle').style.transform = `rotate(${needleDeg.toFixed(1)}deg)`;
        document.getElementById('vSpeed').textContent = Math.round(algoSpd) + '%';
        document.getElementById('vSpeedOut').textContent =
          (data.mode === 'live:auto' && data.running) ? `OUT ${motorSpd.toFixed(1)}%` : '';

        // Update center stats & 60s race progress bar
        document.getElementById('vLaps').textContent = data.laps;
        document.getElementById('vOffTrack').textContent = data.off_track ?? 0;
        document.getElementById('vTime').textContent = elapsed.toFixed(1) + 's';

        const pct60 = Math.max(0, Math.min(100, (elapsed / 60.0) * 100.0));
        const barFill = document.getElementById('raceBarFill');
        const barLbl = document.getElementById('raceBarLabel');
        barFill.style.width = pct60.toFixed(1) + '%';
        barLbl.textContent = `${elapsed.toFixed(1)}s / 60s`;
        const hit60 = elapsed >= 60.0;
        barFill.classList.toggle('done', hit60);
        barLbl.classList.toggle('done', hit60);
        if (data.running && hit60 && !finishChimePlayed) {
          finishChimePlayed = true;
          playFinishChime();
          showToast('60 SECONDS COMPLETE! (Continuing...)');
        }
        if (!data.running && elapsed < 1.0) {
          finishChimePlayed = false;
        }

        const badge = document.getElementById('statusBadge');
        const fpsBadge = document.getElementById('fpsBadge');
        if (countdownActive) {
          badge.textContent = 'GET READY...';
          badge.className = 'badge paused';
          fpsBadge.style.display = 'none';
        } else if (data.running && data.paused) {
          badge.textContent = 'PAUSED';
          badge.className = 'badge paused';
          fpsBadge.style.display = 'none';
        } else if (data.running) {
          const ctrlFps = (typeof data.ctrl_fps === 'number') ? data.ctrl_fps : data.fps;
          const camFps = (typeof data.stream_fps === 'number') ? data.stream_fps : data.fps;
          const extra = data.rtsp_status ? (' | ' + data.rtsp_status) : '';
          badge.textContent = 'LIVE ' + ctrlFps.toFixed(0) + ' Hz' + extra;
          badge.className = 'badge live';
          const dtMs = Math.round(data.dt_ms || 0);
          const lowFps = (data.frame > 10) && ((ctrlFps < 18) || (dtMs > 60));
          fpsBadge.style.display = 'inline-block';
          fpsBadge.textContent = (lowFps ? '⚠ ' : '') + 'Ctrl ' + ctrlFps.toFixed(1) + ' Hz | Cam ' + camFps.toFixed(1) + ' | ' + dtMs + 'ms';
          fpsBadge.className = lowFps ? 'badge warn' : 'badge live';
          if (data.rtsp_last_error) fpsBadge.title = 'RTSP (' + (data.rtsp_transport || 'udp') + '): ' + data.rtsp_last_error;
        } else {
          badge.textContent = 'STANDBY';
          badge.className = 'badge';
          fpsBadge.style.display = 'none';
        }

        document.getElementById('btnStart').disabled = data.running || countdownActive;
        document.getElementById('btnStop').disabled = !data.running && !countdownActive;
        document.getElementById('btnPause').style.display = isLive ? 'none' : 'block';
        document.getElementById('btnPause').disabled = !data.running || isLive;
        document.getElementById('btnPause').textContent = data.paused ? 'Resume' : 'Pause';
        document.getElementById('btnEstop').style.display = isLive ? 'block' : 'none';

        document.getElementById('liveRow').style.display = isLive ? 'flex' : 'none';
        document.getElementById('manualPad').style.display = (data.mode === 'live:manual') ? 'flex' : 'none';
        updateHotkeyLegend(data.mode);
        document.getElementById('chkOverlay').checked = !!data.show_overlay;
        document.getElementById('chkRecord').checked = !!data.record_live;
        document.getElementById('chkRecord').disabled = data.running;
        const slider = document.getElementById('speedCapSlider');
        const flrSlider = document.getElementById('cornerFloorSlider');
        const flrLabel = document.getElementById('floorOptLabel');
        if (typeof data.speed_cap === 'number') currentSpeedCap = data.speed_cap;
        if (typeof data.corner_floor === 'number') currentCornerFloor = data.corner_floor;
        if (typeof data.manual_speed === 'number') currentManualSpeed = data.manual_speed;
        if (flrLabel) flrLabel.style.display = (data.mode === 'live:manual') ? 'none' : 'inline-flex';
        if (flrSlider && document.activeElement !== flrSlider) {
          flrSlider.value = currentCornerFloor.toFixed(1);
          document.getElementById('floorVal').textContent =
            (typeof data.corner_floor_raw_hex === 'string')
              ? (currentCornerFloor.toFixed(1) + '% (' + data.corner_floor_raw_hex + ')')
              : formatFloorLabel(currentCornerFloor);
        }
        if (document.activeElement !== slider) {
          if (data.mode === 'live:manual') {
            document.getElementById('capLabel').textContent = 'Speed:';
            slider.min = '10';
            slider.max = '100';
            slider.value = Math.round(currentManualSpeed);
            document.getElementById('capVal').textContent = Math.round(currentManualSpeed) + '%';
          } else {
            document.getElementById('capLabel').textContent = 'Cap:';
            slider.min = '5';
            slider.max = '40';
            slider.value = Math.round(currentSpeedCap);
            document.getElementById('capVal').textContent = Math.round(currentSpeedCap) + '%';
          }
        }

        if (typeof data.sim_direction === 'string') simDirection = data.sim_direction;
        if (typeof data.sim_speed_mult === 'number') simSpeedMult = data.sim_speed_mult;
        syncModes(data.mode, data.available_videos || [], data.calibration || null);

        const art = data.artifacts || {};
        const anyArt = !!(art['telemetry.csv'] || art['overlay.mp4'] || art['raw.mp4'] || art['snapshot.jpg']);
        document.getElementById('dlAllZip').className = anyArt ? 'dl-link' : 'dl-link disabled';
        document.getElementById('dlCsv').className = art['telemetry.csv'] ? 'dl-link' : 'dl-link disabled';
        document.getElementById('dlOverlay').className = art['overlay.mp4'] ? 'dl-link' : 'dl-link disabled';
        document.getElementById('dlRaw').className = art['raw.mp4'] ? 'dl-link' : 'dl-link disabled';
        document.getElementById('dlSnap').className = art['snapshot.jpg'] ? 'dl-link' : 'dl-link disabled';
      } catch (e) {} finally {
        statusInFlight = false;
      }
    }

    setInterval(refreshStatus, 250);
    setInterval(sendManualHeartbeat, 120);
    refreshStatus();
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    """Serve the single-file KISS web dashboard."""
    return HTMLResponse(content=DASHBOARD_HTML)


@app.get("/video_feed")
async def video_feed() -> StreamingResponse:
    """Event-driven MJPEG Consumer streaming each new `latest_jpeg_frame` immediately."""
    async def frame_generator() -> AsyncGenerator[bytes, None]:
        last_seq = -1
        while True:
            seq, frame_bytes = await asyncio.to_thread(_wait_next_jpeg, last_seq, 0.25)
            if frame_bytes is not None:
                last_seq = seq
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
                )

    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/api/status")
async def api_status() -> dict:
    """Return live telemetry, run status, available videos, and downloadable artifacts."""
    with _state_lock:
        snapshot = dict(_state)
    snapshot["available_videos"] = _cached_videos
    snapshot["calibration"] = _active_calibration.to_status_dict()
    snapshot["corner_floor_raw_hex"] = (
        f"0x{throttle_pct_to_raw(snapshot['corner_floor'], _active_calibration.to_car_config()):02X}"
    )
    snapshot["artifacts"] = {
        name: (RUN_DIR / name).exists() and (name == "snapshot.jpg" or not snapshot["running"])
        for name in ALLOWED_ARTIFACTS
    }
    return snapshot


@app.post("/api/mode")
async def api_set_mode(req: ModeRequest) -> dict:
    """Switch between Simulator tracks, Live RC Car modes, and Recorded Video Mode."""
    global _cached_videos
    _cached_videos = _list_videos()
    if req.mode not in VALID_STATIC_MODES:
        if not req.mode.startswith("video:"):
            raise HTTPException(status_code=400, detail="Invalid mode")
        vid_name = req.mode.split(":", 1)[1]
        if vid_name not in _cached_videos:
            raise HTTPException(status_code=400, detail=f"Video not found: {vid_name}")

    await api_stop()
    with _state_lock:
        _state["mode"] = req.mode
    return {"ok": True, "mode": req.mode}


@app.post("/api/options")
async def api_set_options(req: OptionsRequest) -> dict:
    """Toggle real-time vision overlay, recording, and live speed cap (5%-40%)."""
    with _state_lock:
        if req.show_overlay is not None:
            _state["show_overlay"] = bool(req.show_overlay)
        if req.record_live is not None and not _state["running"]:
            _state["record_live"] = bool(req.record_live)
        if req.speed_cap is not None:
            _state["speed_cap"] = float(
                np.clip(req.speed_cap, LIVE_SPEED_CAP_MIN, LIVE_SPEED_CAP_MAX)
            )
        if req.corner_floor is not None:
            _state["corner_floor"] = round(
                float(np.clip(req.corner_floor, LIVE_CORNER_FLOOR_MIN, LIVE_CORNER_FLOOR_MAX)),
                1,
            )
        if req.manual_speed is not None:
            _state["manual_speed"] = float(
                np.clip(req.manual_speed, MANUAL_SPEED_MIN, MANUAL_SPEED_MAX)
            )
        if req.sim_direction is not None and req.sim_direction.lower() in ("cw", "ccw"):
            _state["sim_direction"] = req.sim_direction.lower()
        if req.sim_speed_mult is not None:
            _state["sim_speed_mult"] = 2.0 if float(req.sim_speed_mult) >= 1.5 else 1.0
        return {
            "ok": True,
            "show_overlay": _state["show_overlay"],
            "record_live": _state["record_live"],
            "speed_cap": _state["speed_cap"],
            "corner_floor": _state["corner_floor"],
            "corner_floor_raw_hex": f"0x{throttle_pct_to_raw(_state['corner_floor'], _active_calibration.to_car_config()):02X}",
            "manual_speed": _state["manual_speed"],
            "sim_direction": _state["sim_direction"],
            "sim_speed_mult": _state["sim_speed_mult"],
        }


MAX_UPLOAD_VIDEO_BYTES = 500 * 1024 * 1024  # 500 MB safety ceiling


def _write_upload_chunked(src_file: io.BufferedIOBase, dest: Path, max_bytes: int) -> int:
    """Write uploaded file to disk in 1 MB chunks, enforcing max_bytes."""
    total = 0
    tmp = dest.with_suffix(".mp4.tmp")
    try:
        with tmp.open("wb") as out:
            while True:
                chunk = src_file.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise OverflowError(f"Upload exceeds {max_bytes // (1024 * 1024)} MB limit")
                out.write(chunk)
        if total < 16:
            tmp.unlink(missing_ok=True)
            return total
        tmp.replace(dest)
        return total
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _build_artifacts_zip(files: list[Path]) -> bytes:
    """Build run artifacts ZIP archive synchronously (called inside asyncio.to_thread)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in files:
            zf.write(path, arcname=path.name)
    return buf.getvalue()


@app.post("/api/upload_video")
async def api_upload_video(file: UploadFile = File(...)) -> dict:
    """Upload a recorded .mp4 video into data/ and refresh the available video list."""
    global _cached_videos
    orig_name = Path(file.filename or "upload.mp4").name
    if not orig_name.lower().endswith(".mp4"):
        raise HTTPException(status_code=400, detail="Only .mp4 files are supported.")
    safe_stem = re.sub(r"[^a-zA-Z0-9_\-\.]", "_", Path(orig_name).stem).strip("._") or "uploaded_video"
    safe_name = f"{safe_stem}.mp4"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    dest = DATA_DIR / safe_name
    try:
        written = await asyncio.to_thread(_write_upload_chunked, file.file, dest, MAX_UPLOAD_VIDEO_BYTES)
    except OverflowError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    finally:
        await file.close()
    if written < 16:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    _cached_videos = _list_videos()
    return {"ok": True, "filename": safe_name, "available_videos": _cached_videos}


def _apply_manual_command(throttle: float, steering: float) -> tuple[float, float]:
    """Update manual command, refresh watchdog, and dispatch UDP immediately on change."""
    global _manual_throttle, _manual_steering, _manual_cmd_ts, _last_dispatched_manual
    raw_thr = float(throttle)
    raw_steer = float(steering)
    if not math.isfinite(raw_thr):
        raw_thr = 0.0
    if not math.isfinite(raw_steer):
        raw_steer = 50.0
    with _manual_dispatch_lock:
        car: Optional[CarController] = None
        should_dispatch = False
        with _state_lock:
            max_thr = float(_state["manual_speed"])
            thr = float(np.clip(raw_thr, -max_thr, max_thr))
            steer = float(np.clip(raw_steer, 0.0, 100.0))
            _manual_throttle = thr
            _manual_steering = steer
            _manual_cmd_ts = time.perf_counter()
            if _active_car is not None and _state["mode"] == "live:manual" and not _stop_event.is_set():
                if get_control_authority().owner == ControlOwner.OVERHEAD_AUTO:
                    return 0.0, 50.0
                car = _active_car
                watchdog_tripped = (
                    thr != 0.0
                    and car.get_state().throttle_pct == 0.0
                    and not car.estop_latched
                )
                if (thr, steer) != _last_dispatched_manual or watchdog_tripped:
                    _last_dispatched_manual = (thr, steer)
                    should_dispatch = True
        if car is not None:
            if should_dispatch:
                car.drive(throttle_pct=thr, steering_pct=steer)
            else:
                car.touch_watchdog()
    return thr, steer


@app.post("/api/manual")
async def api_manual_cmd(req: ManualCmdRequest) -> dict:
    """Update manual throttle/steering command and refresh browser watchdog timestamp."""
    if get_control_authority().owner == ControlOwner.OVERHEAD_AUTO:
        return {
            "ok": False,
            "error": "Control locked by OVERHEAD_AUTO — stop it first",
            "throttle": 0.0,
            "steering": 50.0,
        }
    try:
        thr, steer = await asyncio.to_thread(_apply_manual_command, req.throttle, req.steering)
    except OSError as exc:
        raise HTTPException(status_code=503, detail=f"Car UDP transport error: {exc}") from exc
    return {"ok": True, "throttle": thr, "steering": steer}


@app.websocket("/ws/manual")
async def ws_manual_control(ws: WebSocket) -> None:
    """Low-latency WebSocket channel for real-time manual driving (zero HTTP overhead)."""
    await ws.accept()
    try:
        while True:
            data = await ws.receive_json()
            thr = float(data.get("throttle", 0.0))
            steer = float(data.get("steering", 50.0))
            await asyncio.to_thread(_apply_manual_command, thr, steer)
    except (WebSocketDisconnect, Exception):
        # Safety: immediately zero throttle on disconnect
        try:
            await asyncio.to_thread(_apply_manual_command, 0.0, 50.0)
        except OSError:
            pass


@app.post("/api/pause")
async def api_pause() -> dict:
    """Toggle pause state in Simulator or Recorded Video mode."""
    with _state_lock:
        if _state["running"] and not _state["mode"].startswith("live:"):
            _state["paused"] = not _state["paused"]
        return {"ok": True, "paused": _state["paused"]}


@app.post("/api/snapshot")
async def api_snapshot() -> dict:
    """Save the current live frame as snapshot.jpg for immediate download."""
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    with _jpeg_cond:
        frame_bytes = latest_jpeg_frame
    if not frame_bytes:
        raise HTTPException(status_code=404, detail="No frame available yet")
    snap_path = RUN_DIR / "snapshot.jpg"
    snap_path.write_bytes(frame_bytes)
    return {"ok": True, "url": "/download/snapshot.jpg"}


@app.post("/api/start")
async def api_start() -> dict:
    """Start the background Producer thread."""
    global _worker_thread, _manual_throttle, _manual_steering, _manual_cmd_ts, _last_dispatched_manual
    await asyncio.to_thread(_wait_raw_copy, 5.0)
    with _state_lock:
        if _state["running"] or (_worker_thread is not None and _worker_thread.is_alive()):
            return {"ok": True, "running": True}
        mode_now = str(_state["mode"])
        if mode_now.startswith("live:"):
            req_owner = ControlOwner.FPV_MANUAL if mode_now == "live:manual" else ControlOwner.FPV_AUTO
            ok_auth, auth_msg = get_control_authority().acquire(req_owner)
            if not ok_auth:
                return {"ok": False, "running": False, "error": auth_msg}
        _stop_event.clear()
        _manual_throttle = 0.0
        _manual_steering = 50.0
        _manual_cmd_ts = 0.0
        _last_dispatched_manual = (0.0, 50.0)
        _state["running"] = True
        _state["paused"] = False
        _state["laps"] = 0
        _state["off_track"] = 0
        _state["elapsed_s"] = 0.0
        _state["frame"] = 0
        _state["wheel"] = 50.0
        _state["speed"] = 0.0
        _state["algo_speed"] = 0.0
        _state["fps"] = 0.0
        _state["ctrl_fps"] = 0.0
        _state["stream_fps"] = 0.0
        _state["dt_ms"] = 0.0
        _state["rtsp_status"] = ""
        _state["rtsp_transport"] = ""
        _state["rtsp_last_error"] = ""
        _worker_thread = threading.Thread(target=run_simulation_loop, daemon=True)
        _worker_thread.start()
    return {"ok": True, "running": True}


@app.post("/api/stop")
async def api_stop() -> dict:
    """Stop the background Producer thread and finalize output files."""
    global _worker_thread
    _stop_event.set()
    with _state_lock:
        thread = _worker_thread
    if thread is not None and thread.is_alive():
        await asyncio.to_thread(thread.join, 6.0)
        if thread.is_alive():
            raise HTTPException(
                status_code=503,
                detail="Worker thread did not stop within timeout; retry stop before restarting.",
            )
    with _state_lock:
        if _worker_thread is thread:
            _state["running"] = False
            _state["paused"] = False
            _worker_thread = None
    auth = get_control_authority()
    auth.release(ControlOwner.FPV_AUTO)
    auth.release(ControlOwner.FPV_MANUAL)
    return {"ok": True, "running": False}


@app.post("/api/emergency_stop")
async def api_emergency_stop() -> dict:
    """Immediately command hardware emergency stop and halt the producer loop."""
    _stop_event.set()
    with _state_lock:
        car = _active_car
    if car is not None:
        await asyncio.to_thread(car.emergency_stop)
    od_svc = get_overhead_drive_service()
    if od_svc.get_status().get("fsm_state") in ("DRIVING", "SAFETY_PAUSE"):
        od_svc.trigger_estop("Global E-STOP")
    return await api_stop()


@app.get("/download/all.zip")
async def download_all_zip() -> Response:
    """Bundle all available run artifacts into a single downloadable ZIP archive."""
    await asyncio.to_thread(_wait_raw_copy, 5.0)
    with _state_lock:
        is_running = bool(_state["running"])
    files = [
        RUN_DIR / name
        for name in sorted(ALLOWED_ARTIFACTS)
        if (RUN_DIR / name).exists() and (name == "snapshot.jpg" or not is_running)
    ]
    if not files:
        raise HTTPException(status_code=404, detail="No artifacts available yet")

    zip_bytes = await asyncio.to_thread(_build_artifacts_zip, files)
    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="rc_run_artifacts.zip"'},
    )


@app.get("/download/{filename}")
async def download_artifact(filename: str) -> FileResponse:
    """Download telemetry.csv, overlay.mp4, raw.mp4, or snapshot.jpg from the latest run."""
    if filename not in ALLOWED_ARTIFACTS:
        raise HTTPException(status_code=404, detail="Unknown artifact")
    with _state_lock:
        is_running = bool(_state["running"])
    if is_running and filename != "snapshot.jpg":
        raise HTTPException(status_code=409, detail="Run is still active; stop before downloading run artifacts")
    if filename == "raw.mp4":
        await asyncio.to_thread(_wait_raw_copy, 5.0)
    path = RUN_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="Artifact not generated yet")
    return FileResponse(path=str(path), filename=filename)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.app:app", host="0.0.0.0", port=8000, reload=False)
