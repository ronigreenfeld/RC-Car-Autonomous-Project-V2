"""KISS Web UI & Non-Blocking MJPEG Streaming Server (FastAPI).

Single-command launch:
    python -m src.app
    # or: uvicorn src.app:app --host 0.0.0.0 --port 8000

Architecture (Decoupled Producer-Consumer + Async Disk Writer):
1. Producer: Dedicated daemon threading.Thread running `run_simulation_loop()`
   for Simulator (3 realistic tracks: pink, white, dark), Recorded Video, or Live WiFi
   FPV RC Car (Manual with Watchdog + optional Real-Time Vision Overlay, or
   Autonomous with adjustable Speed Cap [default 17%, max 40%] and Corner Floor [default 14.8%]).
2. Disk Writer: Dedicated background Queue thread for MP4/CSV logging so
   video encoding never stalls the live loop.
3. Consumer: Event-driven async `/video_feed` StreamingResponse waking on
   `_jpeg_cond` (`_wait_next_jpeg`) for minimal streaming latency.
"""

from __future__ import annotations

import asyncio
import atexit
from collections import deque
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
import tempfile
import threading
import time
from typing import AsyncGenerator, Optional
import zipfile

import cv2
from fastapi import FastAPI, File, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from pydantic import BaseModel

from src.hardware import (
    CalibrationProfile,
    CarController,
    VideoStream,
    format_calibration_summary,
    load_calibration,
)
from src.hardware.car_control import throttle_pct_to_raw
from src.lap_counter import HybridLapCounter, LapState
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
from src.vision_core import LaneController, VisionConfig

RUN_DIR = Path("runs/web_run")
_session_video_dir: Optional[tempfile.TemporaryDirectory] = tempfile.TemporaryDirectory(
    prefix="rc_session_videos_"
)
DATA_DIR = Path(_session_video_dir.name)


def _cleanup_session_video_dir() -> None:
    """Remove session-scoped temporary video uploads on server exit."""
    global _session_video_dir
    if _session_video_dir is not None:
        try:
            _session_video_dir.cleanup()
        except Exception:
            pass
        _session_video_dir = None


atexit.register(_cleanup_session_video_dir)
ALLOWED_ARTIFACTS = {"telemetry.csv", "overlay.mp4", "raw.mp4", "snapshot.jpg"}
VALID_STATIC_MODES = {
    "simulator",
    "simulator:pink_realistic",
    "simulator:white_realistic",
    "simulator:dark_realistic",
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
_shutdown_event = threading.Event()
_step_once_event = threading.Event()
_step_buffer: deque[tuple[bytes, dict]] = deque(maxlen=75)
_step_cursor: int = -1
_worker_thread: Optional[threading.Thread] = None
_raw_copy_thread: Optional[threading.Thread] = None
_active_car: Optional[CarController] = None
_lap_counter: HybridLapCounter = HybridLapCounter()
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
    "mode": "live:auto",
    "wheel": 50.0,
    "speed": 0.0,
    "algo_speed": 0.0,
    "laps": 0,
    "lap_count": 0,
    "current_lap_s": 0.0,
    "last_lap_s": None,
    "best_lap_s": None,
    "lap_times": [],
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
    # [V2 HOOK] Unified Scenario Simulator (SIM · FPV ONLY), Pedestrian AEB & Obstacle Overtake
    "sim_pipeline": "fpv_only",
    "scenario_id": "clean",
    "scenario_metrics": None,
    "aeb_enabled": True,
    "aeb_state": "CLEAR",
    "aeb_info": None,
    "overtake_enabled": True,
    "overtake_state": "LANE_KEEP",
    "overtake_side": None,
    "overtake_reason": "none",
    "acc_enabled": True,
    "acc_state": "CRUISE",
    "acc_gap_depth": 0.0,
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
    """List available .mp4 files in the session temporary upload directory."""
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
    # [V2 HOOK] Unified Scenario Simulator, Pedestrian AEB, Obstacle Overtake & Lead-Vehicle ACC
    scenario: Optional[str] = None
    aeb_enabled: Optional[bool] = None
    overtake_enabled: Optional[bool] = None
    acc_enabled: Optional[bool] = None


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
            csv_writer.writerow(
                ["time", "frame", "wheel", "speed", "lap_count", "current_lap_s", "last_lap_s", "best_lap_s"]
            )
            while True:
                item = q.get()
                if item is None:
                    break
                if len(item) >= 10:
                    t_val, idx, wheel, speed, raw_f, ov_f, lc, cur_s, last_s, best_s = item[:10]
                    lap_cols = [
                        int(lc),
                        f"{float(cur_s):.2f}",
                        "" if last_s is None else f"{float(last_s):.2f}",
                        "" if best_s is None else f"{float(best_s):.2f}",
                    ]
                else:
                    t_val, idx, wheel, speed, raw_f, ov_f = item[:6]
                    lap_cols = ["", "", "", ""]
                if raw_writer is not None and raw_f is not None:
                    raw_writer.write(raw_f)
                overlay_writer.write(ov_f)
                csv_writer.writerow([f"{t_val:.4f}", idx, f"{wheel:.2f}", f"{speed:.2f}", *lap_cols])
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


def _apply_fpv_overtake_cmd(
    cmd_wheel: float,
    cmd_speed: float,
    algo_speed: float,
    ovt_dec: object,
    speed_cap: float,
    min_moving_floor: float = 0.0,
) -> tuple[float, float, float]:
    """Apply AdaptiveOvertakePlanner decision (including center_gap_clear slowdown) to FPV command."""
    state = getattr(ovt_dec, "state", "LANE_KEEP")
    if state == "BLOCKED":
        return 50.0, 0.0, 0.0
    scale = float(getattr(ovt_dec, "speed_cap_scale", 1.0))
    if state in ("SHIFT_OUT", "PASS_HOLD", "RETURN_CENTER"):
        bias = float(getattr(ovt_dec, "fpv_steer_bias", 0.0))
        if state == "PASS_HOLD" and ((bias < 0.0 and cmd_wheel >= 75.0) or (bias > 0.0 and cmd_wheel <= 25.0)):
            bias = 0.0
        cmd_wheel = float(np.clip(cmd_wheel + bias, 10.0, 90.0))
        cmd_speed = min(cmd_speed, max(min_moving_floor, speed_cap * scale))
    elif scale < 1.0:
        # LANE_KEEP with center_gap_clear (optional gentle proportional bias) or early approach slowdown
        bias = float(getattr(ovt_dec, "fpv_steer_bias", 0.0))
        if bias != 0.0:
            cmd_wheel = float(np.clip(cmd_wheel + bias, 10.0, 90.0))
        cmd_speed = min(cmd_speed, max(min_moving_floor, speed_cap * scale))
    return cmd_wheel, cmd_speed, algo_speed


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
            # [V2 HOOK] Non-blocking Pedestrian AEB, Obstacle Overtake & Lead-Vehicle ACC for Live Auto
            from src.perception import (
                AebConfig,
                HybridObstacleDetector,
                LeadVehicleDetector,
                LeadVehicleDetectorConfig,
                ObstacleDetectorConfig,
                PedestrianAebGate,
                PerceptionWorker,
                extract_fpv_road_bounds,
                render_pedestrian_overlay,
            )
            from src.planning import (
                AccConfig,
                AccPlanner,
                AdaptiveOvertakePlanner,
                OvertakeConfig,
                render_acc_overlay,
                render_obstacle_overtake_overlay,
            )
            _live_aeb_gate = PedestrianAebGate(AebConfig(enabled=True, horizon_y=202.0))
            _live_perc_worker = PerceptionWorker(include_obstacles=True, include_vehicles=True)
            _live_lead_det = LeadVehicleDetector(LeadVehicleDetectorConfig.for_live_fpv())
            _live_obs_det = HybridObstacleDetector(ObstacleDetectorConfig())
            _live_ovt_planner = AdaptiveOvertakePlanner(OvertakeConfig())
            _live_acc_planner = AccPlanner(AccConfig.for_live_fpv())
            with _state_lock:
                _live_aeb_on = bool(_state.get("aeb_enabled", True))
                _live_ovt_on = bool(_state.get("overtake_enabled", True))
                _live_acc_on = bool(_state.get("acc_enabled", True))
            _live_ovt_planner.cfg.enabled = _live_ovt_on
            _live_acc_planner.cfg.enabled = _live_acc_on
            if mode == "live:auto" and (_live_aeb_on or _live_ovt_on or _live_acc_on) and _live_perc_worker.available:
                _live_perc_worker.start()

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
                        live_aeb_enabled = bool(_state.get("aeb_enabled", True))
                    _live_aeb_gate.cfg.enabled = live_aeb_enabled
                    if live_aeb_enabled and _live_perc_worker.available:
                        if _live_perc_worker._thread is None:
                            _live_perc_worker.start()
                        _live_perc_worker.submit_frame(raw_frame, timestamp_s=now)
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
                    # [V2 HOOK] External Lead-Vehicle Detection -> Obstacle Overtake -> ACC -> Pedestrian AEB
                    with _state_lock:
                        _live_ovt_planner.cfg.enabled = bool(_state.get("overtake_enabled", True))
                        _live_acc_on_now = bool(_state.get("acc_enabled", True))
                    if not _live_acc_on_now and _live_acc_planner.cfg.enabled:
                        _live_acc_planner.reset()
                        _live_lead_det.reset()
                    _live_acc_planner.cfg.enabled = _live_acc_on_now
                    # [V2 HOOK] External Pedestrian AEB check first so YIELD_STOP mutes/resets overtaking cleanly
                    _l_dets, _l_ts, _ = _live_perc_worker.get_latest()
                    _l_aeb_dec = _live_aeb_gate.update(
                        _l_dets, raw_frame.shape[1], raw_frame.shape[0], now_s=now, gear="D", result_ts_s=_l_ts
                    )
                    _l_leads = _live_lead_det.detect(raw_frame, yolo_detections=_l_dets, now_s=now) if _live_acc_on_now else []
                    _l_acc_dec = _live_acc_planner.update(_l_leads, now_s=now, gear="D", is_new_frame=True)
                    _l_lead_excl = _live_lead_det.get_obstacle_exclusions(now_s=now) if _live_acc_on_now else []
                    # Mute/reset overtaking during Pedestrian YIELD_STOP, track_lost, OR whenever any lead vehicle is detected
                    if res.track_lost or _l_aeb_dec.state == "YIELD_STOP" or (_live_acc_on_now and (bool(_l_leads) or bool(_l_lead_excl) or _l_acc_dec.state in ("FOLLOW", "STOP_AND_GO"))):
                        _live_ovt_planner.reset()
                        _l_obs = []
                    else:
                        _l_road_bounds = extract_fpv_road_bounds(controller, raw_frame.shape[1], raw_frame.shape[0])
                        _l_obs = (
                            _live_obs_det.detect(
                                raw_frame,
                                yolo_detections=_l_dets,
                                exclude_detections=_l_lead_excl,
                                now_s=now,
                                road_bounds=_l_road_bounds,
                            )
                            if _live_ovt_planner.cfg.enabled
                            else []
                        )
                    _l_ovt_dec = _live_ovt_planner.update(_l_obs, now_s=now, gear="D", is_new_frame=True)
                    _live_ovt_floor = min(cmd_speed, 11.5)
                    cmd_wheel, cmd_speed, algo_speed = _apply_fpv_overtake_cmd(
                        cmd_wheel, cmd_speed, algo_speed, _l_ovt_dec, speed_cap, min_moving_floor=_live_ovt_floor
                    )
                    # [V2 HOOK] External Lead-Vehicle ACC (modulates speed only; strictly before AEB)
                    # Enforce a live moving floor during FOLLOW so physical motors never stall; only STOP_AND_GO outputs 0%.
                    if _l_acc_dec.state == "STOP_AND_GO":
                        cmd_speed, algo_speed = 0.0, 0.0
                    elif _l_acc_dec.state == "FOLLOW":
                        live_follow_floor = min(cmd_speed, max(11.5, corner_floor * 0.85))
                        cmd_speed = max(live_follow_floor, cmd_speed * _l_acc_dec.speed_scale)
                        algo_speed = algo_speed * _l_acc_dec.speed_scale
                    # [V2 HOOK] External Pedestrian AEB safety gate (strictly preempts ACC, overtaking & lane following)
                    if _l_aeb_dec.state == "YIELD_STOP":
                        cmd_speed, cmd_wheel, algo_speed = 0.0, 50.0, 0.0
                    elif _l_aeb_dec.state == "SLOWING":
                        cmd_speed = min(cmd_speed, min(speed_cap, corner_floor) * _l_aeb_dec.speed_scale)
                        algo_speed = algo_speed * _l_aeb_dec.speed_scale
                    car.drive(throttle_pct=cmd_speed, steering_pct=cmd_wheel)
                    # Render visual overlay AFTER UDP command is already on the wire
                    vis_frame = (
                        controller.render_last_overlay(raw_frame)
                        if show_overlay
                        else raw_frame.copy()
                    )
                    if show_overlay:
                        vis_frame = render_obstacle_overtake_overlay(
                            vis_frame,
                            _l_ovt_dec,
                            aeb_state=_l_aeb_dec.state,
                            override_hud_cmd=(cmd_wheel, algo_speed),
                        )
                        vis_frame = render_acc_overlay(
                            vis_frame,
                            _l_acc_dec,
                            aeb_state=_l_aeb_dec.state,
                            overtake_state=_l_ovt_dec.state,
                            override_hud_cmd=(cmd_wheel, algo_speed) if _l_aeb_dec.state == "CLEAR" else None,
                        )
                        vis_frame = render_pedestrian_overlay(
                            vis_frame,
                            _l_aeb_dec,
                            _live_aeb_gate.cfg,
                            override_hud_cmd=(cmd_wheel, algo_speed),
                        )
                    with _state_lock:
                        _state["aeb_state"] = _l_aeb_dec.state
                        _state["aeb_info"] = _l_aeb_dec.to_status_dict()
                        _state["overtake_state"] = _l_ovt_dec.state
                        _state["overtake_side"] = _l_ovt_dec.pass_side
                        _state["overtake_reason"] = _l_ovt_dec.side_reason
                        _state["acc_state"] = _l_acc_dec.state
                        _state["acc_gap_depth"] = round(float(_l_acc_dec.gap_depth_norm), 3)
                    coast_tag = " (COAST)" if is_coasting else ""
                    label_auto = (
                        f"LIVE AUTO | TRACK LOST - STOPPED"
                        if (res.track_lost and cmd_speed == 0.0)
                        else f"LIVE AUTO | CAP {int(round(speed_cap))}% | FLR {corner_floor:.1f}% | OUT {cmd_speed:.1f}%{coast_tag}"
                    )
                    cv2.putText(
                        vis_frame,
                        label_auto,
                        (12, 76),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.52,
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

                # Read-only hybrid lap counter: strictly AFTER car.drive() and fully isolated
                elapsed_live_s = now - t_start
                is_lost_live = bool(res.track_lost) if mode == "live:auto" else False
                try:
                    lap_st = _lap_counter.update(
                        raw_frame, elapsed_live_s, cmd_wheel, cmd_speed, is_lost_live
                    )
                except Exception:
                    lap_st = LapState()

                ok_enc, buf = cv2.imencode(".jpg", vis_frame, [cv2.IMWRITE_JPEG_QUALITY, 68])
                if ok_enc:
                    _publish_jpeg(buf.tobytes())

                if record_live and not log_q.full():
                    log_q.put(
                        (
                            elapsed_live_s,
                            step,
                            cmd_wheel,
                            cmd_speed,
                            raw_frame,
                            vis_frame.copy(),
                            lap_st.lap_count,
                            lap_st.current_lap_s,
                            lap_st.last_lap_s,
                            lap_st.best_lap_s,
                        )
                    )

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
                    _state["laps"] = lap_st.lap_count
                    _state["lap_count"] = lap_st.lap_count
                    _state["current_lap_s"] = lap_st.current_lap_s
                    _state["last_lap_s"] = lap_st.last_lap_s
                    _state["best_lap_s"] = lap_st.best_lap_s
                    _state["lap_times"] = lap_st.lap_times
                    _state["elapsed_s"] = round(elapsed_live_s, 1)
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
        if "_live_perc_worker" in locals():
            _live_perc_worker.stop(timeout_s=1.5)
        with _state_lock:
            _active_car = None
            if not had_error:
                _state["rtsp_status"] = ""
        _stop_io_worker(log_q, io_thread, raw_writer, overlay_writer)


def run_simulation_loop() -> None:
    """Background Producer: runs simulator, recorded video, or live WiFi FPV car."""
    global _step_cursor
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    with _state_lock:
        mode = _state["mode"]

    # Use A4-calibrated live-camera IPM across live car, realistic sim, and recorded videos
    if mode in ("live:manual", "live:auto"):
        global _active_calibration
        _active_calibration = load_calibration(enabled=True)
        print(format_calibration_summary(_active_calibration), flush=True)
        controller = LaneController(VisionConfig.for_live_camera(calibration=_active_calibration))
        _run_live_car_loop(mode, controller, _active_calibration)
        with _state_lock:
            _state["running"] = False
            _state["paused"] = False
        return
    controller = LaneController(VisionConfig.for_live_camera(use_calibration=False))

    log_q: queue.Queue = queue.Queue(maxsize=120)

    try:
        if mode in (
            "simulator",
            "simulator:pink_realistic",
            "simulator:white_realistic",
            "simulator:dark_realistic",
        ):
            with _state_lock:
                sim_dir = str(_state.get("sim_direction", "cw"))
                speed_cap_sim = float(_state.get("speed_cap", LIVE_SPEED_CAP))
                record_enabled = bool(_state.get("record_live", True))
                _step_buffer.clear()
                _step_cursor = -1
            _step_once_event.clear()

            track_lost_since_sim: Optional[float] = None
            if mode == "simulator:white_realistic":
                r_theme = "white_realistic"
            elif mode == "simulator:dark_realistic":
                r_theme = "dark_realistic"
            else:
                r_theme = "pink_realistic"
            vcfg_r = controller.cfg
            env = RealisticTrackEnvironment(
                theme=r_theme,
                direction=sim_dir,
                live_vision_cfg=vcfg_r,
            )
            # [V2 HOOK] External Unified Scenario Simulator wrapper (0 diff in realistic_sim.py)
            from src.sim_scenarios import RealisticSimAdapter, ScenarioEngine
            from src.perception import (
                AebConfig,
                HybridObstacleDetector,
                LeadVehicleDetector,
                LeadVehicleDetectorConfig,
                ObstacleDetectorConfig,
                PedestrianAebGate,
                PerceptionWorker,
                extract_fpv_road_bounds,
                render_pedestrian_overlay,
            )
            from src.planning import (
                AccConfig,
                AccPlanner,
                AdaptiveOvertakePlanner,
                OvertakeConfig,
                render_acc_overlay,
                render_obstacle_overtake_overlay,
            )
            with _state_lock:
                _sim_scenario_id = str(_state.get("scenario_id", "clean"))
                _aeb_on = bool(_state.get("aeb_enabled", True))
                _ovt_on = bool(_state.get("overtake_enabled", True))
                _acc_on = bool(_state.get("acc_enabled", True))
            _scenario_engine = ScenarioEngine(RealisticSimAdapter(env), scenario_id=_sim_scenario_id)
            _aeb_gate = PedestrianAebGate(AebConfig(enabled=_aeb_on, horizon_y=float(env.horizon_y)))
            _perc_worker = PerceptionWorker(include_obstacles=True, include_vehicles=True)
            _lead_det = LeadVehicleDetector(LeadVehicleDetectorConfig(horizon_y=float(env.horizon_y)))
            _obs_det = HybridObstacleDetector(ObstacleDetectorConfig(horizon_y=float(env.horizon_y)))
            _ovt_planner = AdaptiveOvertakePlanner(OvertakeConfig(enabled=_ovt_on))
            _acc_planner = AccPlanner(AccConfig(enabled=_acc_on))
            _sim_dets: list = []
            _sim_dets_ts: float = 0.0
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
            cmd_queue: LatencyQueue[tuple[float, float]] = LatencyQueue(5)  # 200ms FIFO latency @ 25 FPS

            raw_writer: Optional[cv2.VideoWriter] = None
            overlay_writer: Optional[cv2.VideoWriter] = None
            io_thread: Optional[threading.Thread] = None
            if record_enabled:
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
            measured_fps = fps

            try:
                while not _stop_event.is_set():
                    with _state_lock:
                        paused = bool(_state["paused"])
                        sim_mult = float(_state.get("sim_speed_mult", 1.0))
                        speed_cap_sim = float(_state.get("speed_cap", LIVE_SPEED_CAP))
                        show_overlay = bool(_state.get("show_overlay", True))
                        aeb_enabled_sim = bool(_state.get("aeb_enabled", True))
                        ovt_enabled_sim = bool(_state.get("overtake_enabled", True))
                        acc_enabled_sim = bool(_state.get("acc_enabled", True))
                    _aeb_gate.cfg.enabled = aeb_enabled_sim
                    _ovt_planner.cfg.enabled = ovt_enabled_sim
                    if not acc_enabled_sim and _acc_planner.cfg.enabled:
                        _acc_planner.reset()
                        _lead_det.reset()
                    _acc_planner.cfg.enabled = acc_enabled_sim
                    did_step_once = False
                    if paused:
                        if _step_once_event.wait(timeout=0.03):
                            _step_once_event.clear()
                            did_step_once = True
                        else:
                            next_tick = time.perf_counter()
                            continue

                    sim_time_s = step * dt
                    fpv = env.render_fpv(car.x, car.y, car.theta)
                    # [V2 HOOK] Step & composite scenario entities before vision_core / recording (no-op when clean)
                    _sc_metrics = _scenario_engine.step(dt=dt, ego_x_m=car.x, ego_y_m=car.y, ego_theta=car.theta)
                    fpv, _ = _scenario_engine.render_fpv(fpv, car.x, car.y, car.theta)
                    # Frame-locked sync inference in Simulator mode: every frame whenever approaching/visible
                    # (zero box blinking & instant 2-tick confirm), every 2nd frame in empty CLEAR / YIELD_STOP
                    if aeb_enabled_sim and _perc_worker.available:
                        if (_aeb_gate.state != "YIELD_STOP" and (_aeb_gate.state == "SLOWING" or bool(_sim_dets))) or (step % 2 == 0):
                            _sim_dets = _perc_worker.infer_sync(fpv, timestamp_s=sim_time_s)
                            _sim_dets_ts = sim_time_s
                    else:
                        _sim_dets = []
                    res = controller.process_frame(fpv, dt=dt, draw_overlay=True)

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
                    # [V2 HOOK] External Pedestrian AEB -> Lead-Vehicle Detection -> Obstacle Overtake -> ACC
                    algo_spd = 0.0 if (res.track_lost and cmd_speed == 0.0) else res.speed
                    _aeb_dec = _aeb_gate.update(
                        _sim_dets, fpv.shape[1], fpv.shape[0], now_s=sim_time_s, gear="D", result_ts_s=_sim_dets_ts
                    )
                    _sim_leads = _lead_det.detect(fpv, yolo_detections=_sim_dets, now_s=sim_time_s) if acc_enabled_sim else []
                    _acc_dec = _acc_planner.update(_sim_leads, now_s=sim_time_s, gear="D", is_new_frame=True)
                    _sim_lead_excl = _lead_det.get_obstacle_exclusions(now_s=sim_time_s) if acc_enabled_sim else []
                    # Mute/reset overtaking during Pedestrian YIELD_STOP, track_lost, OR whenever any lead vehicle is detected
                    if res.track_lost or _aeb_dec.state == "YIELD_STOP" or (acc_enabled_sim and (bool(_sim_leads) or bool(_sim_lead_excl) or _acc_dec.state in ("FOLLOW", "STOP_AND_GO"))):
                        _ovt_planner.reset()
                        _sim_obs = []
                    else:
                        _s_road_bounds = extract_fpv_road_bounds(controller, fpv.shape[1], fpv.shape[0])
                        _sim_obs = (
                            _obs_det.detect(
                                fpv,
                                yolo_detections=_sim_dets,
                                exclude_detections=_sim_lead_excl,
                                now_s=sim_time_s,
                                road_bounds=_s_road_bounds,
                            )
                            if ovt_enabled_sim
                            else []
                        )
                    _ovt_dec = _ovt_planner.update(_sim_obs, now_s=sim_time_s, gear="D", is_new_frame=True)
                    cmd_wheel, cmd_speed, algo_spd = _apply_fpv_overtake_cmd(
                        cmd_wheel, cmd_speed, algo_spd, _ovt_dec, speed_cap_sim
                    )
                    # [V2 HOOK] External Lead-Vehicle ACC (modulates speed only; strictly before AEB)
                    if _acc_dec.state == "STOP_AND_GO":
                        cmd_speed, algo_spd = 0.0, 0.0
                    elif _acc_dec.state == "FOLLOW":
                        cmd_speed = cmd_speed * _acc_dec.speed_scale
                        algo_spd = algo_spd * _acc_dec.speed_scale
                    # [V2 HOOK] External Pedestrian AEB safety gate (strictly preempts ACC, overtaking & lane following)
                    if _aeb_dec.state == "YIELD_STOP":
                        cmd_speed, cmd_wheel, algo_spd = 0.0, 50.0, 0.0
                    elif _aeb_dec.state == "SLOWING":
                        cmd_speed = min(cmd_speed, min(speed_cap_sim, LIVE_CORNER_FLOOR) * _aeb_dec.speed_scale)
                        algo_spd = algo_spd * _aeb_dec.speed_scale
                    delayed = cmd_queue.push_pop((cmd_wheel, cmd_speed))
                    act_w, act_s = delayed if delayed is not None else (50.0, 0.0)
                    car.update(act_w, act_s, dt)
                    log_wheel, log_speed = cmd_wheel, cmd_speed

                    on_track, laps = env.check_state(car.x, car.y)

                    if show_overlay:
                        mini = env.render_global_map(car.x, car.y, car.theta, size=128)
                        # [V2 HOOK] Draw synchronized scenario markers on minimap & Overtake + ACC + AEB overlays on FPV
                        mini = _scenario_engine.render_minimap_overlay(mini, env.map_w_px)
                        ov_with_obs = render_obstacle_overtake_overlay(
                            res.overlay_frame,
                            _ovt_dec,
                            aeb_state=_aeb_dec.state,
                            override_hud_cmd=(cmd_wheel, algo_spd),
                        )
                        ov_with_acc = render_acc_overlay(
                            ov_with_obs,
                            _acc_dec,
                            aeb_state=_aeb_dec.state,
                            overtake_state=_ovt_dec.state,
                            override_hud_cmd=(cmd_wheel, algo_spd) if _aeb_dec.state == "CLEAR" else None,
                        )
                        ov_with_aeb = render_pedestrian_overlay(
                            ov_with_acc,
                            _aeb_dec,
                            _aeb_gate.cfg,
                            override_hud_cmd=(cmd_wheel, algo_spd),
                        )
                        pip = _compose_fast_pip(
                            ov_with_aeb, mini, laps, on_track, env.off_track_events
                        )
                        tag = f"REALISTIC | {sim_dir.upper()} | 200ms | {sim_mult:g}x"
                        cv2.putText(pip, tag, (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 220, 255), 1, cv2.LINE_AA)
                        display_img = pip
                    else:
                        display_img = fpv

                    ok, buf = cv2.imencode(".jpg", display_img, [cv2.IMWRITE_JPEG_QUALITY, 70])
                    jpeg_bytes: Optional[bytes] = buf.tobytes() if ok else None
                    if jpeg_bytes is not None:
                        _publish_jpeg(jpeg_bytes)

                    if record_enabled and not log_q.full():
                        log_q.put((sim_time_s, step, log_wheel, log_speed, fpv, display_img.copy()))

                    if not did_step_once:
                        next_tick += dt / max(0.5, sim_mult)
                        _pace_until(next_tick)

                    now = time.perf_counter()
                    fps_frames += 1
                    if now - fps_t0 >= 0.5:
                        measured_fps = fps_frames / (now - fps_t0)
                        fps_t0 = now
                        fps_frames = 0

                    telem = {
                        "wheel": round(log_wheel, 1),
                        "speed": round(log_speed, 1),
                        "algo_speed": round(algo_spd, 1),
                        "laps": laps,
                        "off_track": env.off_track_events,
                        "elapsed_s": round(sim_time_s, 1),
                        "frame": step,
                        "scenario_metrics": _sc_metrics.to_summary_dict(),
                        "aeb_state": _aeb_dec.state,
                        "aeb_info": _aeb_dec.to_status_dict(),
                        "overtake_state": _ovt_dec.state,
                        "overtake_side": _ovt_dec.pass_side,
                        "overtake_reason": _ovt_dec.side_reason,
                        "acc_state": _acc_dec.state,
                        "acc_gap_depth": round(float(_acc_dec.gap_depth_norm), 3),
                    }
                    with _state_lock:
                        _state.update(telem)
                        _state["fps"] = round(measured_fps, 1)
                        _state["ctrl_fps"] = round(measured_fps, 1)
                        _state["stream_fps"] = round(measured_fps, 1)
                        _state["dt_ms"] = round(1000.0 / max(measured_fps, 0.1), 1)
                        if jpeg_bytes is not None:
                            _step_buffer.append((jpeg_bytes, telem))
                            _step_cursor = -1

                    step += 1
            finally:
                _perc_worker.stop(timeout_s=1.5)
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
                with _state_lock:
                    record_enabled = bool(_state.get("record_live", True))
                    _step_buffer.clear()
                    _step_cursor = -1
                _step_once_event.clear()

                raw_fps = cap.get(cv2.CAP_PROP_FPS)
                fps = raw_fps if (raw_fps and math.isfinite(raw_fps) and 1.0 < raw_fps <= 240.0) else 25.0
                dt = 1.0 / fps

                overlay_writer = None
                io_thread = None
                if record_enabled:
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
                            sim_mult = float(_state.get("sim_speed_mult", 1.0))
                            show_overlay = bool(_state.get("show_overlay", True))
                        did_step_once = False
                        if paused:
                            if _step_once_event.wait(timeout=0.03):
                                _step_once_event.clear()
                                did_step_once = True
                            else:
                                next_tick = time.perf_counter()
                                continue

                        ok_read, frame = cap.read()
                        if not ok_read:
                            break

                        # Resize once to 640x360 so vision + overlay + streaming stay < 10ms
                        small = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
                        res = controller.process_frame(small, dt=dt, draw_overlay=True)
                        vid_t_s = step * dt
                        try:
                            lap_st = _lap_counter.update(
                                small, vid_t_s, res.wheel, res.speed, res.track_lost
                            )
                        except Exception:
                            lap_st = LapState()
                        display_frame = res.overlay_frame if show_overlay else small
                        ok_enc, buf = cv2.imencode(
                            ".jpg", display_frame, [cv2.IMWRITE_JPEG_QUALITY, 70]
                        )
                        jpeg_bytes = buf.tobytes() if ok_enc else None
                        if jpeg_bytes is not None:
                            _publish_jpeg(jpeg_bytes)

                        if record_enabled and not log_q.full():
                            log_q.put(
                                (
                                    vid_t_s,
                                    step,
                                    res.wheel,
                                    res.speed,
                                    None,
                                    display_frame,
                                    lap_st.lap_count,
                                    lap_st.current_lap_s,
                                    lap_st.last_lap_s,
                                    lap_st.best_lap_s,
                                )
                            )

                        if not did_step_once:
                            next_tick += dt / max(0.5, sim_mult)
                            _pace_until(next_tick)

                        now = time.perf_counter()
                        fps_frames += 1
                        if now - fps_t0 >= 0.5:
                            measured_fps = fps_frames / (now - fps_t0)
                            fps_t0 = now
                            fps_frames = 0

                        telem = {
                            "wheel": round(res.wheel, 1),
                            "speed": round(res.speed, 1),
                            "algo_speed": round(res.speed, 1),
                            "laps": lap_st.lap_count,
                            "lap_count": lap_st.lap_count,
                            "current_lap_s": lap_st.current_lap_s,
                            "last_lap_s": lap_st.last_lap_s,
                            "best_lap_s": lap_st.best_lap_s,
                            "lap_times": lap_st.lap_times,
                            "off_track": 0,
                            "elapsed_s": round(vid_t_s, 1),
                            "frame": step,
                        }
                        with _state_lock:
                            _state.update(telem)
                            _state["fps"] = round(measured_fps, 1)
                            _state["ctrl_fps"] = round(measured_fps, 1)
                            _state["stream_fps"] = round(measured_fps, 1)
                            _state["dt_ms"] = round(1000.0 / max(measured_fps, 0.1), 1)
                            if jpeg_bytes is not None:
                                _step_buffer.append((jpeg_bytes, telem))
                                _step_cursor = -1

                        step += 1
                finally:
                    cap.release()
                    _stop_io_worker(log_q, io_thread, None, overlay_writer)
    finally:
        with _state_lock:
            _state["running"] = False
            _state["paused"] = False
            _step_cursor = -1
        _step_once_event.clear()
        auth = get_control_authority()
        auth.release(ControlOwner.FPV_AUTO)
        auth.release(ControlOwner.FPV_MANUAL)


def _clear_run_artifacts() -> None:
    """Remove any stale run artifacts from RUN_DIR (ignoring missing files)."""
    for name in ALLOWED_ARTIFACTS:
        try:
            (RUN_DIR / name).unlink(missing_ok=True)
        except OSError:
            pass


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    """Guarantee hardware E-STOP, FFmpeg/VideoWriter flush, temp upload cleanup, and MJPEG wake on shutdown."""
    global _session_video_dir, DATA_DIR, _cached_videos
    _shutdown_event.clear()
    _clear_run_artifacts()
    if _session_video_dir is None:
        _session_video_dir = tempfile.TemporaryDirectory(prefix="rc_session_videos_")
        DATA_DIR = Path(_session_video_dir.name)
        _cached_videos = _list_videos()
    try:
        yield
    finally:
        _shutdown_event.set()
        with _jpeg_cond:
            _jpeg_cond.notify_all()
        try:
            await api_emergency_stop()
        except Exception:
            pass
        await asyncio.to_thread(_wait_raw_copy, 5.0)
        shutdown_overhead_drive()
        shutdown_referee()
        _cleanup_session_video_dir()


app = FastAPI(
    title="Autonomous RC Control — KISS Dashboard",
    version="1.3.0",
    lifespan=_lifespan,
)


STATIC_DIR = Path(__file__).resolve().parent / "static"


class _NoCacheStaticFiles(StaticFiles):
    """Serve dashboard static assets with Cache-Control: no-cache for instant reloads."""

    async def get_response(self, path: str, scope) -> Response:
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


app.include_router(referee_router)
app.include_router(overhead_drive_router)
app.mount("/static", _NoCacheStaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
async def index() -> FileResponse:
    """Serve the Pit-Wall web dashboard HTML with no-cache headers."""
    return FileResponse(
        STATIC_DIR / "index.html",
        media_type="text/html",
        headers={"Cache-Control": "no-cache"},
    )


@app.get("/video_feed")
async def video_feed(request: Request) -> StreamingResponse:
    """Event-driven MJPEG Consumer streaming each new `latest_jpeg_frame` immediately."""
    async def frame_generator() -> AsyncGenerator[bytes, None]:
        last_seq = -1
        while not _shutdown_event.is_set():
            if await request.is_disconnected():
                break
            seq, frame_bytes = await asyncio.to_thread(_wait_next_jpeg, last_seq, 0.5)
            if _shutdown_event.is_set() or await request.is_disconnected():
                break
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
    if str(snapshot.get("mode", "")).startswith("simulator"):
        snapshot["lap_count"] = int(snapshot.get("laps", 0))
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
    """Toggle real-time vision overlay, recording, and live speed cap/floor."""
    for field_name, val in (
        ("speed_cap", req.speed_cap),
        ("corner_floor", req.corner_floor),
        ("manual_speed", req.manual_speed),
        ("sim_speed_mult", req.sim_speed_mult),
    ):
        if val is not None and not math.isfinite(float(val)):
            raise HTTPException(status_code=400, detail=f"Non-finite value for {field_name}")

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
        # [V2 HOOK] Stopped-only scenario switching for SIM · FPV ONLY
        if req.scenario is not None:
            from src.sim_scenarios import normalize_scenario_id
            norm_sid = normalize_scenario_id(req.scenario)
            if norm_sid is None:
                raise HTTPException(status_code=400, detail=f"Invalid scenario: {req.scenario}")
            if norm_sid == "parking_bay":
                raise HTTPException(
                    status_code=400,
                    detail="Parking Bay scenario is only available in Overhead Drive Simulator",
                )
            if _state["running"]:
                return {
                    "ok": False,
                    "rejected": True,
                    "message": "Stop simulator before changing scenario",
                    "scenario_id": _state.get("scenario_id", "clean"),
                }
            _state["scenario_id"] = norm_sid
            _state["scenario_metrics"] = None
        if req.aeb_enabled is not None:
            _state["aeb_enabled"] = bool(req.aeb_enabled)
            if not _state["aeb_enabled"]:
                _state["aeb_state"] = "CLEAR"
        if req.overtake_enabled is not None:
            _state["overtake_enabled"] = bool(req.overtake_enabled)
            if not _state["overtake_enabled"]:
                _state["overtake_state"] = "LANE_KEEP"
                _state["overtake_side"] = None
        if req.acc_enabled is not None:
            _state["acc_enabled"] = bool(req.acc_enabled)
            if not _state["acc_enabled"]:
                _state["acc_state"] = "CRUISE"
                _state["acc_gap_depth"] = 0.0
        if req.sim_speed_mult is not None:
            v_mult = float(req.sim_speed_mult)
            if v_mult < 0.75:
                _state["sim_speed_mult"] = 0.5
            elif v_mult >= 1.5:
                _state["sim_speed_mult"] = 2.0
            else:
                _state["sim_speed_mult"] = 1.0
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
        return {"ok": False, "error": "Control authority locked by OVERHEAD_AUTO — stop Overhead Drive first"}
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
            if get_control_authority().owner == ControlOwner.OVERHEAD_AUTO:
                continue
            thr = float(data.get("throttle", 0.0))
            steer = float(data.get("steering", 50.0))
            await asyncio.to_thread(_apply_manual_command, thr, steer)
    except (WebSocketDisconnect, Exception):
        # Safety: immediately zero throttle on disconnect
        try:
            await asyncio.to_thread(_apply_manual_command, 0.0, 50.0)
        except OSError:
            pass


class StepRequest(BaseModel):
    delta: int


@app.post("/api/pause")
async def api_pause() -> dict:
    """Toggle pause state in Simulator or Recorded Video mode."""
    global _step_cursor
    snap_jpeg: Optional[bytes] = None
    with _state_lock:
        if _state["running"] and not _state["mode"].startswith("live:"):
            _state["paused"] = not _state["paused"]
            # Snapping back to live head on resume if user scrubbed backward while paused
            if not _state["paused"] and _step_cursor != -1 and _step_buffer:
                snap_jpeg, head_telem = _step_buffer[-1]
                _state.update(head_telem)
                _step_cursor = -1
        paused_now = _state["paused"]
    if snap_jpeg is not None:
        _publish_jpeg(snap_jpeg)
    return {"ok": True, "paused": paused_now}


@app.post("/api/step")
async def api_step(req: StepRequest) -> dict:
    """Step one frame backward (-1) in display buffer or forward (+1) while paused in Sim/Video."""
    global _step_cursor
    if req.delta not in (-1, 1):
        raise HTTPException(status_code=400, detail="delta must be -1 or 1")

    pub_jpeg: Optional[bytes] = None
    with _state_lock:
        if not (_state["running"] and _state["paused"] and not _state["mode"].startswith("live:")):
            return {"ok": False, "frame": _state["frame"]}

        if req.delta == -1:
            if len(_step_buffer) >= 2:
                if _step_cursor == -1:
                    _step_cursor = len(_step_buffer) - 2
                else:
                    _step_cursor = max(0, _step_cursor - 1)
                pub_jpeg, telem = _step_buffer[_step_cursor]
                _state.update(telem)
        else:
            if _step_cursor != -1 and _step_cursor < len(_step_buffer) - 1:
                _step_cursor += 1
                pub_jpeg, telem = _step_buffer[_step_cursor]
                _state.update(telem)
                if _step_cursor >= len(_step_buffer) - 1:
                    _step_cursor = -1
            else:
                _step_once_event.set()
        cur_frame = _state["frame"]

    if pub_jpeg is not None:
        _publish_jpeg(pub_jpeg)
    return {"ok": True, "frame": cur_frame}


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
        _clear_run_artifacts()
        _lap_counter.reset()
        _stop_event.clear()
        _manual_throttle = 0.0
        _manual_steering = 50.0
        _manual_cmd_ts = 0.0
        _last_dispatched_manual = (0.0, 50.0)
        _state["running"] = True
        _state["paused"] = False
        _state["laps"] = 0
        _state["lap_count"] = 0
        _state["current_lap_s"] = 0.0
        _state["last_lap_s"] = None
        _state["best_lap_s"] = None
        _state["lap_times"] = []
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
    global _worker_thread, _step_cursor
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
            _step_buffer.clear()
            _step_cursor = -1
            _step_once_event.clear()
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
