"""Main-process Overhead Autonomous Driving service with independent 20 ms watchdog.

Architecture guarantees:
- Consumes read-only OverheadWorldState from the existing RefereeProcessManager
  in `live` mode (zero duplicate USB camera ownership), or runs
  ClosedLoopOverheadSim in `sim` mode.
- Enforces platform-wide ControlAuthorityLock (retaining OVERHEAD_AUTO during
  SAFETY_PAUSE; releasing on disconnect, IDLE, or after stopping on E_STOP).
- Independent 20 ms watchdog thread guarantees throttle=0, steer=50 within
  <= 50 ms on LOST tracking, stale overhead feed (> 250-300 ms), or manual E_STOP.
- Sends set_drive_overlay(None) on disconnect so arrows/arcs never linger on
  the Overhead Referee tab.
"""

from __future__ import annotations

import atexit
import csv
from datetime import datetime
import math
from pathlib import Path
import threading
import time
from typing import Any, Callable, Optional

import cv2
import numpy as np

from src.overhead_drive.authority import (
    ControlAuthorityLock,
    ControlOwner,
    get_control_authority,
    get_shared_car_registry,
)
from src.overhead_drive.closed_loop_sim import ClosedLoopOverheadSim
from src.overhead_drive.controller import (
    OverheadPurePursuitController,
    canonicalize_centerline_cw,
)
from src.overhead_drive.fpv_recorder import (
    DEFAULT_FPV_RTSP_URL,
    PIP_H,
    PIP_W,
    PassiveFpvRecorder,
    render_fpv_offline_jpeg,
)
from src.overhead_drive.types import (
    DriveControlOutput,
    DriveOverlayHint,
    OverheadDriveConfig,
    OverheadDriveState,
)
from src.perception import (
    AebConfig,
    AebDecision,
    HybridObstacleDetector,
    ObstacleDetectorConfig,
    PedestrianAebGate,
    PerceptionWorker,
    render_pedestrian_overlay,
)
from src.planning import (
    AdaptiveOvertakePlanner,
    OvertakeConfig,
    OvertakeDecision,
    render_obstacle_overtake_overlay,
)
from src.referee.calibration import list_profiles
from src.referee.camera_discovery import (
    discover_usb_cameras,
    load_last_camera_index,
    select_preferred_usb_camera,
)
from src.referee.exporter import RaceArtifactRecorder
from src.referee.router import get_referee_manager
from src.referee.types import CarPose, OverheadWorldState, TrackGeometry
from src.referee.worker import PROFILES_DIR, _draw_checkered_finish_line

OVERHEAD_EXPORTS_ROOT = Path("runs/overhead_drive")

TELEMETRY_CSV_HEADER = [
    "t_s",
    "frame_id",
    "fsm_state",
    "stop_reason",
    "car_status",
    "x",
    "y",
    "heading_rad",
    "axis_angle_rad",
    "speed_px_s",
    "wheel_pct",
    "speed_pct",
    "speed_cap",
    "l_eff",
    "kappa_ahead",
    "cte_px",
    "wheelbase_px",
    "frame_age_ms",
    "gear",
    "sim_pipeline",
    "scenario_id",
    "collision_count",
    "nearest_ped_px",
    "nearest_obs_px",
    "lead_gap_px",
    "in_parking_bay",
]


def _world_state_from_dict(data: Optional[dict[str, Any]]) -> Optional[OverheadWorldState]:
    """Reconstruct an immutable OverheadWorldState from RefereeProcessManager's JSON dict."""
    if not data or not isinstance(data, dict):
        return None
    tr = data.get("track") or {}
    cl_raw = tr.get("centerline_waypoints") or []
    cl_pts = tuple((float(p[0]), float(p[1])) for p in cl_raw if len(p) >= 2)
    track = TrackGeometry(
        proc_width=int(tr.get("proc_width", 640)),
        proc_height=int(tr.get("proc_height", 360)),
        padding_ratio=float(tr.get("padding_ratio", 0.14)),
        centerline_waypoints=cl_pts,
        mean_road_half_width_px=float(tr.get("mean_road_half_width_px", 28.0)),
        has_homography=bool(tr.get("has_homography", False)),
        has_mask=bool(tr.get("has_mask", False)),
    )
    cars: dict[str, CarPose] = {}
    for cid, cd in (data.get("cars") or {}).items():
        cars[cid] = CarPose(
            car_id=str(cd.get("car_id", cid)),
            x=float(cd.get("x", 0.0)),
            y=float(cd.get("y", 0.0)),
            heading_rad=float(cd["heading_rad"]) if cd.get("heading_rad") is not None else None,
            heading_valid=bool(cd.get("heading_valid", False)),
            vx=float(cd.get("vx", 0.0)),
            vy=float(cd.get("vy", 0.0)),
            confidence=float(cd.get("confidence", 0.0)),
            status=str(cd.get("status", "LOST")),
            is_moving=bool(cd.get("is_moving", False)),
            off_track_pct=float(cd.get("off_track_pct", 0.0)),
            is_off_track=bool(cd.get("is_off_track", False)),
            off_track_event=bool(cd.get("off_track_event", False)),
            axis_angle_rad=float(cd["axis_angle_rad"]) if cd.get("axis_angle_rad") is not None else None,
        )
    return OverheadWorldState(
        timestamp_s=float(data.get("timestamp_s", 0.0)),
        frame_id=int(data.get("frame_id", 0)),
        source=str(data.get("source", "")),
        cars=cars,
        track=track,
    )


def render_sim_drive_overlay(
    topdown_bgr: np.ndarray,
    track_mask: Optional[np.ndarray],
    world_state: Optional[OverheadWorldState],
    out: DriveControlOutput,
    direction: str,
    laps: int,
    lpm: float,
    off_track: int,
    latency_ms: int,
    gear: str = "D",
) -> np.ndarray:
    """Render full Overhead Drive diagnostic overlay on topdown closed-loop sim frame."""
    img = topdown_bgr.copy()
    h, w = img.shape[:2]

    if track_mask is not None and track_mask.shape[:2] == (h, w):
        tint = np.zeros_like(img)
        tint[track_mask > 0] = (55, 175, 70)
        cv2.addWeighted(tint, 0.14, img, 1.0, 0, img)
        contours, _ = cv2.findContours(track_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, contours, -1, (70, 215, 150), 1, cv2.LINE_AA)

    if world_state is not None and world_state.track.has_centerline:
        pts_arr = canonicalize_centerline_cw(world_state.track.centerline_waypoints, direction=direction)
        if len(pts_arr) >= 12:
            poly = np.round(pts_arr).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(img, [poly], isClosed=True, color=(190, 185, 70), thickness=1, lineType=cv2.LINE_AA)
            # Prominent CW/CCW directional arrows (visible before Start and during Driving)
            n_cl = len(pts_arr)
            n_arrows = 10
            for k in range(n_arrows):
                i0 = (k * n_cl) // n_arrows
                i1 = (i0 + max(2, n_cl // 42)) % n_cl
                p0 = (int(round(pts_arr[i0, 0])), int(round(pts_arr[i0, 1])))
                p1 = (int(round(pts_arr[i1, 0])), int(round(pts_arr[i1, 1])))
                cv2.arrowedLine(img, p0, p1, (0, 215, 255), 2, cv2.LINE_AA, tipLength=0.45)

            # Checkered racing Start/Finish line perpendicular to centerline at start waypoint (display overlay only)
            s_pt = pts_arr[0]
            t_vec = pts_arr[2] - pts_arr[-2]
            t_norm = float(np.linalg.norm(t_vec))
            if t_norm > 1e-3:
                nx_f, ny_f = -float(t_vec[1]) / t_norm, float(t_vec[0]) / t_norm
                half_w = max(12.0, float(world_state.track.mean_road_half_width_px) + 2.0)
                fp1 = (float(s_pt[0]) - nx_f * half_w, float(s_pt[1]) - ny_f * half_w)
                fp2 = (float(s_pt[0]) + nx_f * half_w, float(s_pt[1]) + ny_f * half_w)
                _draw_checkered_finish_line(img, fp1, fp2, label="FINISH", rows=2, cell_px=5.0)

    # Planned steering arc & lookahead point
    if len(out.planned_arc) >= 2:
        arc_poly = np.array([[int(round(p[0])), int(round(p[1]))] for p in out.planned_arc], dtype=np.int32)
        cv2.polylines(img, [arc_poly], isClosed=False, color=(40, 170, 255), thickness=2, lineType=cv2.LINE_AA)
    if out.lookahead_point is not None:
        lx, ly = int(round(out.lookahead_point[0])), int(round(out.lookahead_point[1]))
        cv2.circle(img, (lx, ly), 6, (255, 230, 0), 2, cv2.LINE_AA)
        cv2.circle(img, (lx, ly), 2, (255, 255, 255), -1, cv2.LINE_AA)

    # Car footprint + forward heading arrow
    pose = world_state.cars.get("Car A") if world_state is not None else None
    if pose is not None and pose.status != "LOST":
        cx, cy = pose.x, pose.y
        hdg = out.heading_rad if out.heading_rad is not None else (pose.heading_rad or 0.0)
        rect = ((cx, cy), (26.0, 14.0), math.degrees(hdg))
        box = np.int32(np.round(cv2.boxPoints(rect)))
        col = (40, 55, 255) if out.fsm_state == "E_STOP" else (80, 255, 120)
        cv2.polylines(img, [box], isClosed=True, color=col, thickness=2, lineType=cv2.LINE_AA)
        p0 = (int(round(cx)), int(round(cy)))
        p1 = (int(round(cx + 26.0 * math.cos(hdg))), int(round(cy + 26.0 * math.sin(hdg))))
        cv2.arrowedLine(img, p0, p1, col, 2, cv2.LINE_AA, tipLength=0.35)

    # Top compact HUD bar
    cv2.rectangle(img, (0, 0), (w, 28), (16, 20, 28), -1)
    st_colors = {
        "IDLE": (180, 195, 215),
        "DRIVING": (80, 240, 140),
        "SAFETY_PAUSE": (40, 195, 255),
        "E_STOP": (70, 70, 255),
    }
    st_col = st_colors.get(out.fsm_state, (220, 225, 235))
    gear_u = "R" if str(gear).upper() == "R" else "D"
    x_txt = 10
    if gear_u == "R":
        cv2.rectangle(img, (6, 4), (54, 24), (24, 95, 235), -1)
        cv2.putText(img, "REV", (13, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
        x_txt = 62
    hud = (
        f"OVERHEAD DRIVE | {gear_u} | {direction.upper()} | {out.fsm_state} | "
        f"L:{laps} ({lpm:.1f} LPM) | Off:{off_track} | Delay:{latency_ms}ms"
    )
    cv2.putText(img, hud, (x_txt, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, st_col, 1, cv2.LINE_AA)
    return img


class OverheadDriveService:
    """Main-process controller + independent 20 ms safety watchdog for Overhead Drive."""

    def __init__(
        self,
        authority: Optional[ControlAuthorityLock] = None,
        world_state_provider: Optional[Callable[[], Optional[OverheadWorldState]]] = None,
        actuator_callback: Optional[Callable[[float, float], None]] = None,
        live_source_starter: Optional[Callable[[], str]] = None,
        live_jpegs_provider: Optional[Callable[[], tuple[int, Optional[bytes], Optional[bytes]]]] = None,
    ) -> None:
        self._lock = threading.Lock()
        self._authority = authority or get_control_authority()
        self._world_state_provider = world_state_provider
        self._actuator_callback = actuator_callback
        self._live_source_starter = live_source_starter
        self._live_jpegs_provider = live_jpegs_provider

        self._cfg = OverheadDriveConfig()
        self._ctrl = OverheadPurePursuitController(self._cfg)
        self._mode: str = "sim"  # "sim" | "live"
        self._connected: bool = False
        self._stop_event = threading.Event()
        self._ctrl_thread: Optional[threading.Thread] = None
        self._watchdog_thread: Optional[threading.Thread] = None

        self._sim: Optional[ClosedLoopOverheadSim] = None
        self._car_hw: Optional[Any] = None  # Lazy src.hardware.car_control.CarController
        self._fpv_recorder = PassiveFpvRecorder(tcp_probe_timeout_s=0.8)
        self._fpv_source_url: str = DEFAULT_FPV_RTSP_URL
        self._fpv_bound_to_referee: bool = False
        self._run_recorder = RaceArtifactRecorder(base_dir=OVERHEAD_EXPORTS_ROOT)
        self._perception_worker = PerceptionWorker(include_obstacles=True)
        self._aeb_gate = PedestrianAebGate(AebConfig.for_overhead_sim(enabled=True))
        self._last_aeb_decision = AebDecision(state="CLEAR")
        self._obs_det = HybridObstacleDetector(ObstacleDetectorConfig.for_overhead_sim())
        self._ovt_planner = AdaptiveOvertakePlanner(OvertakeConfig.for_overhead_sim(enabled=True))
        self._last_ovt_decision = OvertakeDecision(state="LANE_KEEP")
        self._live_fpv_last_seq: int = -1
        self._last_live_safety_sig: tuple[str, str] = ("CLEAR", "LANE_KEEP")

        self._run_started_wall_s: Optional[float] = None
        self._elapsed_s: float = 0.0
        self._export_ready: bool = False
        self._last_export_id: Optional[str] = None
        self._last_export_dir: Optional[Path] = None

        # Standalone live metrics & distinct-frame recording / telemetry CSV state
        self._live_laps: int = 0
        self._live_lpm: float = 0.0
        self._live_off_track: int = 0
        self._live_prev_path_idx: Optional[int] = None
        self._live_accum_progress: float = 0.0
        self._live_last_metric_frame_id: int = -1
        self._last_rec_jpeg_seq: int = -1
        self._telemetry_fp: Optional[Any] = None
        self._telemetry_writer: Optional[Any] = None
        self._last_telemetry_frame_id: int = -1
        # Non-flooding UDP dispatch tracking (send only on new frame_id or FSM transition)
        self._last_dispatched_frame_id: int = -1
        self._last_dispatched_fsm: str = ""
        self._last_stop_refresh_s: float = 0.0
        self._last_config_rejected: bool = False
        self._live_cal_corner_floor: float = 14.5

        self._last_output = DriveControlOutput()
        self._last_world_state: Optional[OverheadWorldState] = None
        self._last_ws_recv_s: float = 0.0
        self._last_overlay_push_s: float = 0.0
        self._control_fps: float = 0.0
        self._last_message: str = "Disconnected (select Closed-Loop Sim or Live Overhead Camera)"

        self._jpeg_lock = threading.Lock()
        self._latest_jpeg: Optional[bytes] = None
        self._jpeg_seq: int = 0
        self._fpv_pip_jpeg: bytes = render_fpv_offline_jpeg("FPV OFFLINE")
        self._fpv_pip_seq: int = 0
        self._last_sim_pip_ts: float = 0.0
        self._atexit_registered = False

    def _send_actuator(self, wheel_pct: float, speed_pct: float) -> None:
        if self._actuator_callback is not None:
            try:
                self._actuator_callback(float(wheel_pct), float(speed_pct))
            except Exception:
                pass
            return
        if self._mode == "live" and self._car_hw is not None:
            try:
                self._car_hw.drive(throttle_pct=float(speed_pct), steering_pct=float(wheel_pct))
            except Exception:
                pass

    def _ensure_hw_connected(self) -> tuple[bool, str]:
        if self._actuator_callback is not None:
            return True, "Custom actuator ready"
        if self._car_hw is not None:
            return True, "Hardware ready"
        try:
            from src.hardware.calibration import load_calibration
            from src.hardware.car_control import CarController

            cal = load_calibration(enabled=True)
            self._live_cal_corner_floor = float(cal.live_corner_floor)
            if self._cfg.gear == "D":
                self._cfg.live_corner_floor = self._live_cal_corner_floor
                self._ctrl.update_config(self._cfg)

            def _make_car() -> Any:
                c = CarController(config=cal.to_car_config())
                c.start()
                return c

            car, created = get_shared_car_registry().acquire_or_create(_make_car, owner_tag="overhead_drive")
            self._car_hw = car
            mode_note = f"profile: {cal.profile_name}" if created else "reused shared controller"
            return True, f"Connected to RC Car UDP controller ({mode_note})"
        except Exception as exc:
            self._car_hw = None
            return False, f"Failed to open RC Car UDP controller: {exc}"

    def _release_hw(self) -> None:
        if self._car_hw is not None:
            try:
                self._car_hw.drive(throttle_pct=0.0, steering_pct=50.0)
            except Exception:
                pass
            get_shared_car_registry().release_owned(owner_tag="overhead_drive")
            self._car_hw = None

    def _publish_sim_jpeg(self, frame_bgr: np.ndarray) -> None:
        ok, enc = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 76])
        if not ok:
            return
        with self._jpeg_lock:
            self._latest_jpeg = enc.tobytes()
            self._jpeg_seq += 1

    def get_latest_jpeg(self) -> tuple[int, Optional[bytes]]:
        if self._mode == "live":
            return get_referee_manager().get_latest_jpeg()
        with self._jpeg_lock:
            return self._jpeg_seq, self._latest_jpeg

    def _publish_sim_fpv_pip(self, fpv_bgr: np.ndarray, force: bool = False) -> None:
        now = time.perf_counter()
        if not force and (now - self._last_sim_pip_ts) < 0.095:  # ~10 FPS PiP
            return
        self._last_sim_pip_ts = now
        small = cv2.resize(fpv_bgr, (PIP_W, PIP_H), interpolation=cv2.INTER_AREA)
        ok, enc = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        if ok:
            with self._jpeg_lock:
                self._fpv_pip_jpeg = enc.tobytes()
                self._fpv_pip_seq += 1

    def get_latest_fpv_pip_jpeg(self) -> tuple[int, bytes]:
        if self._mode == "live":
            seq, jpg = self._fpv_recorder.get_latest_pip_jpeg()
            if jpg is not None:
                return seq, jpg
            return 0, render_fpv_offline_jpeg("FPV OFFLINE", sub="Check car Wi-Fi")
        with self._jpeg_lock:
            return self._fpv_pip_seq, self._fpv_pip_jpeg

    def switch_live_camera(self, cam_index: int) -> tuple[bool, str]:
        """Switch the shared overhead worker to a specific USB camera index while in Live mode."""
        mgr = get_referee_manager()
        mgr.ensure_started()
        mgr.send_command({"action": "set_source", "source": f"usb:{int(cam_index)}"}, auto_start=True)
        with self._lock:
            self._last_message = f"Switched Live Overhead to USB Camera {int(cam_index)}"
            return True, self._last_message

    def _auto_start_live_camera(self) -> str:
        """Ensure shared RefereeProcessManager is running on external USB camera & load latest profile."""
        if self._live_source_starter is not None:
            return self._live_source_starter()
        if self._world_state_provider is not None:
            return "Attached to injected live overhead vision"

        mgr = get_referee_manager()
        st = mgr.get_status()
        cur_src = str(st.get("source", ""))
        if not mgr.is_running():
            cams = discover_usb_cameras()
            saved_idx = load_last_camera_index()
            cam_idx = select_preferred_usb_camera(cams, saved_index=saved_idx)
            mgr.ensure_started()
            mgr.send_command({"action": "set_source", "source": f"usb:{cam_idx}"}, auto_start=True)
            note = f"Auto-opened USB Camera {cam_idx}"
        else:
            note = f"Shared {cur_src or 'overhead'} active"

        # Auto-load most recent saved calibration profile if track is not yet calibrated
        st2 = mgr.get_status()
        if not st2.get("has_centerline"):
            profs = list_profiles(PROFILES_DIR)
            if profs:
                chosen = "lab_track" if "lab_track" in profs else profs[-1]
                mgr.send_command({"action": "load_profile", "name": chosen}, auto_start=False)
                note += f" (loaded profile '{chosen}')"
        return note

    def _resolve_live_metrics_locked(self) -> tuple[int, float, int]:
        """Return (laps, lpm, off_track_events) isolated to Overhead Drive (no stale Referee bleed in IDLE)."""
        if self._ctrl.fsm_state in ("DRIVING", "SAFETY_PAUSE"):
            mgr = get_referee_manager()
            if mgr.is_running():
                ref_st = mgr.get_status()
                if ref_st.get("race_state") == "RACING":
                    car_a = (ref_st.get("cars") or {}).get("Car A") or {}
                    return (
                        int(car_a.get("laps", 0)),
                        float(car_a.get("lpm", 0.0)),
                        int(car_a.get("fouls", 0)),
                    )
        return self._live_laps, self._live_lpm, self._live_off_track

    def _reset_live_metrics_locked(self) -> None:
        self._live_laps = 0
        self._live_lpm = 0.0
        self._live_off_track = 0
        self._live_prev_path_idx = None
        self._live_accum_progress = 0.0
        self._live_last_metric_frame_id = -1

    def _update_live_metrics_locked(self, ws: Optional[OverheadWorldState], now_s: float) -> None:
        """Update standalone live lap, LPM, and off-track counters from distinct OverheadWorldState frames."""
        if ws is None or ws.frame_id == self._live_last_metric_frame_id:
            return
        self._live_last_metric_frame_id = ws.frame_id
        pose = ws.cars.get("Car A")
        if pose is None or pose.status == "LOST":
            return

        if pose.off_track_event:
            self._live_off_track += 1

        n_pts = len(self._ctrl._path_pts)
        cur_idx = self._ctrl._last_path_idx
        if n_pts >= 12 and cur_idx is not None:
            if self._live_prev_path_idx is not None:
                delta_idx = (int(cur_idx) - int(self._live_prev_path_idx)) % n_pts
                if 0 < delta_idx < (n_pts // 2):
                    self._live_accum_progress += float(delta_idx) / float(n_pts)
                    while self._live_accum_progress >= 1.0:
                        self._live_accum_progress -= 1.0
                        self._live_laps += 1
                        if self._run_started_wall_s is not None:
                            elapsed_m = max(1e-3, (now_s - self._run_started_wall_s) / 60.0)
                            self._live_lpm = round(self._live_laps / elapsed_m, 2)
            self._live_prev_path_idx = int(cur_idx)

    def _open_telemetry_csv_locked(self, out_dir: Path) -> None:
        self._close_telemetry_csv_locked()
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            self._telemetry_fp = open(out_dir / "telemetry.csv", "w", newline="", encoding="utf-8")
            self._telemetry_writer = csv.writer(self._telemetry_fp)
            self._telemetry_writer.writerow(TELEMETRY_CSV_HEADER)
            self._telemetry_fp.flush()
            self._last_telemetry_frame_id = -1
        except Exception:
            self._telemetry_fp = None
            self._telemetry_writer = None

    def _log_telemetry_row_locked(
        self,
        ws: Optional[OverheadWorldState],
        out: DriveControlOutput,
        now_s: float,
    ) -> None:
        if self._telemetry_writer is None or ws is None:
            return
        if ws.frame_id == self._last_telemetry_frame_id:
            return
        self._last_telemetry_frame_id = ws.frame_id
        pose = ws.cars.get("Car A")
        t_s = (
            round(self._sim.sim_time_s, 3)
            if (self._mode == "sim" and self._sim is not None)
            else round(max(0.0, now_s - self._run_started_wall_s), 3)
            if self._run_started_wall_s is not None
            else round(self._elapsed_s, 3)
        )
        frame_age_ms = (
            float(self._sim.latency_ms)
            if (self._mode == "sim" and self._sim is not None)
            else round(max(0.0, (now_s - ws.timestamp_s) * 1000.0), 1)
        )
        speed_px_s = round(math.hypot(pose.vx, pose.vy), 2) if pose is not None else 0.0
        try:
            self._telemetry_writer.writerow([
                t_s,
                ws.frame_id,
                out.fsm_state,
                out.stop_reason,
                pose.status if pose is not None else "LOST",
                round(pose.x, 2) if pose is not None else "",
                round(pose.y, 2) if pose is not None else "",
                round(out.heading_rad, 4) if out.heading_rad is not None else "",
                round(pose.axis_angle_rad, 4) if (pose is not None and pose.axis_angle_rad is not None) else "",
                speed_px_s,
                round(out.wheel_pct, 2),
                round(out.speed_pct, 2),
                round(self._cfg.speed_cap, 2),
                round(out.l_eff, 2),
                round(out.local_curvature, 5),
                round(out.cross_track_err_px, 2),
                round(self._cfg.wheelbase_px, 2),
                frame_age_ms,
                self._cfg.gear,
                "overhead_fpv" if self._mode == "sim" else "live",
                self._cfg.scenario_id if self._mode == "sim" else "clean",
                (
                    self._sim.scenario_engine.last_metrics.collision_count
                    if (self._mode == "sim" and self._sim is not None)
                    else 0
                ),
                (
                    round(self._sim.scenario_engine.last_metrics.nearest_pedestrian_dist_px, 1)
                    if (
                        self._mode == "sim"
                        and self._sim is not None
                        and self._sim.scenario_engine.last_metrics.nearest_pedestrian_dist_px is not None
                    )
                    else ""
                ),
                (
                    round(self._sim.scenario_engine.last_metrics.nearest_obstacle_dist_px, 1)
                    if (
                        self._mode == "sim"
                        and self._sim is not None
                        and self._sim.scenario_engine.last_metrics.nearest_obstacle_dist_px is not None
                    )
                    else ""
                ),
                (
                    round(self._sim.scenario_engine.last_metrics.lead_vehicle_gap_px, 1)
                    if (
                        self._mode == "sim"
                        and self._sim is not None
                        and self._sim.scenario_engine.last_metrics.lead_vehicle_gap_px is not None
                    )
                    else ""
                ),
                (
                    int(self._sim.scenario_engine.last_metrics.in_parking_bay)
                    if (self._mode == "sim" and self._sim is not None)
                    else 0
                ),
            ])
        except Exception:
            pass

    def _close_telemetry_csv_locked(self) -> None:
        if self._telemetry_fp is not None:
            try:
                self._telemetry_fp.flush()
                self._telemetry_fp.close()
            except Exception:
                pass
        self._telemetry_fp = None
        self._telemetry_writer = None

    def _push_live_overlay(self, out: DriveControlOutput, force: bool = False) -> None:
        if self._mode != "live":
            return
        now = time.perf_counter()
        if not force and (now - self._last_overlay_push_s) < 0.08:
            return
        self._last_overlay_push_s = now
        laps, _, off_ev = self._resolve_live_metrics_locked()
        hint = DriveOverlayHint(
            direction=self._cfg.direction,
            gear=self._cfg.gear,
            fsm_state=out.fsm_state,
            heading_rad=out.heading_rad,
            lookahead_point=[out.lookahead_point[0], out.lookahead_point[1]] if out.lookahead_point else None,
            planned_arc=[[p[0], p[1]] for p in out.planned_arc],
            show_arrows=True,
            wheel_pct=round(out.wheel_pct, 1),
            speed_pct=round(out.speed_pct, 1),
            speed_cap=round(self._cfg.speed_cap, 1),
            laps=laps,
            off_track=off_ev,
            recording_active=bool(self._run_recorder.active and not self._fpv_bound_to_referee),
        ).to_dict()
        mgr = get_referee_manager()
        if mgr.is_running():
            mgr.send_command({"action": "set_drive_overlay", "overlay": hint}, auto_start=False)

    def _clear_live_overlay(self) -> None:
        mgr = get_referee_manager()
        if mgr.is_running():
            mgr.send_command({"action": "set_drive_overlay", "overlay": None}, auto_start=False)

    def _fetch_live_world_state(self) -> Optional[OverheadWorldState]:
        if self._world_state_provider is not None:
            return self._world_state_provider()
        ws_dict = get_referee_manager().get_world_state()
        return _world_state_from_dict(ws_dict)

    def _profile_defaults(self, mode: str, gear: str) -> dict[str, Any]:
        """Return mode- and gear-specific tuning defaults (Forward D untouched; Reverse R tailored)."""
        is_rev = str(gear).upper() == "R"
        if str(mode).lower() == "sim":
            wb = self._sim.wheelbase_td_px if self._sim is not None else 4.0
            if is_rev:
                return {
                    "live_mode": False,
                    "wheelbase_px": wb,
                    "speed_cap": 46.0,
                    "corner_speed_floor": 28.0,
                    "lookahead_px": 34.0,
                    "min_lookahead_px": 22.0,
                    "steering_gain": 1.05,
                    "latency_comp_s": 0.12,
                }
            return {
                "live_mode": False,
                "wheelbase_px": wb,
                "speed_cap": 56.0,
                "corner_speed_floor": 11.0,
                "lookahead_px": 44.0,
                "min_lookahead_px": 24.0,
                "steering_gain": 1.70,
                "latency_comp_s": 0.15,
            }
        # Live physical-mat defaults
        ref_st = get_referee_manager().get_status()
        ref_cfg = ref_st.get("config") or {}
        car_len_px = float(ref_cfg.get("car_length_px", 33.4))
        live_wb = round(max(14.0, min(28.0, 0.60 * car_len_px)), 1)
        if is_rev:
            return {
                "live_mode": True,
                "wheelbase_px": live_wb,
                "speed_cap": 17.0,
                "corner_speed_floor": 15.2,
                "live_corner_floor": 15.2,
                "lookahead_px": 70.0,
                "min_lookahead_px": 48.0,
                "steering_gain": 0.60,
                "latency_comp_s": 0.14,
            }
        return {
            "live_mode": True,
            "wheelbase_px": live_wb,
            "speed_cap": 16.0,
            "corner_speed_floor": self._live_cal_corner_floor,
            "live_corner_floor": self._live_cal_corner_floor,
            "lookahead_px": 75.0,
            "min_lookahead_px": 50.0,
            "steering_gain": 0.65,
            "latency_comp_s": 0.14,
        }

    def connect(self, mode: str = "sim") -> tuple[bool, str]:
        """Connect to closed-loop tight-hairpin sim or attach to shared live overhead vision."""
        self.disconnect()
        target_mode = "live" if str(mode).lower() == "live" else "sim"

        with self._lock:
            self._mode = target_mode
            self._stop_event.clear()
            self._ctrl.reset_to_idle()
            self._aeb_gate.reset()
            self._ovt_planner.reset()
            self._perception_worker.clear()
            self._last_aeb_decision = AebDecision(state="BYPASSED_R" if self._cfg.gear == "R" else "CLEAR")
            self._last_ovt_decision = OvertakeDecision(state="BYPASSED_R" if self._cfg.gear == "R" else "LANE_KEEP")
            if self._car_hw is not None and hasattr(self._car_hw, "clear_estop"):
                try:
                    self._car_hw.clear_estop()
                except Exception:
                    pass
            # Always default gear to D on connect() for safe startup
            self._cfg.gear = "D"
            self._last_output = DriveControlOutput(fsm_state="IDLE", gear="D")
            self._last_ws_recv_s = time.perf_counter()

            if target_mode == "sim":
                self._sim = ClosedLoopOverheadSim(
                    latency_ms=self._cfg.sim_latency_ms,
                    lighting_perturb=self._cfg.sim_lighting_perturb,
                    direction=self._cfg.direction,
                    gear="D",
                    scenario_id=self._cfg.scenario_id,
                )
                # Apply strict simulator-mode geometry & tuning defaults (never leaked to live mode)
                prof = self._profile_defaults("sim", "D")
                self._cfg.live_mode = False
                self._cfg.wheelbase_px = prof["wheelbase_px"]
                self._cfg.lookahead_px = prof["lookahead_px"]
                self._cfg.min_lookahead_px = prof["min_lookahead_px"]
                self._cfg.steering_gain = prof["steering_gain"]
                self._cfg.corner_speed_floor = prof["corner_speed_floor"]
                self._cfg.latency_comp_s = prof["latency_comp_s"]
                self._ctrl.update_config(self._cfg)
                self._last_world_state = self._sim.last_world_state
                if self._sim.last_topdown is not None:
                    frame = render_sim_drive_overlay(
                        self._sim.last_topdown,
                        self._sim.track_mask,
                        self._sim.last_world_state,
                        self._last_output,
                        self._cfg.direction,
                        self._sim.laps,
                        self._sim.lpm,
                        self._sim.off_track_events,
                        self._sim.latency_ms,
                        gear=self._cfg.gear,
                    )
                    self._publish_sim_jpeg(frame)
                self._publish_sim_fpv_pip(self._sim.render_fpv(), force=True)
                self._last_message = "Connected to Closed-Loop Tight-Hairpin Sim (verify CW/CCW arrows, then press Enter)"
            else:
                self._sim = None
                auto_note = self._auto_start_live_camera()
                # Apply strict physical-mat geometry & tuning defaults (never keep sim wheelbase_px ~4px)
                prof = self._profile_defaults("live", "D")
                self._cfg.live_mode = True
                self._cfg.wheelbase_px = prof["wheelbase_px"]
                self._cfg.lookahead_px = prof["lookahead_px"]
                self._cfg.min_lookahead_px = prof["min_lookahead_px"]
                self._cfg.steering_gain = prof["steering_gain"]
                self._cfg.latency_comp_s = prof["latency_comp_s"]
                self._cfg.corner_speed_floor = prof["corner_speed_floor"]
                self._cfg.live_corner_floor = prof["live_corner_floor"]
                self._ctrl.update_config(self._cfg)
                self._reset_live_metrics_locked()
                self._last_dispatched_frame_id = -1
                self._last_dispatched_fsm = "IDLE"
                self._last_stop_refresh_s = time.perf_counter()
                # Pre-arm shared CarController immediately with neutral 0x80 heartbeat
                # so the RC car's MCU/ESC is armed BEFORE Start (eliminates 2.5s cold start).
                ok_hw, hw_note = self._ensure_hw_connected()
                self._last_world_state = self._fetch_live_world_state()
                hw_suffix = "" if ok_hw else f" | {hw_note}"
                self._last_message = f"{auto_note}{hw_suffix} — verify calibration & CW/CCW arrows"
                self._push_live_overlay(self._last_output, force=True)

            self._connected = True
            self._aeb_gate.cfg = (
                AebConfig.for_overhead_sim(enabled=bool(self._cfg.aeb_enabled))
                if target_mode == "sim"
                else AebConfig(enabled=bool(self._cfg.aeb_enabled), horizon_y=202.0)
            )
            self._obs_det.cfg = (
                ObstacleDetectorConfig.for_overhead_sim()
                if target_mode == "sim"
                else ObstacleDetectorConfig(horizon_y=202.0)
            )
            self._ovt_planner.cfg = (
                OvertakeConfig.for_overhead_sim(enabled=bool(self._cfg.overtake_enabled))
                if target_mode == "sim"
                else OvertakeConfig(
                    enabled=bool(self._cfg.overtake_enabled),
                    overhead_offset_px=12.0,
                    overhead_offset_rate_px_s=45.0,
                )
            )
            self._aeb_gate.reset()
            self._ovt_planner.reset()
            self._obs_det.reset()
            self._sim_aeb_dets = []
            self._sim_aeb_ts = 0.0
            self._sim_aeb_step = 0
            self._live_fpv_last_seq = -1
            self._last_live_safety_sig = ("CLEAR", "LANE_KEEP")
            self._last_aeb_decision = AebDecision(state="BYPASSED_R" if self._cfg.gear == "R" else "CLEAR")
            self._last_ovt_decision = OvertakeDecision(state="BYPASSED_R" if self._cfg.gear == "R" else "LANE_KEEP")
            if target_mode == "live" and (self._cfg.aeb_enabled or self._cfg.overtake_enabled) and self._perception_worker.available:
                self._perception_worker.start()
            self._ctrl_thread = threading.Thread(
                target=self._control_loop,
                name="OverheadDriveControl",
                daemon=True,
            )
            self._watchdog_thread = threading.Thread(
                target=self._watchdog_loop,
                name="OverheadDriveWatchdog",
                daemon=True,
            )
            self._ctrl_thread.start()
            self._watchdog_thread.start()

            if not self._atexit_registered:
                atexit.register(self.disconnect)
                self._atexit_registered = True

            fpv_url = self._fpv_source_url
            fpv_enabled = bool(self._cfg.fpv_stream_enabled)
            msg_out = self._last_message

        # Start live passive FPV preview OUTSIDE self._lock only when enabled and Live Control isn't using RTSP
        if target_mode == "live" and fpv_enabled and self._authority.owner not in (
            ControlOwner.FPV_AUTO,
            ControlOwner.FPV_MANUAL,
        ):
            self._fpv_recorder.start_preview(source_url=fpv_url)
        return True, msg_out

    def set_fpv_source_url(self, url: str) -> None:
        """Override passive FPV video source URL (useful for deterministic testing)."""
        with self._lock:
            self._fpv_source_url = str(url)

    def flush_fpv_recorder_if_targeting(self, race_dir: Path | str) -> None:
        """Flush and close PassiveFpvRecorder if it is currently writing into `race_dir`."""
        target = self._fpv_recorder.target_dir
        if target is None:
            return
        try:
            if target.resolve() == Path(race_dir).resolve():
                self._fpv_recorder.stop_and_flush(timeout_s=2.0)
        except Exception:
            pass

    def _start_run_recording_locked(self) -> Optional[tuple[str, Path, str]]:
        """Start run artifact & telemetry writers under lock; return optional FPV recorder start spec."""
        self._close_telemetry_csv_locked()
        self._run_recorder.abort_or_close()
        self._export_ready = False
        self._last_export_id = None
        self._last_export_dir = None
        self._last_rec_jpeg_seq = -1

        if not self._cfg.record_fpv_video:
            self._fpv_bound_to_referee = False
            return None

        mgr = get_referee_manager()
        ref_st = mgr.get_status() if (self._mode == "live" and mgr.is_running()) else {}
        active_dir = ref_st.get("active_export_dir") if self._mode == "live" else None
        if active_dir:
            out_dir = Path(str(active_dir))
            self._fpv_bound_to_referee = True
            self._last_export_dir = out_dir
            self._open_telemetry_csv_locked(out_dir)
            return ("live", out_dir, self._fpv_source_url)
        else:
            self._fpv_bound_to_referee = False
            rec_fps = 22.0
            if self._mode == "live":
                cam_fps = float(ref_st.get("fps") or 0.0)
                if 10.0 <= cam_fps <= 32.0:
                    rec_fps = round(cam_fps, 1)
            out_dir = self._run_recorder.start(
                participant_mode="solo",
                fps=rec_fps,
                record_video=True,
            )
            self._last_export_dir = out_dir
            self._open_telemetry_csv_locked(out_dir)
            if self._mode == "sim":
                return ("sim", out_dir, "")
            if not self._cfg.fpv_stream_enabled:
                return None
            return ("live", out_dir, self._fpv_source_url)

    def disconnect(self) -> None:
        """Stop driving, clear overlay on referee worker, release hardware & authority lock."""
        self._stop_event.set()
        self._perception_worker.stop(timeout_s=1.5)
        self._fpv_recorder.stop_and_flush(timeout_s=2.0)
        self._run_recorder.abort_or_close()
        ct = self._ctrl_thread
        wt = self._watchdog_thread
        if ct is not None and ct.is_alive():
            ct.join(timeout=1.5)
        if wt is not None and wt.is_alive():
            wt.join(timeout=1.0)

        with self._lock:
            self._close_telemetry_csv_locked()
            self._fpv_bound_to_referee = False
            self._run_started_wall_s = None
            self._send_actuator(50.0, 0.0)
            self._release_hw()
            self._authority.release(ControlOwner.OVERHEAD_AUTO)
            self._clear_live_overlay()
            self._ctrl.reset_to_idle()
            self._aeb_gate.reset()
            self._ovt_planner.reset()
            self._perception_worker.clear()
            self._last_aeb_decision = AebDecision(state="BYPASSED_R" if self._cfg.gear == "R" else "CLEAR")
            self._last_ovt_decision = OvertakeDecision(state="BYPASSED_R" if self._cfg.gear == "R" else "LANE_KEEP")
            if self._car_hw is not None and hasattr(self._car_hw, "clear_estop"):
                try:
                    self._car_hw.clear_estop()
                except Exception:
                    pass
            self._last_output = DriveControlOutput(fsm_state="IDLE")
            self._connected = False
            self._ctrl_thread = None
            self._watchdog_thread = None
            self._last_message = "Disconnected"

    def start_driving(self) -> tuple[bool, str]:
        """Acquire exclusive ControlAuthorityLock and start overhead autonomous driving."""
        t0 = time.perf_counter()
        with self._lock:
            if not self._connected:
                return False, "Connect to Simulator or Live Overhead Camera first"

            # Enforce single-owner control authority before starting
            ok_auth, auth_msg = self._authority.acquire(ControlOwner.OVERHEAD_AUTO)
            if not ok_auth:
                self._last_message = auth_msg
                return False, auth_msg

            if self._mode == "live":
                ws = self._fetch_live_world_state()
                self._last_world_state = ws
                self._last_ws_recv_s = time.perf_counter()
                ok_hw, hw_msg = self._ensure_hw_connected()
                if not ok_hw:
                    self._authority.release(ControlOwner.OVERHEAD_AUTO)
                    self._last_message = hw_msg
                    return False, hw_msg
            else:
                ws = self._sim.last_world_state if self._sim is not None else None
                self._last_world_state = ws

            ok_start, msg = self._ctrl.start(ws)
            if not ok_start:
                self._authority.release(ControlOwner.OVERHEAD_AUTO)
                self._last_message = msg
                return False, msg

            self._run_started_wall_s = time.perf_counter()
            self._elapsed_s = self._sim.sim_time_s if (self._mode == "sim" and self._sim is not None) else 0.0
            if self._mode == "live":
                self._reset_live_metrics_locked()
                self._last_dispatched_frame_id = -1
                self._last_dispatched_fsm = ""
            self._last_output.fsm_state = self._ctrl.fsm_state
            self._last_output.stop_reason = ""
            self._last_message = msg
            fpv_spec = self._start_run_recording_locked()
            mode_snap = self._mode

        start_ms = (time.perf_counter() - t0) * 1000.0
        print(f"[OD-CMD] start_dispatch_ms={start_ms:.2f} mode={mode_snap}", flush=True)

        # Start passive FPV recorder OUTSIDE self._lock so RTSP probe never stalls control/watchdog
        if fpv_spec is not None:
            fpv_kind, out_dir, fpv_url = fpv_spec
            if fpv_kind == "sim":
                self._fpv_recorder.start_push(out_dir=out_dir, fps=22.0)
            else:
                self._fpv_recorder.start(out_dir=out_dir, source_url=fpv_url)
        return True, msg

    def finish_run(self) -> tuple[bool, Optional[str], str]:
        """Stop driving, freeze timer, flush & close all video writers, and unlock ZIP export."""
        with self._lock:
            self._send_actuator(50.0, 0.0)
            self._authority.release(ControlOwner.OVERHEAD_AUTO)
            if self._mode == "sim" and self._sim is not None:
                self._elapsed_s = round(self._sim.sim_time_s, 2)
                laps = self._sim.laps
                lpm = self._sim.lpm
                off_ev = self._sim.off_track_events
            else:
                if self._run_started_wall_s is not None:
                    self._elapsed_s = round(max(0.0, time.perf_counter() - self._run_started_wall_s), 2)
                laps, lpm, off_ev = self._resolve_live_metrics_locked()
            self._close_telemetry_csv_locked()
            self._run_started_wall_s = None
            self._ctrl.reset_to_idle()
            self._aeb_gate.reset()
            self._ovt_planner.reset()
            self._perception_worker.clear()
            self._last_aeb_decision = AebDecision(state="BYPASSED_R" if self._cfg.gear == "R" else "CLEAR")
            self._last_ovt_decision = OvertakeDecision(state="BYPASSED_R" if self._cfg.gear == "R" else "LANE_KEEP")
            if self._car_hw is not None and hasattr(self._car_hw, "clear_estop"):
                try:
                    self._car_hw.clear_estop()
                except Exception:
                    pass
            self._last_output = DriveControlOutput(fsm_state="IDLE", gear=self._cfg.gear)
            self._push_live_overlay(self._last_output, force=True)
            bound_ref = self._fpv_bound_to_referee
            self._fpv_bound_to_referee = False
            mode_snap = self._mode
            dir_snap = self._cfg.direction
            gear_snap = self._cfg.gear
            elapsed_snap = self._elapsed_s
            export_dir = self._last_export_dir
            sc_snap = (
                self._sim.scenario_engine.last_metrics.to_summary_dict()
                if (self._mode == "sim" and self._sim is not None)
                else None
            )

        # Flush and close passive FPV recorder FIRST outside lock
        self._fpv_recorder.stop_and_flush(timeout_s=2.0)

        sim_pipe_snap = "overhead_fpv" if mode_snap == "sim" else "live"
        sc_id_snap = sc_snap["scenario_id"] if sc_snap else "clean"
        sc_hits = int(sc_snap["collision_count"]) if sc_snap else 0
        sc_by_kind = sc_snap["collisions_by_kind"] if sc_snap else {"pedestrian": 0, "obstacle": 0, "lead_vehicle": 0}
        sc_in_bay = bool(sc_snap["in_parking_bay"]) if sc_snap else False

        summary_payload = {
            "source": f"overhead_drive:{mode_snap}",
            "participant_mode": "solo",
            "race_mode": "overhead_drive",
            "direction": dir_snap,
            "gear": gear_snap,
            "sim_pipeline": sim_pipe_snap,
            "scenario_id": sc_id_snap,
            "collision_count": sc_hits,
            "collisions_by_kind": sc_by_kind,
            "in_parking_bay": sc_in_bay,
            "race_elapsed_s": elapsed_snap,
            "winner": "Car A" if laps > 0 else None,
            "win_gap_s": None,
            "win_reason": f"Finished ({gear_snap} | {laps} laps, {lpm:.2f} LPM, {off_ev} off-track)",
            "cars": {
                "Car A": {
                    "car_id": "Car A",
                    "laps": laps,
                    "lpm": lpm,
                    "final_lpm": lpm,
                    "fouls": off_ev,
                    "finished": True,
                    "finish_time_s": elapsed_snap,
                    "gear": gear_snap,
                    "sim_pipeline": sim_pipe_snap,
                    "scenario_id": sc_id_snap,
                    "collision_count": sc_hits,
                    "in_parking_bay": sc_in_bay,
                }
            },
        }
        finalized_dir: Optional[Path] = None
        if not bound_ref and self._run_recorder.active:
            finalized_dir = self._run_recorder.finalize(summary_payload)
        elif export_dir is not None and export_dir.is_dir():
            finalized_dir = export_dir

        with self._lock:
            if finalized_dir is not None:
                self._last_export_dir = finalized_dir
                self._last_export_id = finalized_dir.name
                self._export_ready = True
                self._last_message = f"Run finished ({elapsed_snap:.1f}s) — ZIP ready: {finalized_dir.name}"
                return True, finalized_dir.name, self._last_message
            self._export_ready = False
            self._last_export_id = None
            self._last_message = f"Run finished ({elapsed_snap:.1f}s)"
            return True, None, self._last_message

    def trigger_estop(self, reason: str = "Manual E-STOP") -> DriveControlOutput:
        """Immediately halt (throttle=0, steer=50) lock-free + async burst, latch E_STOP, release lock."""
        t0 = time.perf_counter()
        # 1. Lock-free immediate zero-throttle dispatch BEFORE acquiring self._lock (<= 50 ms guarantee)
        dispatched_fast = False
        if self._actuator_callback is not None:
            try:
                self._actuator_callback(50.0, 0.0)
                dispatched_fast = True
            except Exception:
                pass
        else:
            car_ref = self._car_hw
            if car_ref is not None:
                try:
                    car_ref.drive(throttle_pct=0.0, steering_pct=50.0)
                    dispatched_fast = True
                except Exception:
                    pass
                if hasattr(car_ref, "emergency_stop"):
                    threading.Thread(
                        target=get_shared_car_registry()._safe_emergency_burst,
                        args=(car_ref,),
                        name="OdEstopBurst",
                        daemon=True,
                    ).start()
            if not dispatched_fast:
                dispatched_fast = get_shared_car_registry().immediate_stop(async_burst=True)
        estop_ms = (time.perf_counter() - t0) * 1000.0
        print(f"[OD-CMD] estop_dispatch_ms={estop_ms:.2f} reason={reason!r}", flush=True)

        # 2. Latch E_STOP and release control lock
        with self._lock:
            out = self._ctrl.trigger_estop(reason)
            self._last_output = out
            self._last_dispatched_fsm = "E_STOP"
            self._last_stop_refresh_s = time.perf_counter()
            if not dispatched_fast:
                self._send_actuator(50.0, 0.0)
            # Release lock AFTER sending zero throttle; controller stays strictly latched in E_STOP
            self._authority.release(ControlOwner.OVERHEAD_AUTO)
            self._last_message = f"E-STOP: {reason}"
            self._push_live_overlay(out, force=True)

        # 3. Flush passive FPV recorder asynchronously so E-STOP HTTP response returns immediately
        threading.Thread(
            target=self._fpv_recorder.stop_and_flush,
            kwargs={"timeout_s": 2.0},
            name="EstopFpvFlush",
            daemon=True,
        ).start()
        return out

    def clear_estop(self) -> tuple[bool, str]:
        """Explicit user release from latched E_STOP back to IDLE."""
        with self._lock:
            self._ctrl.clear_estop()
            if self._car_hw is not None and hasattr(self._car_hw, "clear_estop"):
                try:
                    self._car_hw.clear_estop()
                except Exception:
                    pass
            self._last_output = DriveControlOutput(fsm_state="IDLE")
            self._last_message = "E-STOP cleared (IDLE — click Start Drive when ready)"
            self._push_live_overlay(self._last_output, force=True)
            return True, self._last_message

    def reset(self) -> tuple[bool, str]:
        """Return to IDLE, release control lock, clear export_ready, and respawn simulator car."""
        self._fpv_recorder.stop_and_flush(timeout_s=2.0)
        self._run_recorder.abort_or_close()
        with self._lock:
            self._close_telemetry_csv_locked()
            self._reset_live_metrics_locked()
            self._fpv_bound_to_referee = False
            self._run_started_wall_s = None
            self._elapsed_s = 0.0
            self._export_ready = False
            self._last_export_id = None
            self._last_export_dir = None
            self._send_actuator(50.0, 0.0)
            self._authority.release(ControlOwner.OVERHEAD_AUTO)
            self._ctrl.reset_to_idle()
            self._aeb_gate.reset()
            self._ovt_planner.reset()
            self._perception_worker.clear()
            self._last_aeb_decision = AebDecision(state="BYPASSED_R" if self._cfg.gear == "R" else "CLEAR")
            self._last_ovt_decision = OvertakeDecision(state="BYPASSED_R" if self._cfg.gear == "R" else "LANE_KEEP")
            if self._car_hw is not None and hasattr(self._car_hw, "clear_estop"):
                try:
                    self._car_hw.clear_estop()
                except Exception:
                    pass
            self._last_output = DriveControlOutput(fsm_state="IDLE", gear=self._cfg.gear)
            if self._mode == "sim" and self._sim is not None:
                self._sim.latency_ms = self._cfg.sim_latency_ms
                self._sim.lighting_perturb = self._cfg.sim_lighting_perturb
                self._last_world_state = self._sim.reset(direction=self._cfg.direction, gear=self._cfg.gear)
                self._publish_sim_fpv_pip(self._sim.render_fpv(), force=True)
            self._last_message = f"Reset to IDLE (Gear {self._cfg.gear})"
            self._push_live_overlay(self._last_output, force=True)
            return True, self._last_message

    def update_config(self, updates: dict[str, Any]) -> dict[str, Any]:
        """Live-update tunable driving parameters (blocking mid-drive CW/CCW flips and gear shifts)."""
        fpv_action: Optional[str] = None
        fpv_url: str = self._fpv_source_url
        with self._lock:
            self._last_config_rejected = False
            old_fpv_enabled = bool(self._cfg.fpv_stream_enabled)
            old_dir = self._cfg.direction
            old_gear = self._cfg.gear
            old_scenario = self._cfg.scenario_id

            req_gear_raw = updates.get("gear")
            req_gear = ("R" if str(req_gear_raw).upper() == "R" else "D") if req_gear_raw is not None else old_gear
            gear_changed = req_gear != old_gear

            req_sc_raw = updates.get("scenario_id")
            from src.sim_scenarios.presets import OVERHEAD_REVERSE_ALLOWED_SCENARIOS
            if req_sc_raw is not None:
                from src.sim_scenarios.types import normalize_scenario_id
                norm_sc = normalize_scenario_id(str(req_sc_raw))
                if norm_sc is None:
                    self._last_config_rejected = True
                    self._last_message = f"Invalid scenario_id: {req_sc_raw}"
                    return self._cfg.to_dict()
                if norm_sc == "lead_vehicle":
                    self._last_config_rejected = True
                    self._last_message = "Scenario lead_vehicle is only available in FPV Drive"
                    return self._cfg.to_dict()
                if norm_sc != old_scenario and self._ctrl.fsm_state in ("DRIVING", "SAFETY_PAUSE"):
                    self._last_config_rejected = True
                    self._last_message = "Change scenario only while stopped (IDLE/E-STOP)"
                    return self._cfg.to_dict()
                if req_gear == "R" and norm_sc not in OVERHEAD_REVERSE_ALLOWED_SCENARIOS:
                    self._last_config_rejected = True
                    self._last_message = "Scenario only available in Drive (D) gear"
                    return self._cfg.to_dict()
                updates = dict(updates)
                updates["scenario_id"] = norm_sc
            scenario_changed = (updates.get("scenario_id", old_scenario) != old_scenario)

            merged = self._cfg.to_dict()
            if gear_changed:
                if self._ctrl.fsm_state in ("DRIVING", "SAFETY_PAUSE"):
                    self._last_config_rejected = True
                    self._last_message = "Cannot shift gear while driving — stop first"
                    return self._cfg.to_dict()
                # Load safe per-(mode, gear) defaults on valid gear shift in IDLE / E_STOP
                prof = self._profile_defaults(self._mode, req_gear)
                merged.update(prof)
                # Default direction automatically switches to CCW on shift to R and CW on shift to D
                # unless direction was explicitly provided in the same payload.
                if "direction" not in updates:
                    merged["direction"] = "ccw" if req_gear == "R" else "cw"
                # Auto-reset forward-only scenarios to "clean" when shifting into Reverse (R)
                if req_gear == "R" and "scenario_id" not in updates and old_scenario not in OVERHEAD_REVERSE_ALLOWED_SCENARIOS:
                    merged["scenario_id"] = "clean"
                    scenario_changed = True
            merged.update(updates)
            if gear_changed:
                # Re-assert safe defaults for fields not explicitly overridden in this request
                prof = self._profile_defaults(self._mode, req_gear)
                for k, v in prof.items():
                    if k not in updates:
                        merged[k] = v

            new_cfg = OverheadDriveConfig.from_dict(merged)
            requested_dir = new_cfg.direction

            if requested_dir != old_dir and self._ctrl.fsm_state in ("DRIVING", "SAFETY_PAUSE"):
                new_cfg.direction = old_dir
                self._last_config_rejected = True
                self._last_message = "Stop/Reset before switching CW/CCW direction"
            elif gear_changed:
                self._last_message = (
                    "Shifted to Reverse (R) — place car rear-first along arrows"
                    if new_cfg.gear == "R"
                    else "Shifted to Drive (D)"
                )
            else:
                self._last_message = "Updated Overhead Drive config"

            self._cfg = new_cfg
            self._ctrl.update_config(self._cfg)
            self._aeb_gate.cfg.enabled = bool(self._cfg.aeb_enabled)
            self._ovt_planner.cfg.enabled = bool(self._cfg.overtake_enabled)
            if not self._cfg.aeb_enabled:
                self._aeb_gate.reset()
                self._last_aeb_decision = AebDecision(state="CLEAR")
            elif self._cfg.gear == "R":
                self._last_aeb_decision = AebDecision(state="BYPASSED_R", reason="Bypassed in Reverse (R)")
            elif self._connected and self._perception_worker.available:
                self._perception_worker.start()

            if not self._cfg.overtake_enabled:
                self._ovt_planner.reset()
                self._last_ovt_decision = OvertakeDecision(state="LANE_KEEP", reason="Overtake disabled")
            elif self._cfg.gear == "R":
                self._ovt_planner.reset()
                self._last_ovt_decision = OvertakeDecision(state="BYPASSED_R", reason="Bypassed in Reverse (R)")
            elif self._last_ovt_decision.state == "BYPASSED_R":
                self._last_ovt_decision = OvertakeDecision(state="LANE_KEEP")

            if self._mode == "sim" and self._sim is not None:
                self._sim.latency_ms = self._cfg.sim_latency_ms
                self._sim.lighting_perturb = self._cfg.sim_lighting_perturb
                if (requested_dir != old_dir or gear_changed or scenario_changed) and self._ctrl.fsm_state in ("IDLE", "E_STOP"):
                    self._last_world_state = self._sim.reset(
                        direction=self._cfg.direction,
                        gear=self._cfg.gear,
                        scenario_id=self._cfg.scenario_id,
                    )
                    self._publish_sim_fpv_pip(self._sim.render_fpv(), force=True)
            elif self._mode == "live":
                self._push_live_overlay(self._last_output, force=True)
                if self._connected and new_cfg.fpv_stream_enabled != old_fpv_enabled:
                    fpv_action = "start" if new_cfg.fpv_stream_enabled else "stop"
                    fpv_url = self._fpv_source_url

            cfg_dict = self._cfg.to_dict()

        if fpv_action == "stop":
            self._fpv_recorder.stop_and_flush(timeout_s=1.5)
        elif fpv_action == "start":
            self._fpv_recorder.start_preview(source_url=fpv_url)
        return cfg_dict

    def _watchdog_loop(self) -> None:
        """Independent 20 ms safety watchdog enforcing <= 50 ms stop reaction."""
        while not self._stop_event.is_set():
            time.sleep(0.020)
            with self._lock:
                if not self._connected:
                    continue
                if self._ctrl.fsm_state == "DRIVING" and self._mode == "live":
                    now_s = time.perf_counter()
                    ws = self._last_world_state
                    timeout_s = float(self._cfg.watchdog_timeout_ms) / 1000.0
                    # Check both wall-clock receive age and world_state timestamp staleness
                    ws_age = (now_s - ws.timestamp_s) if ws is not None else (now_s - self._last_ws_recv_s)
                    if ws is None or ws_age > timeout_s:
                        out = self._ctrl.trigger_safety_pause(
                            f"Watchdog: overhead feed stale ({ws_age * 1000:.0f} ms)"
                        )
                        self._last_output = out
                        self._send_actuator(50.0, 0.0)
                        self._last_dispatched_fsm = "SAFETY_PAUSE"
                        self._last_stop_refresh_s = now_s
                        self._last_message = out.stop_reason
                        # Retain ControlOwner.OVERHEAD_AUTO during SAFETY_PAUSE!
                elif self._ctrl.fsm_state in ("SAFETY_PAUSE", "E_STOP"):
                    # Gentle <= 4 Hz safety refresh (NEVER 50 Hz UDP flood); CarController 40 Hz heartbeat holds 0x80
                    now_s = time.perf_counter()
                    if (now_s - self._last_stop_refresh_s) >= 0.25:
                        self._send_actuator(50.0, 0.0)
                        self._last_stop_refresh_s = now_s

    def _control_loop(self) -> None:
        """Main control loop (22 Hz in sim mode, 50 Hz in live mode with distinct frame_id gating)."""
        last_t = time.perf_counter()
        fps_ema = 0.0

        while not self._stop_event.is_set():
            loop_t0 = time.perf_counter()
            dt_wall = max(0.005, loop_t0 - last_t)
            last_t = loop_t0

            with self._lock:
                if not self._connected:
                    break

                if self._mode == "sim" and self._sim is not None:
                    sim_dt = 1.0 / 22.0
                    n_sub = 2 if (self._cfg.sim_speed_mult >= 2 and self._ctrl.fsm_state == "DRIVING") else 1
                    ws = self._sim.last_world_state
                    out = self._last_output
                    # Render current FPV frame first so sim AEB + Obstacle Overtake are 100% frame-locked
                    fpv_fr = self._sim.render_fpv()
                    is_driving_sim = self._ctrl.fsm_state == "DRIVING"
                    self._sim_aeb_step = getattr(self, "_sim_aeb_step", 0) + 1
                    if is_driving_sim and self._cfg.aeb_enabled and self._cfg.gear == "D" and self._perception_worker.available:
                        prev_dets = getattr(self, "_sim_aeb_dets", [])
                        if (self._aeb_gate.state != "YIELD_STOP" and (self._aeb_gate.state == "SLOWING" or bool(prev_dets))) or (self._sim_aeb_step % 2 == 0):
                            self._sim_aeb_dets = self._perception_worker.infer_sync(fpv_fr, timestamp_s=self._sim.sim_time_s)
                            self._sim_aeb_ts = self._sim.sim_time_s
                        aeb_dec = self._aeb_gate.update(
                            getattr(self, "_sim_aeb_dets", []),
                            640,
                            360,
                            now_s=self._sim.sim_time_s,
                            gear=self._cfg.gear,
                            result_ts_s=getattr(self, "_sim_aeb_ts", 0.0),
                        )
                    else:
                        self._sim_aeb_dets = []
                        if not is_driving_sim:
                            self._aeb_gate.reset()
                        aeb_dec = AebDecision(
                            state="BYPASSED_R" if self._cfg.gear == "R" else "CLEAR",
                            reason="Bypassed in Reverse (R)" if self._cfg.gear == "R" else "Parked",
                        )
                    self._last_aeb_decision = aeb_dec

                    if is_driving_sim and self._cfg.gear == "D" and self._cfg.overtake_enabled and aeb_dec.state != "YIELD_STOP":
                        sim_obs = self._obs_det.detect(
                            fpv_fr,
                            yolo_detections=getattr(self, "_sim_aeb_dets", []),
                            now_s=self._sim.sim_time_s,
                        )
                        ovt_dec = self._ovt_planner.update(
                            sim_obs,
                            now_s=self._sim.sim_time_s,
                            gear=self._cfg.gear,
                            is_new_frame=True,
                        )
                    else:
                        self._ovt_planner.reset()
                        ovt_dec = OvertakeDecision(
                            state="BYPASSED_R" if self._cfg.gear == "R" else "LANE_KEEP",
                            reason="Bypassed in Reverse (R)" if self._cfg.gear == "R" else ("Muted during AEB" if aeb_dec.state == "YIELD_STOP" else "Parked"),
                        )
                    self._last_ovt_decision = ovt_dec

                    for _ in range(n_sub):
                        lat_off = (
                            ovt_dec.overhead_lateral_offset_px
                            if (self._cfg.gear == "D" and aeb_dec.state != "YIELD_STOP")
                            else 0.0
                        )
                        out = self._ctrl.step(ws, now_s=self._sim.sim_time_s, lateral_offset_px=lat_off)
                        if out.fsm_state == "DRIVING":
                            act_w, act_s = out.wheel_pct, out.speed_pct
                            # Strict Priority: Pedestrian AEB > Obstacle Overtake > Pure Pursuit
                            if aeb_dec.state == "YIELD_STOP":
                                act_w, act_s = 50.0, 0.0
                                out.wheel_pct, out.speed_pct = 50.0, 0.0
                            elif aeb_dec.state == "SLOWING":
                                act_s = out.speed_pct * aeb_dec.speed_scale
                                out.speed_pct = act_s
                            elif ovt_dec.state == "BLOCKED":
                                act_w, act_s = 50.0, 0.0
                                out.wheel_pct, out.speed_pct = 50.0, 0.0
                            elif ovt_dec.speed_cap_scale < 1.0:
                                act_s = out.speed_pct * ovt_dec.speed_cap_scale
                                out.speed_pct = act_s
                            self._last_output = out
                            self._log_telemetry_row_locked(ws, out, now_s=self._sim.sim_time_s)
                            ws = self._sim.step(act_w, act_s, dt=sim_dt)
                            self._elapsed_s = self._sim.sim_time_s
                        else:
                            self._last_output = out
                            # Keep simulator parked while IDLE / SAFETY_PAUSE / E_STOP
                            self._send_actuator(50.0, 0.0)
                            if out.fsm_state == "E_STOP":
                                self._ovt_planner.reset()
                                self._authority.release(ControlOwner.OVERHEAD_AUTO)
                            break
                    self._last_world_state = ws
                    if self._sim.last_topdown is not None:
                        ov_frame = render_sim_drive_overlay(
                            self._sim.last_topdown,
                            self._sim.track_mask,
                            ws,
                            out,
                            self._cfg.direction,
                            self._sim.laps,
                            self._sim.lpm,
                            self._sim.off_track_events,
                            self._sim.latency_ms,
                            gear=self._cfg.gear,
                        )
                        ov_frame = self._sim.render_scenario_overhead_overlay(ov_frame)
                        self._publish_sim_jpeg(ov_frame)
                        if self._run_recorder.active and self._sim.last_raw_frame is not None:
                            self._run_recorder.enqueue_frames(self._sim.last_raw_frame, ov_frame)
                    if self._fpv_recorder.is_active:
                        self._fpv_recorder.push_frame(fpv_fr)
                    fpv_vis = render_obstacle_overtake_overlay(fpv_fr, ovt_dec, aeb_state=aeb_dec.state)
                    fpv_vis = render_pedestrian_overlay(fpv_vis, aeb_dec, self._aeb_gate.cfg)
                    self._publish_sim_fpv_pip(fpv_vis)
                    target_dt = sim_dt
                else:
                    # Live mode: 50 Hz control tick consuming non-blocking OverheadWorldState + Live FPV perception
                    ws = self._fetch_live_world_state()
                    if ws is not None:
                        if self._last_world_state is None or ws.frame_id != self._last_world_state.frame_id:
                            self._last_ws_recv_s = loop_t0
                        self._last_world_state = ws

                    # Non-blocking Live FPV perception (AEB + Obstacle Overtake in D; auto-bypassed in R;
                    # degrades gracefully if FPV stream is offline or stale > 0.5s).
                    fpv_seq, fpv_fr, fpv_ts = self._fpv_recorder.get_latest_frame()
                    fpv_fresh = (fpv_fr is not None) and ((loop_t0 - fpv_ts) <= 0.50)
                    is_driving_live = self._ctrl.fsm_state == "DRIVING"

                    if self._cfg.gear == "R":
                        self._aeb_gate.reset()
                        self._ovt_planner.reset()
                        aeb_dec = AebDecision(state="BYPASSED_R", reason="Bypassed in Reverse (R)")
                        ovt_dec = OvertakeDecision(state="BYPASSED_R", reason="Bypassed in Reverse (R)")
                    elif not fpv_fresh:
                        self._aeb_gate.reset()
                        self._ovt_planner.reset()
                        aeb_dec = AebDecision(state="CLEAR", reason="FPV unavailable")
                        ovt_dec = OvertakeDecision(state="LANE_KEEP", reason="FPV unavailable")
                    else:
                        assert fpv_fr is not None
                        is_new_fpv = fpv_seq != self._live_fpv_last_seq
                        if is_new_fpv:
                            self._live_fpv_last_seq = fpv_seq
                            if (self._cfg.aeb_enabled or self._cfg.overtake_enabled) and self._perception_worker.available:
                                if self._perception_worker._thread is None:
                                    self._perception_worker.start()
                                self._perception_worker.submit_frame(fpv_fr, timestamp_s=loop_t0)

                        live_dets, live_dets_ts, _ = self._perception_worker.get_latest()
                        if is_driving_live and self._cfg.aeb_enabled:
                            aeb_dec = self._aeb_gate.update(
                                live_dets,
                                fpv_fr.shape[1],
                                fpv_fr.shape[0],
                                now_s=loop_t0,
                                gear="D",
                                result_ts_s=live_dets_ts,
                            )
                        else:
                            self._aeb_gate.reset()
                            aeb_dec = AebDecision(state="CLEAR", reason="Parked" if not is_driving_live else "AEB disabled")

                        if is_driving_live and self._cfg.overtake_enabled and aeb_dec.state != "YIELD_STOP":
                            if is_new_fpv:
                                live_obs = self._obs_det.detect(
                                    fpv_fr,
                                    yolo_detections=live_dets,
                                    now_s=loop_t0,
                                )
                                ovt_dec = self._ovt_planner.update(
                                    live_obs,
                                    now_s=loop_t0,
                                    gear="D",
                                    is_new_frame=True,
                                )
                            else:
                                ovt_dec = self._ovt_planner.last_decision
                        else:
                            self._ovt_planner.reset()
                            ovt_dec = OvertakeDecision(
                                state="LANE_KEEP",
                                reason=(
                                    "Muted during AEB"
                                    if aeb_dec.state == "YIELD_STOP"
                                    else ("Overtake disabled" if not self._cfg.overtake_enabled else "Parked")
                                ),
                            )

                        if is_new_fpv:
                            fpv_vis = render_obstacle_overtake_overlay(fpv_fr, ovt_dec, aeb_state=aeb_dec.state)
                            fpv_vis = render_pedestrian_overlay(fpv_vis, aeb_dec, self._aeb_gate.cfg)
                            self._fpv_recorder.publish_overlay_pip(fpv_vis)

                    self._last_aeb_decision = aeb_dec
                    self._last_ovt_decision = ovt_dec

                    lat_off = (
                        ovt_dec.overhead_lateral_offset_px
                        if (self._cfg.gear == "D" and aeb_dec.state != "YIELD_STOP")
                        else 0.0
                    )
                    out = self._ctrl.step(ws, now_s=loop_t0, lateral_offset_px=lat_off)
                    if out.fsm_state == "DRIVING":
                        # Strict Priority: Pedestrian AEB > Obstacle Overtake > Pure Pursuit
                        if aeb_dec.state == "YIELD_STOP":
                            out.wheel_pct, out.speed_pct = 50.0, 0.0
                        elif aeb_dec.state == "SLOWING":
                            out.speed_pct = out.speed_pct * aeb_dec.speed_scale
                        elif ovt_dec.state == "BLOCKED":
                            out.wheel_pct, out.speed_pct = 50.0, 0.0
                        elif ovt_dec.speed_cap_scale < 1.0:
                            out.speed_pct = out.speed_pct * ovt_dec.speed_cap_scale
                    self._last_output = out

                    is_new_ws_frame = ws is not None and ws.frame_id != self._last_dispatched_frame_id
                    fsm_changed = out.fsm_state != self._last_dispatched_fsm
                    safety_sig = (aeb_dec.state, ovt_dec.state)
                    safety_changed = safety_sig != self._last_live_safety_sig
                    self._last_live_safety_sig = safety_sig

                    if out.fsm_state == "DRIVING":
                        # Dispatch UDP on new distinct vision frame (~22 Hz), FSM transition, or AEB/Overtake transition
                        if is_new_ws_frame or fsm_changed or safety_changed:
                            self._send_actuator(out.wheel_pct, out.speed_pct)
                            if ws is not None:
                                self._last_dispatched_frame_id = ws.frame_id
                            self._last_dispatched_fsm = "DRIVING"
                        if self._run_started_wall_s is not None:
                            self._elapsed_s = max(0.0, loop_t0 - self._run_started_wall_s)
                        self._update_live_metrics_locked(ws, loop_t0)
                        self._log_telemetry_row_locked(ws, out, now_s=loop_t0)
                    elif out.fsm_state == "SAFETY_PAUSE":
                        if fsm_changed:
                            self._send_actuator(50.0, 0.0)
                            self._last_dispatched_fsm = "SAFETY_PAUSE"
                            self._last_stop_refresh_s = loop_t0
                        self._last_message = out.stop_reason or "SAFETY_PAUSE"
                        self._update_live_metrics_locked(ws, loop_t0)
                        self._log_telemetry_row_locked(ws, out, now_s=loop_t0)
                    elif out.fsm_state == "E_STOP":
                        if fsm_changed:
                            self._send_actuator(50.0, 0.0)
                            self._last_dispatched_fsm = "E_STOP"
                            self._last_stop_refresh_s = loop_t0
                        self._authority.release(ControlOwner.OVERHEAD_AUTO)
                        if out.stop_reason:
                            self._last_message = f"E-STOP: {out.stop_reason}"
                    else:
                        if fsm_changed:
                            self._send_actuator(50.0, 0.0)
                            self._last_dispatched_fsm = out.fsm_state
                            self._last_stop_refresh_s = loop_t0

                    self._push_live_overlay(out)
                    if self._run_recorder.active and not self._fpv_bound_to_referee:
                        if self._live_jpegs_provider is not None:
                            seq, ov_jpg, raw_jpg = self._live_jpegs_provider()
                        else:
                            seq, ov_jpg, raw_jpg = get_referee_manager().get_latest_jpegs()
                        if ov_jpg and seq != self._last_rec_jpeg_seq:
                            self._last_rec_jpeg_seq = seq
                            ov_dec = cv2.imdecode(np.frombuffer(ov_jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                            raw_dec = (
                                cv2.imdecode(np.frombuffer(raw_jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                                if raw_jpg
                                else None
                            )
                            if ov_dec is not None:
                                self._run_recorder.enqueue_frames(
                                    raw_dec if raw_dec is not None else ov_dec,
                                    ov_dec,
                                )
                    # Auto-flush passive FPV recorder if parallel Referee race finished
                    if self._fpv_bound_to_referee and self._fpv_recorder.is_active:
                        ref_st = get_referee_manager().get_status()
                        if ref_st.get("race_state") == "FINISHED" or not ref_st.get("active_export_dir"):
                            self._fpv_bound_to_referee = False
                            threading.Thread(
                                target=self._fpv_recorder.stop_and_flush,
                                kwargs={"timeout_s": 2.0},
                                daemon=True,
                            ).start()
                    target_dt = 0.020  # 50 Hz

                inst_fps = 1.0 / max(1e-4, dt_wall)
                fps_ema = inst_fps if fps_ema == 0.0 else (0.85 * fps_ema + 0.15 * inst_fps)
                self._control_fps = round(fps_ema, 1)

            sleep_s = target_dt - (time.perf_counter() - loop_t0)
            if sleep_s > 0.001:
                time.sleep(sleep_s)

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            now_s = time.perf_counter()
            ws = self._last_world_state
            has_cal = bool(ws is not None and ws.track.has_centerline)
            if self._mode == "sim" and self._sim is not None:
                vis_lat_ms = float(self._sim.latency_ms)
                laps = self._sim.laps
                lpm = self._sim.lpm
                off_ev = self._sim.off_track_events
            else:
                vis_lat_ms = (
                    round(max(0.0, (now_s - ws.timestamp_s) * 1000.0), 1)
                    if (self._connected and ws is not None)
                    else 0.0
                )
                laps, lpm, off_ev = self._resolve_live_metrics_locked()

            out = self._last_output
            st = OverheadDriveState(
                running=self._connected,
                mode=self._mode,
                fsm_state=self._ctrl.fsm_state,
                stop_reason=self._ctrl.stop_reason,
                control_owner=self._authority.owner.value,
                direction=self._cfg.direction,
                gear=self._cfg.gear,
                heading_rad=round(out.heading_rad, 4) if out.heading_rad is not None else None,
                heading_source=out.heading_source,
                commanded_wheel=round(out.wheel_pct, 1),
                commanded_speed=round(out.speed_pct, 1),
                lookahead_point=[round(out.lookahead_point[0], 1), round(out.lookahead_point[1], 1)]
                if out.lookahead_point
                else None,
                planned_arc=[[p[0], p[1]] for p in out.planned_arc],
                vision_latency_ms=vis_lat_ms,
                control_fps=self._control_fps,
                last_processed_frame_id=self._ctrl._last_processed_frame_id,
                laps=laps,
                lpm=lpm,
                off_track_events=off_ev,
                elapsed_s=round(self._elapsed_s, 1),
                sim_speed_mult=self._cfg.sim_speed_mult if self._mode == "sim" else 1,
                has_calibration=has_cal,
                fpv_recording=self._fpv_recorder.is_recording,
                fpv_recording_status=self._fpv_recorder.status_note if self._cfg.record_fpv_video else "OFF",
                fpv_status=self._fpv_recorder.status_note if self._cfg.record_fpv_video else "OFF",
                export_ready=self._export_ready,
                last_export_id=self._last_export_id,
                sim_pipeline="overhead_fpv" if self._mode == "sim" else "live",
                scenario_id=self._cfg.scenario_id if self._mode == "sim" else "clean",
                scenario_metrics=(
                    self._sim.scenario_engine.last_metrics.to_summary_dict()
                    if (self._mode == "sim" and self._sim is not None)
                    else None
                ),
                aeb_enabled=bool(self._cfg.aeb_enabled),
                aeb_state=self._last_aeb_decision.state,
                aeb_info=self._last_aeb_decision.to_status_dict(),
                overtake_enabled=bool(self._cfg.overtake_enabled),
                overtake_state=self._last_ovt_decision.state,
                overtake_side=self._last_ovt_decision.pass_side,
                last_message=self._last_message,
                config=self._cfg.to_dict(),
            )
            d = st.to_dict()
            d["cte_px"] = round(out.cross_track_err_px, 1)
            d["overtake_reason"] = self._last_ovt_decision.side_reason
            return d


_SERVICE = OverheadDriveService()


def get_overhead_drive_service() -> OverheadDriveService:
    return _SERVICE


def shutdown_overhead_drive() -> None:
    _SERVICE.disconnect()
