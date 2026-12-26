"""Isolated multiprocessing worker & lifecycle manager for the Overhead Smart Referee.

Architecture guarantees:
- Runs in a dedicated `spawn` process (zero GIL contention with V1 autonomous driving).
- Sets BELOW_NORMAL_PRIORITY_CLASS on Windows so the OS scheduler always
  prioritizes real-time RC car control.
- Encodes MJPEG frames inside the worker and writes them to SharedMemory
  protected by a short multiprocessing.Lock (zero buffer tearing).
- Best-effort disables USB webcam Auto-Exposure and Auto-WB on open.
- Clean shutdown via stop_event + join + terminate fallback + SharedMemory unlink
  registered with atexit and invoked from FastAPI lifespan.
"""

from __future__ import annotations

import atexit
import ctypes
import math
import multiprocessing as mp
from multiprocessing import shared_memory
from pathlib import Path
import queue
import struct
import sys
import threading
import time
from typing import Any, Optional

import cv2
import numpy as np

from src.referee.calibration import (
    apply_mask_brush,
    apply_mask_polygon,
    auto_detect_track_mask,
    auto_place_sectors_from_finish,
    build_track_mask_magic_wand,
    compute_padded_homography,
    compute_temporal_median_bg,
    detect_aruco_corners,
    list_profiles,
    load_profile,
    sample_sticker_color,
    save_profile,
    warp_topdown,
)
from src.referee.camera_discovery import save_last_camera_index
from src.referee.detector_tracker import OverheadCarTracker
from src.referee.exporter import RaceArtifactRecorder
from src.referee.race_engine import RaceEngine
from src.referee.synthetic_source import SyntheticOverheadSource
from src.referee.vision_layer import OverheadVisionLayer
from src.referee.types import (
    CarColorProfile,
    CarDetection,
    CarRaceTelemetry,
    LineGate,
    RefereeConfig,
    RefereeSnapshot,
    TrackProfile,
)

PROFILES_DIR = Path("profiles/referee")
OVERHEAD_VIDEOS_DIR = Path("data/overhead")
UPLOADS_DIR = Path("runs/referee/uploads")
SHM_FRAME_BYTES = 512 * 1024  # 512 KB tear-free JPEG slot


def list_overhead_videos() -> list[str]:
    """List user-uploaded overhead video files under runs/referee/uploads/."""
    if not UPLOADS_DIR.exists():
        return []
    exts = {".mp4", ".avi", ".mov", ".mkv"}
    return sorted(
        p.name for p in UPLOADS_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in exts
    )
SHM_HEADER_FMT = "<III"  # (seq_id: uint32, overlay_len: uint32, raw_len: uint32)
SHM_HEADER_SIZE = struct.calcsize(SHM_HEADER_FMT)


def _set_below_normal_priority() -> None:
    """Lower worker OS priority on Windows so autonomous driving always wins CPU."""
    if sys.platform != "win32":
        return
    try:
        BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        ctypes.windll.kernel32.SetPriorityClass(handle, BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass


class LatestFrameCamera:
    """Zero-queue background grabber wrapping cv2.VideoCapture to drop stale OS USB frames."""

    def __init__(self, cap: cv2.VideoCapture, first_frame: Optional[np.ndarray] = None) -> None:
        self._cap = cap
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._frame: Optional[np.ndarray] = first_frame
        self._ok: bool = first_frame is not None
        self._seq: int = 1 if first_frame is not None else 0
        self._last_read_seq: int = 0
        self._cond = threading.Condition(self._lock)
        self._thread = threading.Thread(target=self._grab_loop, name="OverheadUsbGrabber", daemon=True)
        self._thread.start()

    def _grab_loop(self) -> None:
        while not self._stop.is_set():
            ok, fr = self._cap.read()
            if not ok or fr is None:
                with self._lock:
                    self._ok = False
                    self._cond.notify_all()
                time.sleep(0.01)
                continue
            with self._lock:
                self._frame = fr
                self._ok = True
                self._seq += 1
                self._cond.notify_all()

    def isOpened(self) -> bool:
        return not self._stop.is_set() and self._cap.isOpened()

    def get(self, prop_id: int) -> float:
        try:
            return float(self._cap.get(prop_id))
        except Exception:
            return 0.0

    def read(self) -> tuple[bool, Optional[np.ndarray]]:
        with self._lock:
            if self._seq == self._last_read_seq and not self._stop.is_set():
                self._cond.wait(timeout=0.06)
            if self._frame is None or not self._ok:
                return False, None
            self._last_read_seq = self._seq
            return True, self._frame

    def release(self) -> None:
        self._stop.set()
        with self._lock:
            self._cond.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        try:
            self._cap.release()
        except Exception:
            pass


def _open_usb_camera(index: int, width: int, height: int) -> Optional[Any]:
    """Open USB webcam fast (~400ms) with CAP_PROP_BUFFERSIZE=1 and zero-queue latest-frame grabber."""
    if sys.platform == "win32":
        mjpg = cv2.VideoWriter_fourcc(*"MJPG")
        cap = cv2.VideoCapture(
            index,
            cv2.CAP_DSHOW,
            [
                cv2.CAP_PROP_FOURCC,
                mjpg,
                cv2.CAP_PROP_FRAME_WIDTH,
                1280,
                cv2.CAP_PROP_FRAME_HEIGHT,
                720,
            ],
        )
        if not cap.isOpened():
            cap.release()
            # Fallback to default DSHOW format if webcam rejects 1280x720 MJPG
            cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(index)

    if not cap.isOpened():
        cap.release()
        return None

    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass

    # Verify the camera actually delivers frames before accepting it
    ok, test_frame = cap.read()
    if not ok or test_frame is None:
        cap.release()
        return None
    return LatestFrameCamera(cap, first_frame=test_frame)


def _draw_checkered_finish_line(
    img: np.ndarray,
    p1: tuple[float, float],
    p2: tuple[float, float],
    label: str = "FINISH",
    rows: int = 2,
    cell_px: float = 6.0,
    accent_bgr: tuple[int, int, int] = (210, 224, 240),
) -> None:
    """Draw a crisp 2-row black-and-white checkered racing finish grid on an overlay image."""
    x1, y1 = float(p1[0]), float(p1[1])
    x2, y2 = float(p2[0]), float(p2[1])
    dx, dy = x2 - x1, y2 - y1
    seg_len = math.hypot(dx, dy)
    if seg_len < 6.0:
        return
    ux, uy = dx / seg_len, dy / seg_len
    nx, ny = -uy, ux  # perpendicular to the finish line (along track direction)

    n_cols = max(4, int(round(seg_len / cell_px)))
    step_u = seg_len / float(n_cols)
    thick = rows * cell_px
    half_t = 0.5 * thick

    # Crisp outer dark + white border around the checkered strip
    corners_outer = np.array(
        [
            [x1 - nx * (half_t + 1.5), y1 - ny * (half_t + 1.5)],
            [x2 - nx * (half_t + 1.5), y2 - ny * (half_t + 1.5)],
            [x2 + nx * (half_t + 1.5), y2 + ny * (half_t + 1.5)],
            [x1 + nx * (half_t + 1.5), y1 + ny * (half_t + 1.5)],
        ],
        dtype=np.int32,
    )
    cv2.fillConvexPoly(img, corners_outer, (18, 22, 30), cv2.LINE_AA)

    for r in range(rows):
        n0 = -half_t + r * cell_px
        n1 = n0 + cell_px
        for c in range(n_cols):
            u0 = c * step_u
            u1 = (c + 1) * step_u
            quad = np.array(
                [
                    [x1 + ux * u0 + nx * n0, y1 + uy * u0 + ny * n0],
                    [x1 + ux * u1 + nx * n0, y1 + uy * u1 + ny * n0],
                    [x1 + ux * u1 + nx * n1, y1 + uy * u1 + ny * n1],
                    [x1 + ux * u0 + nx * n1, y1 + uy * u0 + ny * n1],
                ],
                dtype=np.int32,
            )
            col = (245, 248, 252) if (r + c) % 2 == 0 else (18, 22, 28)
            cv2.fillConvexPoly(img, quad, col, cv2.LINE_AA)

    cv2.polylines(img, [corners_outer], True, accent_bgr, 1, cv2.LINE_AA)

    if label:
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.38
        (tw, th), _ = cv2.getTextSize(label, font, scale, 1)
        pad_x, pad_y = 5, 3
        pill_w = tw + 2 * pad_x
        pill_h = th + 2 * pad_y
        # Offset pill cleanly outside the checkered strip along its normal at any angle
        clear_dist = half_t + 6.0 + abs(nx) * (0.5 * pill_w) + abs(ny) * (0.5 * pill_h)
        cx_lbl = 0.5 * (x1 + x2) + nx * clear_dist
        cy_lbl = 0.5 * (y1 + y2) + ny * clear_dist
        px1 = int(round(cx_lbl - 0.5 * pill_w))
        py1 = int(round(cy_lbl - 0.5 * pill_h))
        px1 = max(4, min(img.shape[1] - pill_w - 4, px1))
        py1 = max(30, min(img.shape[0] - pill_h - 4, py1))
        px2 = px1 + pill_w
        py2 = py1 + pill_h
        cv2.rectangle(img, (px1, py1), (px2, py2), (14, 18, 26), -1)
        cv2.rectangle(img, (px1, py1), (px2, py2), accent_bgr, 1, cv2.LINE_AA)
        cv2.putText(img, label, (px1 + pad_x, py2 - pad_y), font, scale, (242, 247, 255), 1, cv2.LINE_AA)


def _render_referee_overlay(
    frame_bgr: np.ndarray,
    view_mode: str,
    corners_src: list[tuple[float, float]],
    track_mask: Optional[np.ndarray],
    legal_mask: Optional[np.ndarray],
    sector_gates: list[LineGate],
    shared_finish: Optional[LineGate],
    car_colors: dict[str, CarColorProfile],
    detections: dict[str, CarDetection],
    telemetry: dict[str, CarRaceTelemetry],
    engine: RaceEngine,
    cfg: RefereeConfig,
    centerline_waypoints: Optional[list[tuple[float, float]]] = None,
    drive_overlay: Optional[dict[str, Any]] = None,
) -> np.ndarray:
    """Draw calibration guides, track mask, sector gates, car footprints, and race HUD."""
    out = frame_bgr.copy()
    h, w = out.shape[:2]

    if view_mode == "raw":
        # Draw picked 4 corners for homography calibration
        labels = ["TL", "TR", "BR", "BL"]
        for idx, (cx, cy) in enumerate(corners_src):
            pt = (int(round(cx)), int(round(cy)))
            cv2.circle(out, pt, 7, (0, 220, 255), -1, cv2.LINE_AA)
            cv2.putText(
                out,
                labels[idx] if idx < 4 else str(idx + 1),
                (pt[0] + 8, pt[1] - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 220, 255),
                2,
                cv2.LINE_AA,
            )
        if len(corners_src) == 4:
            poly = np.array([[int(round(x)), int(round(y))] for x, y in corners_src], dtype=np.int32)
            cv2.polylines(out, [poly], isClosed=True, color=(0, 220, 255), thickness=2, lineType=cv2.LINE_AA)
        return out

    # Top-down view overlays (use RETR_CCOMP so BOTH outer border AND inner island hole are drawn!)
    if track_mask is not None and track_mask.shape[:2] == (h, w):
        tint = np.zeros_like(out)
        tint[track_mask > 0] = (60, 190, 70)
        cv2.addWeighted(tint, 0.16, out, 1.0, 0, out)
        t_contours, _ = cv2.findContours(track_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, t_contours, -1, (70, 230, 120), 1, cv2.LINE_AA)

    if legal_mask is not None and legal_mask.shape[:2] == (h, w):
        contours, _ = cv2.findContours(legal_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, (60, 220, 235), 1, cv2.LINE_AA)

    # Subtle derived centerline loop guide (cyan dotted polyline) + optional drive direction arrows
    if centerline_waypoints and len(centerline_waypoints) >= 12:
        step_cl = max(1, len(centerline_waypoints) // 50)
        for idx in range(0, len(centerline_waypoints), step_cl):
            pt = (int(round(centerline_waypoints[idx][0])), int(round(centerline_waypoints[idx][1])))
            cv2.circle(out, pt, 1, (220, 200, 60), -1, cv2.LINE_AA)

        if drive_overlay and drive_overlay.get("show_arrows", True):
            pts_arr = np.array(centerline_waypoints, dtype=np.float64)
            x_a, y_a = pts_arr[:, 0], pts_arr[:, 1]
            signed_area = 0.5 * float(np.sum(x_a * np.roll(y_a, -1) - np.roll(x_a, -1) * y_a))
            if signed_area < 0.0:
                pts_arr = pts_arr[::-1]
            if str(drive_overlay.get("direction", "cw")).lower() == "ccw":
                pts_arr = pts_arr[::-1]
            n_cl = len(pts_arr)
            n_arrows = 10
            for k in range(n_arrows):
                i0 = (k * n_cl) // n_arrows
                i1 = (i0 + max(2, n_cl // 45)) % n_cl
                p0 = (int(round(pts_arr[i0, 0])), int(round(pts_arr[i0, 1])))
                p1 = (int(round(pts_arr[i1, 0])), int(round(pts_arr[i1, 1])))
                cv2.arrowedLine(out, p0, p1, (0, 215, 255), 2, cv2.LINE_AA, tipLength=0.45)

    # Optional Overhead Drive diagnostic overlay (lookahead target, planned arc, heading arrow)
    if drive_overlay:
        arc_pts = drive_overlay.get("planned_arc") or []
        if len(arc_pts) >= 2:
            poly = np.array([[int(round(p[0])), int(round(p[1]))] for p in arc_pts], dtype=np.int32)
            cv2.polylines(out, [poly], isClosed=False, color=(40, 170, 255), thickness=2, lineType=cv2.LINE_AA)
        la_pt = drive_overlay.get("lookahead_point")
        if la_pt and len(la_pt) == 2:
            cv2.circle(out, (int(round(la_pt[0])), int(round(la_pt[1]))), 6, (255, 230, 0), 2, cv2.LINE_AA)
            cv2.circle(out, (int(round(la_pt[0])), int(round(la_pt[1]))), 2, (255, 255, 255), -1, cv2.LINE_AA)
        hdg = drive_overlay.get("heading_rad")
        det_a = detections.get("Car A")
        if hdg is not None and det_a is not None and not det_a.lost:
            p0 = (int(round(det_a.x)), int(round(det_a.y)))
            p1 = (int(round(det_a.x + 26.0 * math.cos(float(hdg)))), int(round(det_a.y + 26.0 * math.sin(float(hdg)))))
            cv2.arrowedLine(out, p0, p1, (80, 255, 120), 2, cv2.LINE_AA, tipLength=0.35)

    # Sector gates (yellow)
    for idx, gate in enumerate(sector_gates):
        p1 = (int(round(gate.p1[0])), int(round(gate.p1[1])))
        p2 = (int(round(gate.p2[0])), int(round(gate.p2[1])))
        cv2.line(out, p1, p2, (0, 220, 255), 2, cv2.LINE_AA)
        mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
        cv2.putText(
            out,
            gate.label or f"S{idx + 1}",
            (mid[0] + 4, mid[1] - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 220, 255),
            2,
            cv2.LINE_AA,
        )

    # Unified Start/Finish line (crisp 2-row black-and-white checkered racing grid)
    show_shared_finish = shared_finish is not None and not (
        cfg.race_mode == "pursuit" and engine.race_state == "RACING"
    )
    if show_shared_finish and shared_finish is not None:
        _draw_checkered_finish_line(out, shared_finish.p1, shared_finish.p2, label="FINISH")

    # Per-car personal finish lines + footprints + labels
    for cid, tel in telemetry.items():
        if cfg.participant_mode == "solo" and cid != "Car A":
            continue
        prof = car_colors.get(cid)
        color = prof.display_bgr if prof is not None else (0, 220, 255)

        if cfg.race_mode == "pursuit" and tel.personal_line is not None:
            p1 = (float(tel.personal_line[0][0]), float(tel.personal_line[0][1]))
            p2 = (float(tel.personal_line[1][0]), float(tel.personal_line[1][1]))
            short_id = cid.split()[-1] if cid else ""
            _draw_checkered_finish_line(
                out,
                p1,
                p2,
                label=f"FINISH {short_id}".strip(),
                accent_bgr=color,
            )

        det = detections.get(cid)
        if det is not None and not det.lost:
            draw_col = (30, 30, 255) if det.is_off_track else color
            rect = (
                (det.x, det.y),
                (cfg.car_length_px, cfg.car_width_px),
                math.degrees(det.heading_rad),
            )
            box = np.int32(np.round(cv2.boxPoints(rect)))
            cv2.polylines(out, [box], isClosed=True, color=draw_col, thickness=2, lineType=cv2.LINE_AA)
            cv2.circle(out, (int(round(det.x)), int(round(det.y))), 4, draw_col, -1)

            lpm_str = f" {tel.lpm:.1f}/m" if tel.laps > 0 else ""
            tag = f"{cid} L{tel.laps}{lpm_str}"
            if det.is_off_track:
                tag += " OFF!"
            elif not det.detected:
                tag += " (C)"
            cv2.putText(
                out,
                tag,
                (int(round(det.x)) + 10, int(round(det.y)) - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                draw_col,
                2,
                cv2.LINE_AA,
            )

    # Top compact HUD strip: show Overhead Drive banner on top when active & Referee is IDLE
    cv2.rectangle(out, (0, 0), (w, 28), (18, 22, 30), -1)
    if drive_overlay and engine.race_state == "IDLE":
        fsm_s = str(drive_overlay.get("fsm_state", "IDLE"))
        dir_s = str(drive_overlay.get("direction", "cw")).upper()
        gear_s = "R" if str(drive_overlay.get("gear", "D")).upper() == "R" else "D"
        w_pct = float(drive_overlay.get("wheel_pct", 50.0))
        s_pct = float(drive_overlay.get("speed_pct", 0.0))
        s_cap = float(drive_overlay.get("speed_cap", 18.0))
        od_laps = int(drive_overlay.get("laps", 0))
        od_off = int(drive_overlay.get("off_track", 0))
        st_cols = {
            "IDLE": (185, 200, 220),
            "DRIVING": (80, 240, 140),
            "SAFETY_PAUSE": (40, 195, 255),
            "E_STOP": (70, 70, 255),
        }
        x_hud = 8
        if gear_s == "R":
            cv2.rectangle(out, (6, 4), (52, 24), (24, 95, 235), -1)
            cv2.putText(out, "REV", (12, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            x_hud = 58
        hud_txt = (
            f"OVERHEAD DRIVE | {gear_s} | {dir_s} | {fsm_s} | STEER {w_pct:.0f}% | "
            f"SPD {s_pct:.1f}%/{s_cap:.0f}% | L:{od_laps} | OFF:{od_off}"
        )
        cv2.putText(
            out,
            hud_txt,
            (x_hud, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            st_cols.get(fsm_s, (220, 225, 235)),
            1,
            cv2.LINE_AA,
        )
    else:
        pmode = "SOLO" if cfg.participant_mode == "solo" else "H2H"
        hud_left = f"REFEREE | {pmode} | {engine.race_state} | {engine.race_elapsed_s:05.2f}s | {cfg.race_mode.upper()}"
        cv2.putText(out, hud_left, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 235, 245), 1, cv2.LINE_AA)

    if engine.winner is not None:
        banner = f"WINNER: {engine.winner}"
        cv2.rectangle(out, (w // 2 - 125, h - 42), (w // 2 + 125, h - 10), (20, 140, 45), -1)
        cv2.putText(
            out,
            banner,
            (w // 2 - 105, h - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return out


def referee_process_main(
    cmd_queue: "mp.Queue[dict[str, Any]]",
    status_queue: "mp.Queue[dict[str, Any]]",
    shm_name: str,
    shm_size: int,
    shm_lock: Any,
    stop_event: Any,
) -> None:
    """Top-level Windows spawn-safe entry point for the Overhead Referee process."""
    _set_below_normal_priority()

    shm = shared_memory.SharedMemory(name=shm_name)
    cfg = RefereeConfig()
    vision = OverheadVisionLayer(cfg)
    tracker = vision.tracker
    engine = RaceEngine(cfg)
    recorder = RaceArtifactRecorder()
    last_export_dir: Optional[str] = None
    last_export_id: Optional[str] = None
    drive_overlay: Optional[dict[str, Any]] = None

    source_name = "synthetic"
    view_mode = "topdown"
    video_paused = False
    video_frame = 0
    video_total_frames = 0
    video_path: Optional[Path] = None
    corners_mode = "none"  # "none" | "auto" | "manual"
    mask_mode = "none"  # "none" | "auto" | "manual"
    profile_name = "synthetic_default"
    last_message = "Ready (Synthetic Overhead Sim parked behind Start/Finish)"

    synth: Optional[SyntheticOverheadSource] = None
    cap: Optional[cv2.VideoCapture] = None

    corners_src: list[tuple[float, float]] = []
    homography: Optional[np.ndarray] = None
    bg_raw: Optional[np.ndarray] = None
    bg_topdown: Optional[np.ndarray] = None
    track_mask: Optional[np.ndarray] = None
    sector_gates: list[LineGate] = []
    shared_finish: Optional[LineGate] = None
    car_colors: dict[str, CarColorProfile] = {}

    def _init_synthetic_defaults() -> None:
        nonlocal synth, corners_src, homography, bg_raw, bg_topdown, track_mask
        nonlocal sector_gates, shared_finish, car_colors, corners_mode, mask_mode
        if synth is None:
            synth = SyntheticOverheadSource(
                width=cfg.proc_width,
                height=cfg.proc_height,
                padding_ratio=cfg.homography_padding_ratio,
                draw_aruco_corners=True,
            )
        else:
            synth.reset()
        synth.set_participant_mode(cfg.participant_mode)
        corners_src = synth.ground_truth_corners_raw()
        homography = synth.ground_truth_homography()
        bg_raw = synth.ground_truth_bg_raw()
        bg_topdown = synth.ground_truth_bg_topdown()
        track_mask = synth.ground_truth_track_mask()
        sector_gates = synth.ground_truth_sector_gates()
        shared_finish = synth.ground_truth_shared_finish_line()
        synth.park_behind_start(cfg.race_mode, shared_finish)
        corners_mode = "manual"
        mask_mode = "manual"
        vision.aruco_calibrated = False

        tracker.set_background(bg_topdown)
        vision.set_track_mask(track_mask)
        # Auto-sample active cars from parked synthetic frame so demo works out of the box
        sample_td, _ = synth.step(dt=0.0, return_raw=False)
        poses = synth.get_car_poses_topdown()
        car_colors = {}
        tracker.clear_car_colors()
        for cid, (cx, cy, _) in poses.items():
            prof = sample_sticker_color(sample_td, (cx, cy), name=cid)
            car_colors[cid] = prof
            tracker.set_car_color(cid, prof)
        tracker.reset_tracks()
        engine.configure(cfg, sector_gates, shared_finish, track_mask)
        engine.reset()

    # Only initialize synthetic defaults if no immediate set_source command is queued
    if cmd_queue.empty():
        _init_synthetic_defaults()

    latest_raw: Optional[np.ndarray] = None
    latest_topdown: Optional[np.ndarray] = None
    latest_detections: dict[str, CarDetection] = {}
    latest_world_state_dict: Optional[dict[str, Any]] = None
    seq_id = 0
    fps_ema = 0.0
    last_loop_t = time.perf_counter()

    def _push_status(proc_ms: float) -> None:
        snap = RefereeSnapshot(
            running=True,
            source=source_name,
            view_mode=view_mode,
            video_paused=video_paused,
            video_frame=video_frame,
            video_total_frames=video_total_frames,
            fps=round(fps_ema, 1),
            proc_ms=round(proc_ms, 2),
            has_bg=bg_topdown is not None,
            has_homography=homography is not None,
            has_mask=track_mask is not None,
            has_centerline=len(vision.centerline_waypoints) >= 12,
            centerline_count=len(vision.centerline_waypoints),
            aruco_calibrated=vision.aruco_calibrated,
            corners_mode=corners_mode,
            mask_mode=mask_mode,
            sector_count=len(sector_gates),
            has_shared_line=shared_finish is not None,
            shared_finish_line=shared_finish.to_dict() if shared_finish is not None else None,
            sampled_cars=sorted(car_colors.keys()),
            participant_mode=cfg.participant_mode,
            race_state=engine.race_state,
            race_elapsed_s=round(engine.race_elapsed_s, 3),
            winner=engine.winner,
            win_gap_s=engine.win_gap_s,
            win_reason=engine.win_reason,
            cars={cid: tel.to_dict() for cid, tel in engine.get_telemetry().items()},
            config=cfg.to_dict(),
            profile_name=profile_name,
            recording_active=recorder.active and cfg.record_race,
            active_export_dir=str(recorder.out_dir) if (recorder.active and recorder.out_dir is not None) else None,
            last_export_dir=last_export_dir,
            last_export_id=last_export_id,
            dropped_rec_frames=recorder.dropped_frames,
            last_message=last_message,
        ).to_dict()
        snap["world_state"] = latest_world_state_dict
        # Drop stale status and keep only the latest snapshot
        try:
            while True:
                status_queue.get_nowait()
        except queue.Empty:
            pass
        try:
            status_queue.put_nowait(snap)
        except queue.Full:
            pass

    def _write_jpeg_shm(frame_bgr: np.ndarray, raw_topdown_bgr: Optional[np.ndarray] = None) -> None:
        nonlocal seq_id
        ok, enc = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
        if not ok:
            return
        payload = enc.tobytes()
        raw_payload = b""
        if raw_topdown_bgr is not None:
            ok_r, enc_r = cv2.imencode(".jpg", raw_topdown_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            if ok_r:
                raw_payload = enc_r.tobytes()
        if len(payload) + len(raw_payload) + SHM_HEADER_SIZE > shm_size:
            raw_payload = b""
            if len(payload) + SHM_HEADER_SIZE > shm_size:
                return
        seq_id = (seq_id + 1) & 0xFFFFFFFF
        header = struct.pack(SHM_HEADER_FMT, seq_id, len(payload), len(raw_payload))
        with shm_lock:
            shm.buf[:SHM_HEADER_SIZE] = header
            p_end = SHM_HEADER_SIZE + len(payload)
            shm.buf[SHM_HEADER_SIZE:p_end] = payload
            if raw_payload:
                shm.buf[p_end : p_end + len(raw_payload)] = raw_payload

    try:
        while not stop_event.is_set():
            loop_t0 = time.perf_counter()

            # 1. Drain all pending control commands
            while True:
                try:
                    cmd = cmd_queue.get_nowait()
                except queue.Empty:
                    break

                action = str(cmd.get("action", ""))
                if action == "shutdown":
                    stop_event.set()
                    break

                elif action == "set_source":
                    recorder.abort_or_close()
                    last_export_id = None
                    new_src = str(cmd.get("source", "synthetic"))
                    if cap is not None:
                        cap.release()
                        cap = None
                    video_paused = False
                    video_frame = 0
                    video_total_frames = 0
                    video_path = None
                    if new_src == "synthetic":
                        already_synth = (source_name == "synthetic" and synth is not None)
                        source_name = "synthetic"
                        view_mode = "topdown"
                        if not already_synth:
                            _init_synthetic_defaults()
                            last_message = "Switched to Synthetic Overhead Sim (parked behind Start/Finish)"
                        else:
                            assert synth is not None
                            synth.set_participant_mode(cfg.participant_mode)
                            synth.park_behind_start(cfg.race_mode, shared_finish)
                            last_message = "Synthetic Overhead Sim active (calibration preserved)"
                    elif new_src.startswith("upload:") or new_src.startswith("video:"):
                        is_upload = new_src.startswith("upload:")
                        fname = Path(new_src.split(":", 1)[1]).name
                        candidate = (UPLOADS_DIR / fname) if is_upload else (OVERHEAD_VIDEOS_DIR / fname)
                        if candidate.exists():
                            cap = cv2.VideoCapture(str(candidate))
                            if cap.isOpened():
                                source_name = f"upload:{fname}" if is_upload else f"video:{fname}"
                                video_path = candidate
                                view_mode = "raw"
                                corners_src = []
                                homography = None
                                track_mask = None
                                sector_gates = []
                                shared_finish = None
                                corners_mode = "none"
                                mask_mode = "none"
                                vision.aruco_calibrated = False
                                engine.reset()
                                tracker.reset_tracks()
                                video_total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
                                cap.set(cv2.CAP_PROP_POS_FRAMES, 0.0)
                                ok0, f0 = cap.read()
                                if ok0 and f0 is not None:
                                    if f0.shape[1] != cfg.proc_width or f0.shape[0] != cfg.proc_height:
                                        f0 = cv2.resize(f0, (cfg.proc_width, cfg.proc_height))
                                    latest_raw = f0
                                video_frame = 0
                                video_paused = True  # Always start PAUSED on Frame 0 for calibration
                                # Auto-compute temporal median empty background
                                med_bg = compute_temporal_median_bg(
                                    candidate, cfg.proc_width, cfg.proc_height, num_samples=15
                                )
                                bg_raw = med_bg
                                bg_topdown = med_bg.copy() if med_bg is not None else None
                                if bg_topdown is not None:
                                    tracker.set_background(bg_topdown)
                                # Reset synthetic car colors and set clean single-car default
                                tracker.clear_car_colors()
                                prof_a = CarColorProfile(name="Car A", h_center=22, h_tol=18, display_bgr=(0, 220, 255))
                                car_colors = {"Car A": prof_a}
                                tracker.set_car_color("Car A", prof_a)
                                last_message = (
                                    f"Loaded '{fname}' paused at frame 0/{video_total_frames} "
                                    "— calibrate then press Play or Start Race"
                                )
                            else:
                                cap.release()
                                cap = None
                                last_message = f"Failed to open video '{fname}'"
                        else:
                            last_message = f"Video not found: '{fname}'"
                    elif new_src.startswith("usb:"):
                        try:
                            cam_idx = int(new_src.split(":", 1)[1])
                        except ValueError:
                            cam_idx = 0
                        cap = _open_usb_camera(cam_idx, cfg.proc_width, cfg.proc_height)
                        corners_mode = "none"
                        mask_mode = "none"
                        vision.aruco_calibrated = False
                        if cap is not None:
                            save_last_camera_index(cam_idx)
                            source_name = f"usb:{cam_idx}"
                            view_mode = "raw"
                            corners_src = []
                            homography = None
                            bg_raw = None
                            bg_topdown = None
                            track_mask = None
                            sector_gates = []
                            shared_finish = None
                            car_colors = {}
                            tracker.clear_calibration()
                            engine.reset()
                            last_message = f"Opened USB Camera {cam_idx}"
                        else:
                            source_name = f"usb:{cam_idx}"
                            view_mode = "raw"
                            corners_src = []
                            homography = None
                            bg_raw = None
                            bg_topdown = None
                            track_mask = None
                            sector_gates = []
                            shared_finish = None
                            car_colors = {}
                            tracker.clear_calibration()
                            engine.reset()
                            last_message = (
                                f"USB Camera {cam_idx} busy or unavailable "
                                "(unplug/replug USB or close Windows Camera and retry)"
                            )
                            # Render an explicit status frame instead of silently showing Synthetic
                            err_img = np.full((cfg.proc_height, cfg.proc_width, 3), (18, 22, 30), dtype=np.uint8)
                            cv2.putText(
                                err_img,
                                f"USB Camera {cam_idx} Unavailable",
                                (140, 165),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.9,
                                (80, 110, 255),
                                2,
                                cv2.LINE_AA,
                            )
                            cv2.putText(
                                err_img,
                                "Close other camera apps or unplug/replug USB, then click Start",
                                (62, 205),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.52,
                                (200, 210, 225),
                                1,
                                cv2.LINE_AA,
                            )
                            _write_jpeg_shm(err_img)
                            _push_status(0.0)

                elif action == "video_control":
                    vc = str(cmd.get("command", ""))
                    is_file_src = source_name.startswith("upload:") or source_name.startswith("video:")
                    if vc == "pause":
                        video_paused = True
                        last_message = f"Video paused at frame {video_frame}/{video_total_frames}"
                    elif vc == "resume":
                        video_paused = False
                        last_message = "Video playing"
                    elif vc == "toggle_pause":
                        video_paused = not video_paused
                        last_message = "Video paused" if video_paused else "Video playing"
                    elif vc == "restart" and cap is not None and is_file_src:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0.0)
                        ok0, f0 = cap.read()
                        if ok0 and f0 is not None:
                            if f0.shape[1] != cfg.proc_width or f0.shape[0] != cfg.proc_height:
                                f0 = cv2.resize(f0, (cfg.proc_width, cfg.proc_height))
                            latest_raw = f0
                        video_frame = 0
                        tracker.reset_tracks()
                        engine.reset()
                        video_paused = True
                        last_message = "Video restarted (paused at frame 0)"

                elif action == "video_seek":
                    is_file_src = source_name.startswith("upload:") or source_name.startswith("video:")
                    if cap is not None and is_file_src:
                        target_f = max(0, min(max(0, video_total_frames - 1), int(cmd.get("frame", 0))))
                        cap.set(cv2.CAP_PROP_POS_FRAMES, float(target_f))
                        ok_s, fr_s = cap.read()
                        if ok_s and fr_s is not None:
                            if fr_s.shape[1] != cfg.proc_width or fr_s.shape[0] != cfg.proc_height:
                                fr_s = cv2.resize(fr_s, (cfg.proc_width, cfg.proc_height))
                            latest_raw = fr_s
                            video_frame = target_f
                            video_paused = True
                            tracker.reset_tracks()
                            last_message = f"Paused at frame {video_frame}/{video_total_frames}"

                elif action == "set_view_mode":
                    vm = str(cmd.get("view_mode", "topdown"))
                    if vm in ("raw", "topdown"):
                        view_mode = vm

                elif action == "set_drive_overlay":
                    ov = cmd.get("overlay")
                    drive_overlay = dict(ov) if isinstance(ov, dict) else None

                elif action == "capture_bg":
                    if source_name == "synthetic" and synth is not None:
                        bg_raw = synth.ground_truth_bg_raw()
                    elif (source_name.startswith("upload:") or source_name.startswith("video:")) and video_path is not None:
                        if video_paused and latest_raw is not None:
                            bg_raw = latest_raw.copy()
                        else:
                            bg_raw = compute_temporal_median_bg(
                                video_path, cfg.proc_width, cfg.proc_height, num_samples=15
                            )
                    elif cap is not None:
                        frames = []
                        for _ in range(5):
                            ok_r, fr = cap.read()
                            if ok_r and fr is not None:
                                frames.append(
                                    cv2.resize(fr, (cfg.proc_width, cfg.proc_height)).astype(np.float32)
                                )
                        if frames:
                            bg_raw = np.mean(frames, axis=0).astype(np.uint8)
                    elif latest_raw is not None:
                        bg_raw = latest_raw.copy()

                    if bg_raw is not None:
                        bg_topdown = (
                            warp_topdown(bg_raw, homography, cfg.proc_width, cfg.proc_height)
                            if homography is not None
                            else bg_raw.copy()
                        )
                        tracker.set_background(bg_topdown)
                        tracker.reset_tracks()
                        last_message = "Captured fresh empty track background"

                elif action == "set_corners":
                    pts = cmd.get("corners", [])
                    if len(pts) == 4:
                        corners_src = [(float(p[0]), float(p[1])) for p in pts]
                        homography = compute_padded_homography(
                            corners_src,
                            dst_w=cfg.proc_width,
                            dst_h=cfg.proc_height,
                            padding_ratio=cfg.homography_padding_ratio,
                        )
                        vision.aruco_calibrated = False
                        corners_mode = "manual"
                        if bg_raw is not None:
                            bg_topdown = warp_topdown(bg_raw, homography, cfg.proc_width, cfg.proc_height)
                            tracker.set_background(bg_topdown)
                        view_mode = "topdown"
                        last_message = "Applied manual 4-corner padded Homography"

                elif action == "auto_corners":
                    src_img = latest_raw if latest_raw is not None else bg_raw
                    if src_img is None:
                        last_message = "Auto-corners failed: no camera frame yet"
                    else:
                        det_corners, found_ids, missing_ids = detect_aruco_corners(src_img)
                        if det_corners is not None:
                            corners_src = det_corners
                            homography = compute_padded_homography(
                                corners_src,
                                dst_w=cfg.proc_width,
                                dst_h=cfg.proc_height,
                                padding_ratio=cfg.homography_padding_ratio,
                            )
                            vision.aruco_calibrated = True
                            corners_mode = "auto"
                            if bg_raw is not None:
                                bg_topdown = warp_topdown(bg_raw, homography, cfg.proc_width, cfg.proc_height)
                                tracker.set_background(bg_topdown)
                            view_mode = "topdown"
                            last_message = "Auto-corners locked via ArUco IDs [0(TL), 1(TR), 2(BR), 3(BL)]"
                        else:
                            id_names = {0: "0(TL)", 1: "1(TR)", 2: "2(BR)", 3: "3(BL)"}
                            miss_txt = ", ".join(id_names.get(m, str(m)) for m in missing_ids)
                            found_txt = ", ".join(id_names.get(f, str(f)) for f in found_ids) or "none"
                            last_message = (
                                f"Auto-corners: found [{found_txt}], missing [{miss_txt}] "
                                "— kept existing corners; use manual 4 Corners"
                            )

                elif action == "auto_mask":
                    mask_src = bg_topdown if bg_topdown is not None else latest_topdown
                    if mask_src is None:
                        last_message = "Auto track mask failed: capture background first"
                    else:
                        auto_m = auto_detect_track_mask(mask_src)
                        if auto_m is not None:
                            track_mask = auto_m
                            mask_mode = "auto"
                            vision.set_track_mask(track_mask)
                            engine.configure(cfg, sector_gates, shared_finish, track_mask)
                            cl_info = (
                                f"centerline={len(vision.centerline_waypoints)}pts"
                                if vision.centerline_waypoints
                                else "manual sectors"
                            )
                            last_message = f"Auto track mask detected ({cl_info})"
                        else:
                            last_message = (
                                "Auto track mask failed (dark mat or glare) "
                                "— kept existing mask; use Magic Wand or Brush"
                            )

                elif action == "recompute_centerline":
                    if track_mask is not None:
                        vision.set_track_mask(track_mask, auto_extract_centerline=True)
                        cl_n = len(vision.centerline_waypoints)
                        last_message = (
                            f"Centerline updated ({cl_n}pts)"
                            if cl_n >= 12
                            else "Mask updated (no closed centerline; manual sectors active)"
                        )

                elif action == "clear_step":
                    step_name = str(cmd.get("step", ""))
                    if step_name == "corners":
                        corners_src = []
                        homography = None
                        vision.aruco_calibrated = False
                        corners_mode = "none"
                        view_mode = "raw"
                        last_message = "Cleared 4-corner Homography"
                    elif step_name == "mask":
                        track_mask = None
                        mask_mode = "none"
                        vision.track_mask = None
                        vision.centerline_waypoints = []
                        tracker._track_mask = None
                        tracker._legal_mask = None
                        engine.configure(cfg, sector_gates, shared_finish, None)
                        last_message = "Cleared track mask & centerline"
                    elif step_name == "sectors":
                        sector_gates = []
                        engine.configure(cfg, sector_gates, shared_finish, track_mask)
                        last_message = "Cleared 3 sector gates"
                    elif step_name == "shared_line":
                        shared_finish = None
                        engine.configure(cfg, sector_gates, None, track_mask)
                        last_message = "Cleared shared finish line"
                    elif step_name == "colors":
                        car_colors = {}
                        tracker.clear_car_colors()
                        last_message = "Cleared sampled car colors"

                elif action == "magic_wand_mask":
                    # Always use the current sharp topdown frame for Magic Wand
                    # (and capture it as bg_topdown if no empty BG was captured yet).
                    wand_src = latest_topdown if latest_topdown is not None else bg_topdown
                    if bg_topdown is None and latest_topdown is not None:
                        bg_topdown = latest_topdown.copy()
                        tracker.set_background(bg_topdown)
                    if wand_src is not None:
                        sx = int(round(float(cmd.get("x", cfg.proc_width // 2))))
                        sy = int(round(float(cmd.get("y", cfg.proc_height // 2))))
                        tol = float(cmd.get("tolerance", 24.0))
                        track_mask = build_track_mask_magic_wand(wand_src, (sx, sy), lab_tolerance=tol)
                        mask_mode = "manual"
                        vision.set_track_mask(track_mask)
                        engine.configure(cfg, sector_gates, shared_finish, track_mask)
                        cl_info = f"centerline={len(vision.centerline_waypoints)}pts" if vision.centerline_waypoints else "manual sectors"
                        last_message = f"Generated manual track mask (tol={tol:.0f}, {cl_info})"

                elif action == "edit_mask_polygon":
                    pts = cmd.get("points", [])
                    erase = bool(cmd.get("erase", False))
                    if track_mask is None:
                        track_mask = np.zeros((cfg.proc_height, cfg.proc_width), dtype=np.uint8)
                    track_mask = apply_mask_polygon(track_mask, pts, erase=erase)
                    mask_mode = "manual"
                    vision.set_track_mask(track_mask)
                    engine.configure(cfg, sector_gates, shared_finish, track_mask)
                    last_message = "Updated manual track mask polygon"

                elif action == "edit_mask_brush":
                    if track_mask is None:
                        track_mask = np.zeros((cfg.proc_height, cfg.proc_width), dtype=np.uint8)
                    track_mask = apply_mask_brush(
                        track_mask,
                        float(cmd.get("x", 0)),
                        float(cmd.get("y", 0)),
                        radius=int(cmd.get("radius", 14)),
                        erase=bool(cmd.get("erase", False)),
                    )
                    mask_mode = "manual"
                    # Skip expensive centerline re-extraction on every brush mousemove
                    vision.set_track_mask(track_mask, auto_extract_centerline=False)
                    engine.configure(cfg, sector_gates, shared_finish, track_mask)

                elif action == "set_sectors":
                    raw_gates = cmd.get("gates", [])
                    sector_gates = [LineGate.from_dict(g) for g in raw_gates]
                    engine.configure(cfg, sector_gates, shared_finish, track_mask)
                    last_message = f"Configured {len(sector_gates)} sector gates"

                elif action == "set_shared_line":
                    g = cmd.get("gate")
                    auto_sec = bool(cmd.get("auto_sectors", True))
                    shared_finish = LineGate.from_dict(g) if g else None
                    if shared_finish is not None and auto_sec:
                        if not vision.centerline_waypoints and track_mask is not None:
                            vision.set_track_mask(track_mask, auto_extract_centerline=True)
                        if vision.centerline_waypoints:
                            auto_gates = auto_place_sectors_from_finish(
                                vision.centerline_waypoints,
                                shared_finish,
                                track_mask,
                                parallax_margin_px=cfg.parallax_margin_px,
                                max_half_len_px=cfg.personal_line_max_half_len_px,
                            )
                            if len(auto_gates) == 3:
                                sector_gates = auto_gates
                                last_message = "Set Shared Finish Line & auto-placed S1/S2/S3"
                            else:
                                last_message = "Set Shared Finish Line (place S1-S3 manually)"
                        else:
                            last_message = "Set Shared Finish Line (no closed centerline; place S1-S3 manually)"
                    else:
                        last_message = "Updated shared finish line"
                    engine.configure(cfg, sector_gates, shared_finish, track_mask)
                    if source_name == "synthetic" and synth is not None and engine.race_state == "IDLE":
                        synth.park_behind_start(cfg.race_mode, shared_finish)
                        tracker.reset_tracks()

                elif action == "sample_color":
                    cid = str(cmd.get("car_id", "Car A"))
                    if latest_topdown is not None:
                        cx = float(cmd.get("x", 0.0))
                        cy = float(cmd.get("y", 0.0))
                        prof = sample_sticker_color(latest_topdown, (cx, cy), name=cid)
                        car_colors[cid] = prof
                        tracker.set_car_color(cid, prof)
                        last_message = f"Sampled {cid} sticker (H={prof.h_center}±{prof.h_tol})"

                elif action == "update_config":
                    updates = cmd.get("config", {})
                    merged = cfg.to_dict()
                    merged.update(updates)
                    cfg = RefereeConfig.from_dict(merged)
                    tracker.update_config(cfg)
                    if source_name == "synthetic" and synth is not None:
                        synth.set_participant_mode(cfg.participant_mode)
                        if engine.race_state == "IDLE":
                            synth.park_behind_start(cfg.race_mode, shared_finish)
                            # Ensure sampled car colors exist for active cars
                            sample_td, _ = synth.step(dt=0.0, return_raw=False)
                            poses = synth.get_car_poses_topdown()
                            for cid, (cx, cy, _) in poses.items():
                                if cid not in car_colors:
                                    prof = sample_sticker_color(sample_td, (cx, cy), name=cid)
                                    car_colors[cid] = prof
                                    tracker.set_car_color(cid, prof)
                    engine.configure(cfg, sector_gates, shared_finish, track_mask)
                    if "h_tol" in updates:
                        for prof in car_colors.values():
                            prof.h_tol = int(np.clip(int(updates["h_tol"]), 5, 35))
                    last_message = "Updated referee config"

                elif action == "start_race":
                    # Ensure synthetic defaults are initialized before precondition checks
                    if source_name == "synthetic" and synth is None:
                        _init_synthetic_defaults()

                    # Explicit precondition checks before starting
                    if cfg.race_mode == "shared" and shared_finish is None:
                        last_message = "Cannot start: draw Start/Finish line (4a. Finish) first"
                        continue
                    if len(sector_gates) == 0:
                        last_message = "Cannot start: place S1-S3 sector gates first"
                        continue

                    recorder.abort_or_close()
                    last_export_id = None
                    if source_name == "synthetic":
                        assert synth is not None
                        synth.set_participant_mode(cfg.participant_mode)
                        synth.park_behind_start(cfg.race_mode, shared_finish)
                        tracker.reset_tracks()
                        # Sample fresh parked detections behind Start/Finish
                        parked_raw, _ = synth.step(dt=0.0, return_raw=True)
                        vision.cfg = cfg
                        vision.homography = homography
                        vision.track_mask = track_mask
                        _, latest_detections, _ = vision.step(
                            raw_frame_bgr=parked_raw,
                            timestamp_s=time.perf_counter(),
                            dt=1.0 / max(10.0, cfg.target_fps),
                            source=source_name,
                        )
                    elif source_name.startswith("upload:") or source_name.startswith("video:"):
                        # Automatically resume playback when Start Race is pressed on a paused video
                        video_paused = False

                    init_pos = {
                        cid: (det.x, det.y)
                        for cid, det in latest_detections.items()
                        if not det.lost
                    }
                    car_ids = (
                        ["Car A"]
                        if cfg.participant_mode == "solo"
                        else (sorted(car_colors.keys()) or ["Car A", "Car B"])
                    )
                    engine.configure(cfg, sector_gates, shared_finish, track_mask)
                    engine.start_race(
                        time.perf_counter(),
                        car_ids,
                        init_pos,
                        armed=cfg.arm_on_start_line,
                    )
                    rec_fps = fps_ema if fps_ema >= 8.0 else cfg.target_fps
                    recorder.start(
                        participant_mode=cfg.participant_mode,
                        fps=rec_fps,
                        record_video=cfg.record_race,
                    )
                    if engine.race_state == "ARMED":
                        last_message = f"Race ARMED ({cfg.participant_mode}, {cfg.race_mode}) — waiting for Start/Finish crossing"
                    else:
                        last_message = f"Race started ({cfg.participant_mode}, {cfg.race_mode}, {cfg.win_condition})"

                elif action == "reset_race":
                    recorder.abort_or_close()
                    last_export_id = None
                    engine.reset()
                    tracker.reset_tracks()
                    if source_name == "synthetic" and synth is not None:
                        synth.set_participant_mode(cfg.participant_mode)
                        synth.park_behind_start(cfg.race_mode, shared_finish)
                    last_message = "Race reset (parked behind Start/Finish)"

                elif action == "save_profile":
                    pname = str(cmd.get("name", profile_name)).strip() or "default"
                    prof_obj = TrackProfile(
                        name=pname,
                        corners_src=corners_src,
                        homography=homography.tolist() if homography is not None else None,
                        sector_gates=sector_gates,
                        shared_finish_line=shared_finish,
                        car_colors=car_colors,
                        config=cfg,
                        centerline_waypoints=[[x, y] for x, y in vision.centerline_waypoints],
                        aruco_calibrated=vision.aruco_calibrated,
                    )
                    save_profile(PROFILES_DIR, prof_obj, bg_topdown, track_mask)
                    profile_name = prof_obj.name
                    last_message = f"Saved profile '{profile_name}'"

                elif action == "load_profile":
                    pname = str(cmd.get("name", "")).strip()
                    try:
                        prof_obj, bg_img, mask_img = load_profile(PROFILES_DIR, pname)
                        profile_name = prof_obj.name
                        corners_src = prof_obj.corners_src
                        homography = (
                            np.array(prof_obj.homography, dtype=np.float64)
                            if prof_obj.homography is not None
                            else None
                        )
                        sector_gates = prof_obj.sector_gates
                        shared_finish = prof_obj.shared_finish_line
                        car_colors = prof_obj.car_colors
                        cfg = prof_obj.config
                        bg_topdown = bg_img
                        track_mask = mask_img
                        tracker.update_config(cfg)
                        if bg_topdown is not None:
                            tracker.set_background(bg_topdown)
                        if track_mask is not None:
                            saved_cl = [(p[0], p[1]) for p in prof_obj.centerline_waypoints] if prof_obj.centerline_waypoints else None
                            vision.set_track_mask(track_mask, centerline_waypoints=saved_cl)
                        vision.aruco_calibrated = prof_obj.aruco_calibrated
                        corners_mode = (
                            "auto"
                            if prof_obj.aruco_calibrated
                            else ("manual" if homography is not None else "none")
                        )
                        mask_mode = "manual" if track_mask is not None else "none"
                        tracker.clear_car_colors()
                        for cid, cp in car_colors.items():
                            tracker.set_car_color(cid, cp)
                        tracker.reset_tracks()
                        engine.configure(cfg, sector_gates, shared_finish, track_mask)
                        engine.reset()
                        last_message = f"Loaded profile '{profile_name}'"
                    except Exception as exc:
                        last_message = f"Load profile failed: {exc}"

            if stop_event.is_set():
                break

            # 2. Grab frame
            now_t = time.perf_counter()
            dt = max(0.005, now_t - last_loop_t)
            last_loop_t = now_t

            if source_name == "synthetic":
                if synth is None:
                    _init_synthetic_defaults()
                assert synth is not None
                synth_dt = (
                    (1.0 / max(10.0, cfg.target_fps))
                    if engine.race_state in ("ARMED", "RACING")
                    else 0.0
                )
                raw_frame, _ = synth.step(dt=synth_dt, return_raw=True)
            elif cap is not None:
                is_file_src = source_name.startswith("upload:") or source_name.startswith("video:")
                if is_file_src and video_paused and latest_raw is not None:
                    raw_frame = latest_raw
                else:
                    ok_f, raw_frame = cap.read()
                    if not ok_f or raw_frame is None:
                        if is_file_src:
                            # End of uploaded video: pause on last frame cleanly
                            video_paused = True
                            if latest_raw is not None:
                                raw_frame = latest_raw
                            else:
                                time.sleep(0.02)
                                continue
                        else:
                            time.sleep(0.02)
                            continue
                    else:
                        if is_file_src:
                            video_frame = max(0, int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1)
                        if raw_frame.shape[1] != cfg.proc_width or raw_frame.shape[0] != cfg.proc_height:
                            raw_frame = cv2.resize(raw_frame, (cfg.proc_width, cfg.proc_height))
            else:
                time.sleep(0.03)
                continue

            latest_raw = raw_frame
            # Sync Shared Overhead Vision & Map Layer and emit read-only OverheadWorldState
            vision.cfg = cfg
            vision.homography = homography
            vision.track_mask = track_mask
            topdown, latest_detections, world_state = vision.step(
                raw_frame_bgr=raw_frame,
                timestamp_s=now_t,
                dt=dt,
                source=source_name,
            )
            latest_topdown = topdown
            latest_world_state_dict = world_state.to_dict()

            # 3. Referee Logic Layer consumes tracked detections
            prev_race_state = engine.race_state
            telemetry = engine.update(now_t, latest_detections)

            # 4. Render overlay & encode JPEG inside worker
            display_base = raw_frame if view_mode == "raw" else topdown
            annotated = _render_referee_overlay(
                frame_bgr=display_base,
                view_mode=view_mode,
                corners_src=corners_src,
                track_mask=track_mask,
                legal_mask=tracker.legal_mask,
                sector_gates=sector_gates,
                shared_finish=shared_finish,
                car_colors=car_colors,
                detections=latest_detections,
                telemetry=telemetry,
                engine=engine,
                cfg=cfg,
                centerline_waypoints=vision.centerline_waypoints,
                drive_overlay=drive_overlay,
            )
            need_raw_shm = bool(drive_overlay is not None and drive_overlay.get("recording_active", False))
            _write_jpeg_shm(annotated, raw_topdown_bgr=topdown if need_raw_shm else None)

            # Isolated low-priority recording & race-end export
            if recorder.active:
                ov_for_rec = (
                    annotated
                    if view_mode == "topdown"
                    else _render_referee_overlay(
                        frame_bgr=topdown,
                        view_mode="topdown",
                        corners_src=corners_src,
                        track_mask=track_mask,
                        legal_mask=tracker.legal_mask,
                        sector_gates=sector_gates,
                        shared_finish=shared_finish,
                        car_colors=car_colors,
                        detections=latest_detections,
                        telemetry=telemetry,
                        engine=engine,
                        cfg=cfg,
                        centerline_waypoints=vision.centerline_waypoints,
                    )
                )
                recorder.enqueue_frames(raw_frame, ov_for_rec)

                if prev_race_state == "RACING" and engine.race_state == "FINISHED":
                    summary_payload = {
                        "source": source_name,
                        "participant_mode": cfg.participant_mode,
                        "race_mode": cfg.race_mode,
                        "win_condition": cfg.win_condition,
                        "race_elapsed_s": round(engine.race_elapsed_s, 3),
                        "winner": engine.winner,
                        "win_gap_s": engine.win_gap_s,
                        "win_reason": engine.win_reason,
                        "cars": {cid: tel.to_dict() for cid, tel in telemetry.items()},
                    }
                    exported = recorder.finalize(summary_payload)
                    if exported is not None:
                        last_export_dir = str(exported)
                        last_export_id = exported.name
                        last_message = f"Race finished! Exported '{last_export_id}'"
                    if source_name == "synthetic" and synth is not None:
                        synth.park_behind_start(cfg.race_mode, shared_finish)

            proc_ms = (time.perf_counter() - loop_t0) * 1000.0
            inst_fps = 1.0 / max(1e-4, dt)
            fps_ema = inst_fps if fps_ema == 0.0 else (0.85 * fps_ema + 0.15 * inst_fps)
            _push_status(proc_ms)

            # 5. Pace to target_fps (20-25 FPS CPU budget)
            target_dt = 1.0 / max(5.0, float(cfg.target_fps))
            sleep_s = target_dt - (time.perf_counter() - loop_t0)
            if sleep_s > 0.001:
                time.sleep(sleep_s)
    finally:
        try:
            recorder.abort_or_close()
        except Exception:
            pass
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        try:
            shm.close()
        except Exception:
            pass


class RefereeProcessManager:
    """Lazy-started parent-side controller for the isolated Overhead Referee process."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ctx = mp.get_context("spawn")
        self._proc: Optional[Any] = None
        self._cmd_queue: Optional[Any] = None
        self._status_queue: Optional[Any] = None
        self._shm: Optional[shared_memory.SharedMemory] = None
        self._shm_lock: Optional[Any] = None
        self._stop_event: Optional[Any] = None
        self._last_status: dict[str, Any] = RefereeSnapshot(running=False).to_dict()
        self._last_world_state: Optional[dict[str, Any]] = None
        self._atexit_registered = False

    def is_running(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.is_alive()

    def ensure_started(self) -> None:
        with self._lock:
            if self._proc is not None and self._proc.is_alive():
                return

            self._cleanup_locked()
            self._cmd_queue = self._ctx.Queue(maxsize=32)
            self._status_queue = self._ctx.Queue(maxsize=2)
            self._shm_lock = self._ctx.Lock()
            self._stop_event = self._ctx.Event()
            self._shm = shared_memory.SharedMemory(create=True, size=SHM_FRAME_BYTES)
            # Zero header
            self._shm.buf[:SHM_HEADER_SIZE] = struct.pack(SHM_HEADER_FMT, 0, 0, 0)

            self._proc = self._ctx.Process(
                target=referee_process_main,
                args=(
                    self._cmd_queue,
                    self._status_queue,
                    self._shm.name,
                    SHM_FRAME_BYTES,
                    self._shm_lock,
                    self._stop_event,
                ),
                daemon=True,
                name="OverheadRefereeWorker",
            )
            self._proc.start()

            if not self._atexit_registered:
                atexit.register(self.shutdown)
                self._atexit_registered = True

    def send_command(self, cmd: dict[str, Any], auto_start: bool = True) -> bool:
        if auto_start and not self.is_running():
            self.ensure_started()
        with self._lock:
            if self._cmd_queue is None or self._proc is None or not self._proc.is_alive():
                return False
            try:
                self._cmd_queue.put_nowait(cmd)
                return True
            except queue.Full:
                return False

    def _drain_status_locked(self) -> None:
        if self._status_queue is not None:
            try:
                while True:
                    payload = self._status_queue.get_nowait()
                    if "world_state" in payload:
                        self._last_world_state = payload.pop("world_state")
                    self._last_status = payload
            except queue.Empty:
                pass

    def get_status(self) -> dict[str, Any]:
        """Lightweight status snapshot (excludes full 200-pt centerline payload)."""
        with self._lock:
            self._drain_status_locked()
            running = self._proc is not None and self._proc.is_alive()
            status = dict(self._last_status)
            status["running"] = running
            status["profiles"] = list_profiles(PROFILES_DIR)
            status["videos"] = list_overhead_videos()
            return status

    def get_world_state(self) -> Optional[dict[str, Any]]:
        """Non-blocking read of the latest serialized OverheadWorldState."""
        with self._lock:
            self._drain_status_locked()
            return self._last_world_state

    def get_latest_jpegs(self) -> tuple[int, Optional[bytes], Optional[bytes]]:
        """Tear-free read of (seq_id, overlay_jpeg, optional_raw_topdown_jpeg) from SharedMemory."""
        with self._lock:
            if self._shm is None or self._shm_lock is None:
                return 0, None, None
            if self._proc is None or not self._proc.is_alive():
                return 0, None, None
            with self._shm_lock:
                seq_id, ov_len, raw_len = struct.unpack(
                    SHM_HEADER_FMT, bytes(self._shm.buf[:SHM_HEADER_SIZE])
                )
                if ov_len <= 0 or ov_len + SHM_HEADER_SIZE > SHM_FRAME_BYTES:
                    return seq_id, None, None
                p_end = SHM_HEADER_SIZE + ov_len
                ov_data = bytes(self._shm.buf[SHM_HEADER_SIZE:p_end])
                raw_data: Optional[bytes] = None
                if raw_len > 0 and p_end + raw_len <= SHM_FRAME_BYTES:
                    raw_data = bytes(self._shm.buf[p_end : p_end + raw_len])
            return seq_id, ov_data, raw_data

    def get_latest_jpeg(self) -> tuple[int, Optional[bytes]]:
        """Tear-free read of the latest overlay JPEG frame from SharedMemory."""
        seq_id, ov_data, _ = self.get_latest_jpegs()
        return seq_id, ov_data

    def _cleanup_locked(self) -> None:
        if self._stop_event is not None:
            try:
                self._stop_event.set()
            except Exception:
                pass
        if self._cmd_queue is not None:
            try:
                self._cmd_queue.put_nowait({"action": "shutdown"})
            except Exception:
                pass
        if self._proc is not None:
            try:
                self._proc.join(timeout=2.0)
                if self._proc.is_alive():
                    self._proc.terminate()
                    self._proc.join(timeout=1.0)
            except Exception:
                pass
            self._proc = None

        if self._shm is not None:
            try:
                self._shm.close()
            except Exception:
                pass
            try:
                self._shm.unlink()
            except Exception:
                pass
            self._shm = None

        self._cmd_queue = None
        self._status_queue = None
        self._shm_lock = None
        self._stop_event = None
        self._last_status = RefereeSnapshot(running=False).to_dict()
        self._last_world_state = None

    def shutdown(self) -> None:
        with self._lock:
            self._cleanup_locked()

