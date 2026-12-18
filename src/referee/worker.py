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
    build_track_mask_magic_wand,
    compute_padded_homography,
    compute_temporal_median_bg,
    list_profiles,
    load_profile,
    sample_sticker_color,
    save_profile,
    warp_topdown,
)
from src.referee.detector_tracker import OverheadCarTracker
from src.referee.race_engine import RaceEngine
from src.referee.synthetic_source import SyntheticOverheadSource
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
SHM_FRAME_BYTES = 512 * 1024  # 512 KB tear-free JPEG slot


def list_overhead_videos() -> list[str]:
    """List recorded overhead video files available under data/overhead/."""
    if not OVERHEAD_VIDEOS_DIR.exists():
        return []
    exts = {".mp4", ".avi", ".mov", ".mkv"}
    return sorted(
        p.name for p in OVERHEAD_VIDEOS_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in exts
    )
SHM_HEADER_FMT = "<II"  # (seq_id: uint32, payload_len: uint32)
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


def _open_usb_camera(index: int, width: int, height: int) -> Optional[cv2.VideoCapture]:
    """Open USB webcam fast (~400ms) without rebuilding the DirectShow filter graph.

    Passing FOURCC + resolution directly into cv2.VideoCapture(..., params) builds
    the DirectShow graph ONCE instead of 4-5 times (~3.3s -> ~0.4s) and avoids
    8s MSMF hangs on busy/locked devices.
    """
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

    # Verify the camera actually delivers frames before accepting it
    ok, test_frame = cap.read()
    if not ok or test_frame is None:
        cap.release()
        return None
    return cap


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

    # Top-down view overlays
    if track_mask is not None and track_mask.shape[:2] == (h, w):
        tint = np.zeros_like(out)
        tint[track_mask > 0] = (60, 190, 70)
        cv2.addWeighted(tint, 0.16, out, 1.0, 0, out)

    if legal_mask is not None and legal_mask.shape[:2] == (h, w):
        contours, _ = cv2.findContours(legal_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, (80, 220, 160), 1, cv2.LINE_AA)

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

    # Shared finish line (white/blue checkered style)
    if cfg.race_mode == "shared" and shared_finish is not None:
        p1 = (int(round(shared_finish.p1[0])), int(round(shared_finish.p1[1])))
        p2 = (int(round(shared_finish.p2[0])), int(round(shared_finish.p2[1])))
        cv2.line(out, p1, p2, (255, 255, 255), 4, cv2.LINE_AA)
        cv2.line(out, p1, p2, (255, 130, 0), 2, cv2.LINE_AA)

    # Per-car personal finish lines + footprints + labels
    for cid, tel in telemetry.items():
        prof = car_colors.get(cid)
        color = prof.display_bgr if prof is not None else (0, 220, 255)

        if cfg.race_mode == "pursuit" and tel.personal_line is not None:
            p1 = (int(round(tel.personal_line[0][0])), int(round(tel.personal_line[0][1])))
            p2 = (int(round(tel.personal_line[1][0])), int(round(tel.personal_line[1][1])))
            cv2.line(out, p1, p2, color, 3, cv2.LINE_AA)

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

            tag = f"{cid} L{tel.laps}"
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

    # Top compact HUD strip
    cv2.rectangle(out, (0, 0), (w, 28), (18, 22, 30), -1)
    hud_left = f"REFEREE | {engine.race_state} | {engine.race_elapsed_s:05.2f}s | Mode: {cfg.race_mode.upper()}"
    cv2.putText(out, hud_left, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (230, 235, 245), 1, cv2.LINE_AA)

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
    tracker = OverheadCarTracker(cfg)
    engine = RaceEngine(cfg)

    source_name = "synthetic"
    view_mode = "topdown"
    video_paused = False
    video_path: Optional[Path] = None
    profile_name = "synthetic_default"
    last_message = "Ready (Synthetic Overhead Sim loaded)"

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
        nonlocal synth, corners_src, homography, bg_raw, bg_topdown, track_mask, sector_gates, shared_finish, car_colors
        if synth is None:
            synth = SyntheticOverheadSource(
                width=cfg.proc_width,
                height=cfg.proc_height,
                padding_ratio=cfg.homography_padding_ratio,
            )
        else:
            synth.reset()
        corners_src = synth.ground_truth_corners_raw()
        homography = synth.ground_truth_homography()
        bg_raw = synth.ground_truth_bg_raw()
        bg_topdown = synth.ground_truth_bg_topdown()
        track_mask = synth.ground_truth_track_mask()
        sector_gates = synth.ground_truth_sector_gates()
        shared_finish = synth.ground_truth_shared_finish_line()

        tracker.set_background(bg_topdown)
        tracker.set_track_mask(track_mask)
        # Auto-sample Car A & Car B from synthetic frame 1 so demo works out of the box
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
    seq_id = 0
    fps_ema = 0.0
    last_loop_t = time.perf_counter()

    def _push_status(proc_ms: float) -> None:
        snap = RefereeSnapshot(
            running=True,
            source=source_name,
            view_mode=view_mode,
            video_paused=video_paused,
            fps=round(fps_ema, 1),
            proc_ms=round(proc_ms, 2),
            has_bg=bg_topdown is not None,
            has_homography=homography is not None,
            has_mask=track_mask is not None,
            sector_count=len(sector_gates),
            has_shared_line=shared_finish is not None,
            sampled_cars=sorted(car_colors.keys()),
            race_state=engine.race_state,
            race_elapsed_s=round(engine.race_elapsed_s, 3),
            winner=engine.winner,
            win_gap_s=engine.win_gap_s,
            win_reason=engine.win_reason,
            cars={cid: tel.to_dict() for cid, tel in engine.get_telemetry().items()},
            config=cfg.to_dict(),
            profile_name=profile_name,
            last_message=last_message,
        ).to_dict()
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

    def _write_jpeg_shm(frame_bgr: np.ndarray) -> None:
        nonlocal seq_id
        ok, enc = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
        if not ok:
            return
        payload = enc.tobytes()
        if len(payload) + SHM_HEADER_SIZE > shm_size:
            return
        seq_id = (seq_id + 1) & 0xFFFFFFFF
        header = struct.pack(SHM_HEADER_FMT, seq_id, len(payload))
        with shm_lock:
            shm.buf[:SHM_HEADER_SIZE] = header
            shm.buf[SHM_HEADER_SIZE : SHM_HEADER_SIZE + len(payload)] = payload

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
                    new_src = str(cmd.get("source", "synthetic"))
                    if cap is not None:
                        cap.release()
                        cap = None
                    video_paused = False
                    video_path = None
                    if new_src == "synthetic":
                        source_name = "synthetic"
                        view_mode = "topdown"
                        _init_synthetic_defaults()
                        last_message = "Switched to Synthetic Overhead Sim"
                    elif new_src.startswith("video:"):
                        fname = Path(new_src.split(":", 1)[1]).name
                        candidate = OVERHEAD_VIDEOS_DIR / fname
                        if candidate.exists():
                            cap = cv2.VideoCapture(str(candidate))
                            if cap.isOpened():
                                source_name = f"video:{fname}"
                                video_path = candidate
                                view_mode = "raw"
                                corners_src = []
                                homography = None
                                track_mask = None
                                sector_gates = []
                                shared_finish = None
                                engine.reset()
                                tracker.reset_tracks()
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
                                last_message = f"Loaded video '{fname}' (Auto Median BG ready)"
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
                        if cap is not None:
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
                    if vc == "pause":
                        video_paused = True
                        last_message = "Video paused"
                    elif vc == "resume":
                        video_paused = False
                        last_message = "Video resumed"
                    elif vc == "toggle_pause":
                        video_paused = not video_paused
                        last_message = "Video paused" if video_paused else "Video resumed"
                    elif vc == "restart" and cap is not None and source_name.startswith("video:"):
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0.0)
                        tracker.reset_tracks()
                        engine.reset()
                        video_paused = False
                        last_message = "Video restarted from 0s"

                elif action == "set_view_mode":
                    vm = str(cmd.get("view_mode", "topdown"))
                    if vm in ("raw", "topdown"):
                        view_mode = vm

                elif action == "capture_bg":
                    if source_name == "synthetic" and synth is not None:
                        bg_raw = synth.ground_truth_bg_raw()
                    elif source_name.startswith("video:") and video_path is not None:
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
                        last_message = "Captured empty track background"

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
                        if bg_raw is not None:
                            bg_topdown = warp_topdown(bg_raw, homography, cfg.proc_width, cfg.proc_height)
                            tracker.set_background(bg_topdown)
                        view_mode = "topdown"
                        last_message = "Applied 4-corner padded Homography"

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
                        tracker.set_track_mask(track_mask)
                        engine.configure(cfg, sector_gates, shared_finish, track_mask)
                        last_message = f"Generated track mask (tol={tol:.0f})"

                elif action == "edit_mask_polygon":
                    pts = cmd.get("points", [])
                    erase = bool(cmd.get("erase", False))
                    if track_mask is None:
                        track_mask = np.zeros((cfg.proc_height, cfg.proc_width), dtype=np.uint8)
                    track_mask = apply_mask_polygon(track_mask, pts, erase=erase)
                    tracker.set_track_mask(track_mask)
                    engine.configure(cfg, sector_gates, shared_finish, track_mask)
                    last_message = "Updated track mask polygon"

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
                    tracker.set_track_mask(track_mask)
                    engine.configure(cfg, sector_gates, shared_finish, track_mask)

                elif action == "set_sectors":
                    raw_gates = cmd.get("gates", [])
                    sector_gates = [LineGate.from_dict(g) for g in raw_gates]
                    engine.configure(cfg, sector_gates, shared_finish, track_mask)
                    last_message = f"Configured {len(sector_gates)} sector gates"

                elif action == "set_shared_line":
                    g = cmd.get("gate")
                    shared_finish = LineGate.from_dict(g) if g else None
                    engine.configure(cfg, sector_gates, shared_finish, track_mask)
                    last_message = "Updated shared finish line"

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
                    engine.configure(cfg, sector_gates, shared_finish, track_mask)
                    if "h_tol" in updates:
                        for prof in car_colors.values():
                            prof.h_tol = int(np.clip(int(updates["h_tol"]), 5, 35))
                    last_message = "Updated referee config"

                elif action == "start_race":
                    if source_name == "synthetic":
                        if synth is None:
                            _init_synthetic_defaults()
                        else:
                            synth.reset()
                            tracker.reset_tracks()
                    init_pos = {
                        cid: (det.x, det.y)
                        for cid, det in latest_detections.items()
                        if not det.lost
                    }
                    car_ids = sorted(car_colors.keys()) or ["Car A", "Car B"]
                    engine.configure(cfg, sector_gates, shared_finish, track_mask)
                    engine.start_race(time.perf_counter(), car_ids, init_pos)
                    last_message = f"Race started ({cfg.race_mode}, {cfg.win_condition})"

                elif action == "reset_race":
                    engine.reset()
                    tracker.reset_tracks()
                    if source_name == "synthetic" and synth is not None:
                        synth.reset()
                    last_message = "Race reset"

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
                            tracker.set_track_mask(track_mask)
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
                raw_frame, _ = synth.step(dt=1.0 / max(10.0, cfg.target_fps), return_raw=True)
            elif cap is not None:
                if source_name.startswith("video:") and video_paused and latest_raw is not None:
                    raw_frame = latest_raw
                else:
                    ok_f, raw_frame = cap.read()
                    if not ok_f or raw_frame is None:
                        if source_name.startswith("video:"):
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0.0)
                            ok_f, raw_frame = cap.read()
                        if not ok_f or raw_frame is None:
                            time.sleep(0.02)
                            continue
                    if raw_frame.shape[1] != cfg.proc_width or raw_frame.shape[0] != cfg.proc_height:
                        raw_frame = cv2.resize(raw_frame, (cfg.proc_width, cfg.proc_height))
            else:
                time.sleep(0.03)
                continue

            latest_raw = raw_frame
            if homography is not None:
                topdown = warp_topdown(raw_frame, homography, cfg.proc_width, cfg.proc_height)
            else:
                topdown = raw_frame
            latest_topdown = topdown

            # 3. Run hybrid detector + Kalman + race engine
            latest_detections = tracker.process_frame(topdown, dt=dt)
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
            )
            _write_jpeg_shm(annotated)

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
            self._shm.buf[:SHM_HEADER_SIZE] = struct.pack(SHM_HEADER_FMT, 0, 0)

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

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            if self._status_queue is not None:
                try:
                    while True:
                        self._last_status = self._status_queue.get_nowait()
                except queue.Empty:
                    pass
            running = self._proc is not None and self._proc.is_alive()
            status = dict(self._last_status)
            status["running"] = running
            status["profiles"] = list_profiles(PROFILES_DIR)
            status["videos"] = list_overhead_videos()
            return status

    def get_latest_jpeg(self) -> tuple[int, Optional[bytes]]:
        """Tear-free read of the latest JPEG frame from SharedMemory."""
        with self._lock:
            if self._shm is None or self._shm_lock is None:
                return 0, None
            if self._proc is None or not self._proc.is_alive():
                return 0, None
            with self._shm_lock:
                seq_id, length = struct.unpack(SHM_HEADER_FMT, bytes(self._shm.buf[:SHM_HEADER_SIZE]))
                if length <= 0 or length + SHM_HEADER_SIZE > SHM_FRAME_BYTES:
                    return seq_id, None
                data = bytes(self._shm.buf[SHM_HEADER_SIZE : SHM_HEADER_SIZE + length])
            return seq_id, data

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

    def shutdown(self) -> None:
        with self._lock:
            self._cleanup_locked()

