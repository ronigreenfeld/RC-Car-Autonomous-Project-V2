"""Closed-loop autonomous FPV simulator runner.

Drives RCVehicle around a selected TrackEnvironment using LaneController,
renders a 1280x720 Picture-in-Picture (FPV + Mini-map) window, and saves
raw.mp4, overlay.mp4, and telemetry.csv.

Interactive GUI controls:
  SPACE       Pause / Resume simulation
  N           Step 1 frame forward while paused (frame-by-frame debug)
  1 / 2 / 3   Switch track live: 1=Lab Mat, 2=Original, 3=Track 3 (White/Black)
  R           Reset vehicle to start/finish line on current track
  Q / ESC     Clean exit
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import time
from typing import Optional

import cv2
import numpy as np

from src.simulator import LabTrackEnvironment, RCVehicle, TrackEnvironment, WhiteLabTrackEnvironment
from src.vision_core import LaneController


def _build_track(track: str) -> tuple[TrackEnvironment, str]:
    """Instantiate the requested track environment and human-readable label."""
    if track == "lab":
        return LabTrackEnvironment(), "1: Lab Mat"
    if track == "white":
        return WhiteLabTrackEnvironment(), "3: Track 3 (White/Black)"
    return TrackEnvironment(), "2: Original"


def compose_pip_canvas(
    fpv_overlay: np.ndarray,
    mini_map: np.ndarray,
    laps: int,
    sim_time_s: float,
    on_track: bool,
    off_track_events: int = 0,
    track_label: str = "",
    paused: bool = False,
    score_60s: Optional[str] = None,
    show_controls: bool = True,
) -> np.ndarray:
    """Compose a unified 1280x720 Picture-in-Picture frame (FPV + Mini-map + HUD)."""
    canvas = cv2.resize(fpv_overlay, (1280, 720), interpolation=cv2.INTER_LINEAR)

    mh, mw = mini_map.shape[:2]
    pad = 18
    x0 = 1280 - mw - pad
    y0 = pad

    # Crisp dark border around mini-map
    cv2.rectangle(canvas, (x0 - 3, y0 - 3), (x0 + mw + 3, y0 + mh + 3), (255, 255, 255), 2)
    canvas[y0:y0 + mh, x0:x0 + mw] = mini_map

    # Status pill below mini-map
    status_color = (0, 230, 120) if on_track else (0, 80, 255)
    cv2.rectangle(canvas, (x0 - 3, y0 + mh + 8), (x0 + mw + 3, y0 + mh + 44), (20, 20, 20), -1)
    cv2.putText(
        canvas,
        f"LAPS: {laps} | OFF: {off_track_events} | {sim_time_s:4.1f}s",
        (x0 + 8, y0 + mh + 33),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        status_color,
        2,
        cv2.LINE_AA,
    )

    if track_label:
        cv2.rectangle(canvas, (x0 - 3, y0 + mh + 48), (x0 + mw + 3, y0 + mh + 76), (20, 20, 20), -1)
        cv2.putText(
            canvas,
            f"TRACK {track_label}",
            (x0 + 8, y0 + mh + 68),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (210, 220, 235),
            1,
            cv2.LINE_AA,
        )

    # 60s milestone banner (persists while simulation continues past 60s in GUI mode)
    if score_60s is not None:
        cv2.rectangle(canvas, (18, 52), (560, 92), (18, 55, 28), -1)
        cv2.rectangle(canvas, (18, 52), (560, 92), (0, 230, 120), 2)
        cv2.putText(
            canvas,
            score_60s,
            (30, 79),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.66,
            (120, 255, 170),
            2,
            cv2.LINE_AA,
        )

    # Pause banner
    if paused:
        cv2.rectangle(canvas, (350, 18), (930, 62), (25, 25, 35), -1)
        cv2.rectangle(canvas, (350, 18), (930, 62), (0, 200, 255), 2)
        cv2.putText(
            canvas,
            "PAUSED  |  [SPACE] Resume  |  [N] Step 1 Frame",
            (370, 47),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (0, 220, 255),
            2,
            cv2.LINE_AA,
        )

    # Subtle bottom hotkey legend
    if show_controls:
        cv2.rectangle(canvas, (0, 686), (1280, 720), (16, 18, 24), -1)
        cv2.putText(
            canvas,
            "[SPACE] Pause   |   [N] Step Frame   |   [1] Lab   [2] Original   [3] White   |   [R] Reset   |   [Q/ESC] Quit",
            (22, 709),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (185, 198, 215),
            1,
            cv2.LINE_AA,
        )
    return canvas


def run_simulation(
    duration_s: float = 60.0,
    dt: float = 0.033,
    gui: bool = True,
    output_dir: str = "runs/sim_run",
    track: str = "lab",
) -> dict[str, float | int]:
    """Run closed-loop autonomous driving in the FPV simulator."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    current_track = track
    env, track_label = _build_track(current_track)
    sx, sy, stheta = env.spawn_pose()
    car = RCVehicle(x=sx, y=sy, theta=stheta, v=0.0)
    controller = LaneController()

    fps = 1.0 / dt
    total_steps = int(round(duration_s / dt))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    raw_writer = cv2.VideoWriter(
        str(out_path / "raw.mp4"), fourcc, fps, (env.fpv_width, env.fpv_height)
    )
    overlay_writer = cv2.VideoWriter(
        str(out_path / "overlay.mp4"), fourcc, fps, (1280, 720)
    )

    off_track_frames = 0
    proc_times: list[float] = []
    wall_start = time.perf_counter()

    step = 0
    paused = False
    step_once = False
    score_60s: Optional[str] = None
    last_canvas: Optional[np.ndarray] = None
    win_name = "Autonomous RC Simulator (PiP)"

    def reset_run(new_track: str) -> None:
        nonlocal current_track, env, track_label, car, step, off_track_frames, score_60s, wall_start
        current_track = new_track
        env, track_label = _build_track(current_track)
        rx, ry, rtheta = env.spawn_pose()
        car = RCVehicle(x=rx, y=ry, theta=rtheta, v=0.0)
        controller.reset()
        step = 0
        off_track_frames = 0
        score_60s = None
        proc_times.clear()
        wall_start = time.perf_counter()

    try:
        with open(out_path / "telemetry.csv", "w", newline="", encoding="utf-8") as f:
            csv_writer = csv.writer(f)
            csv_writer.writerow(["time", "frame", "wheel", "speed"])

            while True:
                if not gui and step >= total_steps:
                    break

                did_step = False
                if not paused or step_once:
                    step_once = False
                    did_step = True
                    fpv_frame = env.render_fpv(car.x, car.y, car.theta)
                    res = controller.process_frame(fpv_frame, dt=dt, draw_overlay=True)

                    car.update(res.wheel, res.speed, dt)
                    on_track, laps = env.check_state(car.x, car.y)
                    if not on_track:
                        off_track_frames += 1

                    sim_time_s = step * dt
                    if gui and score_60s is None and sim_time_s >= duration_s:
                        score_60s = (
                            f"{duration_s:g}s MARK: {laps} LAPS | {env.off_track_events} OFF "
                            f"(Continuing...)"
                        )

                    mini_map = env.render_global_map(car.x, car.y, car.theta, size=260)
                    last_canvas = compose_pip_canvas(
                        fpv_overlay=res.overlay_frame,
                        mini_map=mini_map,
                        laps=laps,
                        sim_time_s=sim_time_s,
                        on_track=on_track,
                        off_track_events=env.off_track_events,
                        track_label=track_label,
                        paused=False,
                        score_60s=score_60s,
                        show_controls=gui,
                    )

                    raw_writer.write(fpv_frame)
                    overlay_writer.write(last_canvas)
                    csv_writer.writerow([
                        f"{sim_time_s:.4f}",
                        step,
                        f"{res.wheel:.2f}",
                        f"{res.speed:.2f}",
                    ])
                    proc_times.append(res.processing_ms)
                    step += 1

                if gui:
                    if last_canvas is not None:
                        if paused:
                            display = last_canvas.copy()
                            cv2.rectangle(display, (350, 18), (930, 62), (25, 25, 35), -1)
                            cv2.rectangle(display, (350, 18), (930, 62), (0, 200, 255), 2)
                            cv2.putText(
                                display,
                                "PAUSED  |  [SPACE] Resume  |  [N] Step 1 Frame",
                                (370, 47),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.62,
                                (0, 220, 255),
                                2,
                                cv2.LINE_AA,
                            )
                            cv2.imshow(win_name, display)
                        elif did_step:
                            cv2.imshow(win_name, last_canvas)
                    key = cv2.waitKey(25 if paused else 1) & 0xFF
                    if key in (ord("q"), ord("Q"), ord("/"), 27):
                        break
                    if key == ord(" "):
                        paused = not paused
                    elif key in (ord("n"), ord("N")) and paused:
                        step_once = True
                    elif key in (ord("r"), ord("R")):
                        reset_run(current_track)
                        paused = False
                    elif key == ord("1"):
                        reset_run("lab")
                        paused = False
                    elif key == ord("2"):
                        reset_run("original")
                        paused = False
                    elif key == ord("3"):
                        reset_run("white")
                        paused = False
                    if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                        break
    finally:
        raw_writer.release()
        overlay_writer.release()
        if gui:
            cv2.destroyAllWindows()

    wall_elapsed = time.perf_counter() - wall_start
    avg_proc_ms = sum(proc_times) / max(1, len(proc_times))
    sim_fps = len(proc_times) / max(1e-6, wall_elapsed)

    summary = {
        "laps": env.laps,
        "frames": len(proc_times),
        "off_track_events": env.off_track_events,
        "off_track_frames": off_track_frames,
        "avg_vision_ms": avg_proc_ms,
        "avg_loop_fps": sim_fps,
    }
    print(
        f"[SIM {duration_s:g}s] Laps: {summary['laps']} | Frames: {summary['frames']} | "
        f"Off-track Events: {env.off_track_events} (Frames: {off_track_frames}) | "
        f"Avg Vision: {avg_proc_ms:.2f} ms | Avg Loop FPS: {sim_fps:.1f} | Output: {out_path}"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run closed-loop FPV simulation.")
    parser.add_argument(
        "--duration",
        type=float,
        default=60.0,
        help="Benchmark milestone in seconds (stops here in --headless; marks and continues in GUI).",
    )
    parser.add_argument("--headless", action="store_true", help="Run without cv2.imshow.")
    parser.add_argument("--out", type=str, default="runs/sim_run", help="Output folder.")
    parser.add_argument(
        "--track",
        type=str,
        choices=["lab", "original", "white"],
        default="lab",
        help="Initial track layout: 'lab', 'original', or 'white' (Track 3).",
    )
    args = parser.parse_args()

    run_simulation(
        duration_s=args.duration,
        gui=not args.headless,
        output_dir=args.out,
        track=args.track,
    )


if __name__ == "__main__":
    main()
