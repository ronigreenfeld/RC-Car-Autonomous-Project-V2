"""Closed-loop FPV simulation runner with unified Picture-in-Picture UI.

Connects TrackEnvironment + RCVehicle (src/simulator.py) directly to
LaneController (src/vision_core.py), renders a single 1280x720 Picture-in-Picture
canvas (FPV view + Global Mini-map), and records raw.mp4, overlay.mp4, and
telemetry.csv.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import time

import cv2
import numpy as np

from src.simulator import LabTrackEnvironment, RCVehicle, TrackEnvironment, WhiteLabTrackEnvironment
from src.vision_core import LaneController


def compose_pip_canvas(
    fpv_overlay: np.ndarray,
    mini_map: np.ndarray,
    laps: int,
    sim_time_s: float,
    on_track: bool,
    off_track_events: int = 0,
) -> np.ndarray:
    """Compose a unified 1280x720 Picture-in-Picture frame (FPV + Mini-map)."""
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
        0.58,
        status_color,
        2,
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

    if track == "lab":
        env: TrackEnvironment = LabTrackEnvironment()
    elif track == "white":
        env = WhiteLabTrackEnvironment()
    else:
        env = TrackEnvironment()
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

    with open(out_path / "telemetry.csv", "w", newline="", encoding="utf-8") as f:
        csv_writer = csv.writer(f)
        csv_writer.writerow(["time", "frame", "wheel", "speed"])

        for step in range(total_steps):
            fpv_frame = env.render_fpv(car.x, car.y, car.theta)
            res = controller.process_frame(fpv_frame, dt=dt, draw_overlay=True)

            car.update(res.wheel, res.speed, dt)
            on_track, laps = env.check_state(car.x, car.y)
            if not on_track:
                off_track_frames += 1

            mini_map = env.render_global_map(car.x, car.y, car.theta, size=260)
            pip_canvas = compose_pip_canvas(
                fpv_overlay=res.overlay_frame,
                mini_map=mini_map,
                laps=laps,
                sim_time_s=step * dt,
                on_track=on_track,
                off_track_events=env.off_track_events,
            )

            raw_writer.write(fpv_frame)
            overlay_writer.write(pip_canvas)
            csv_writer.writerow([
                f"{step * dt:.4f}",
                step,
                f"{res.wheel:.2f}",
                f"{res.speed:.2f}",
            ])
            proc_times.append(res.processing_ms)

            if gui:
                win_name = "Autonomous RC Simulator (PiP)"
                cv2.imshow(win_name, pip_canvas)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), ord("/"), 27):
                    break
                if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                    break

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
    parser = argparse.ArgumentParser(description="Run 60s closed-loop FPV simulation.")
    parser.add_argument("--duration", type=float, default=60.0, help="Simulation seconds.")
    parser.add_argument("--headless", action="store_true", help="Run without cv2.imshow.")
    parser.add_argument("--out", type=str, default="runs/sim_run", help="Output folder.")
    parser.add_argument(
        "--track",
        type=str,
        choices=["lab", "original", "white"],
        default="lab",
        help="Track layout: 'lab' (dark mat), 'original', or 'white' (Track 3 white/black).",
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
