"""Batch/single runner for recorded FPV videos.

Reads .mp4 video(s) from data/, runs LaneController frame-by-frame,
writes overlay.mp4 at the original FPS and resolution, and exports
telemetry.csv with <time, frame, wheel, speed>.
"""

from __future__ import annotations

import argparse
import csv
import glob
import math
import os
from pathlib import Path
import shutil

import cv2

from src.vision_core import LaneController, VisionConfig


def process_video(
    video_path: str,
    output_root: str = "runs",
    use_live_ipm: bool = True,
    run_name: str | None = None,
) -> None:
    """Process one MP4 video and save raw, overlay, and CSV outputs."""
    src_path = Path(video_path)
    if not src_path.exists():
        raise FileNotFoundError(f"Video not found: {src_path}")

    out_stem = run_name if run_name else src_path.stem
    run_dir = Path(output_root) / out_stem
    run_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to open video: {src_path}")

    writer: cv2.VideoWriter | None = None
    proc_times: list[float] = []
    lost_frames = 0
    frame_idx = 0

    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width <= 0 or height <= 0:
            raise RuntimeError(f"Invalid video dimensions ({width}x{height}) for {src_path}")
        raw_fps = cap.get(cv2.CAP_PROP_FPS)
        fps = float(raw_fps) if (raw_fps and math.isfinite(raw_fps) and 1.0 < raw_fps <= 240.0) else 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        dt = 1.0 / fps

        raw_out = run_dir / "raw.mp4"
        if not raw_out.exists() or src_path.resolve() != raw_out.resolve():
            shutil.copy2(src_path, raw_out)

        overlay_out = run_dir / "overlay.mp4"
        csv_out = run_dir / "telemetry.csv"

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(overlay_out), fourcc, fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError(f"Failed to create VideoWriter for {overlay_out}")

        cfg = VisionConfig.for_live_camera() if use_live_ipm else VisionConfig()
        controller = LaneController(cfg)

        with open(csv_out, "w", newline="", encoding="utf-8") as f:
            csv_writer = csv.writer(f)
            csv_writer.writerow(["time", "frame", "wheel", "speed"])

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                res = controller.process_frame(frame, dt=dt, draw_overlay=True)
                writer.write(res.overlay_frame)

                timestamp = frame_idx * dt
                csv_writer.writerow([
                    f"{timestamp:.4f}",
                    frame_idx,
                    f"{res.wheel:.2f}",
                    f"{res.speed:.2f}",
                ])

                proc_times.append(res.processing_ms)
                if res.track_lost:
                    lost_frames += 1
                frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    avg_ms = sum(proc_times) / max(1, len(proc_times))
    max_ms = max(proc_times) if proc_times else 0.0
    budget_ms = 1000.0 / fps

    print(
        f"[{src_path.name}] frames={frame_idx}/{total_frames}, fps={fps:.2f} "
        f"(budget={budget_ms:.1f}ms) | avg={avg_ms:.2f}ms, max={max_ms:.2f}ms | "
        f"track_lost={lost_frames}/{frame_idx} | out={run_dir}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FPV vision pipeline on video(s).")
    parser.add_argument(
        "--video",
        type=str,
        default=None,
        help="Path to a single MP4 video. If omitted, processes all data/*.mp4.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="runs",
        help="Root directory for run outputs.",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Optional output subfolder name (only used with --video).",
    )
    parser.add_argument(
        "--sim-ipm",
        action="store_true",
        help="Use default simulator IPM profile instead of calibrated live-camera IPM.",
    )
    args = parser.parse_args()

    use_live_ipm = not args.sim_ipm
    if args.video:
        process_video(args.video, args.out, use_live_ipm=use_live_ipm, run_name=args.name)
    else:
        videos = sorted(glob.glob(os.path.join("data", "*.mp4")))
        if not videos:
            raise FileNotFoundError("No .mp4 files found in data/")
        for vp in videos:
            process_video(vp, args.out, use_live_ipm=use_live_ipm)


if __name__ == "__main__":
    main()

