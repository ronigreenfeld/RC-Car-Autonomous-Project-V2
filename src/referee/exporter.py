"""Isolated low-priority video recording and structured race artifact exporter.

Runs strictly inside the BELOW_NORMAL_PRIORITY_CLASS referee worker process:
- Bounded async writer thread (queue maxsize=30, drop-on-full) guarantees disk
  I/O never slows the overhead worker or FPV driving loop.
- Explicitly `.copy()`s both raw_frame and overlay_frame before enqueueing so
  `raw_overhead.mp4` is never mutated.
- Always writes lightweight `summary.json` (including `recorded_fps`) and
  `summary.csv` on race completion; `record_video=True` (default) controls
  `raw_overhead.mp4` and `overlay_overhead.mp4`.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import queue
import threading
from typing import Any, Optional

import cv2
import numpy as np

EXPORTS_ROOT = Path("runs/referee")


def list_race_exports(base_dir: Path | str = EXPORTS_ROOT, limit: int = 12) -> list[dict[str, Any]]:
    """List recent exported race artifact bundles under runs/referee/."""
    root = Path(base_dir)
    if not root.exists():
        return []
    out: list[dict[str, Any]] = []
    dirs = sorted(
        [p for p in root.iterdir() if p.is_dir() and p.name != "uploads"],
        key=lambda p: p.name,
        reverse=True,
    )
    for d in dirs[: max(1, int(limit))]:
        files = sorted([f.name for f in d.iterdir() if f.is_file()])
        out.append({"id": d.name, "path": str(d), "files": files})
    return out


class RaceArtifactRecorder:
    """Async video writer & summary exporter for a single overhead race session."""

    def __init__(self, base_dir: Path | str = EXPORTS_ROOT, queue_maxsize: int = 30) -> None:
        self._base_dir = Path(base_dir)
        self._queue_maxsize = max(4, int(queue_maxsize))
        self._lock = threading.Lock()

        self._active: bool = False
        self._record_video: bool = True
        self._race_id: Optional[str] = None
        self._out_dir: Optional[Path] = None
        self._recorded_fps: float = 22.0
        self._dropped_frames: int = 0
        self._written_frames: int = 0

        self._q: Optional["queue.Queue[Optional[tuple[np.ndarray, np.ndarray]]]"] = None
        self._thread: Optional[threading.Thread] = None
        self._raw_writer: Optional[cv2.VideoWriter] = None
        self._ov_writer: Optional[cv2.VideoWriter] = None

    @property
    def active(self) -> bool:
        return self._active

    @property
    def dropped_frames(self) -> int:
        return self._dropped_frames

    @property
    def out_dir(self) -> Optional[Path]:
        return self._out_dir

    def start(
        self,
        participant_mode: str,
        fps: float,
        record_video: bool = True,
    ) -> Path:
        """Begin a new race export session (closing any previous session cleanly)."""
        self.abort_or_close()

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:18]
        mode_tag = "solo" if participant_mode == "solo" else "h2h"
        self._race_id = f"{stamp}_{mode_tag}"
        self._out_dir = self._base_dir / self._race_id
        self._out_dir.mkdir(parents=True, exist_ok=True)

        self._recorded_fps = float(np.clip(fps if fps > 1.0 else 22.0, 10.0, 30.0))
        self._record_video = bool(record_video)
        self._dropped_frames = 0
        self._written_frames = 0
        self._active = True

        if self._record_video:
            self._q = queue.Queue(maxsize=self._queue_maxsize)
            self._thread = threading.Thread(
                target=self._writer_loop,
                name="RefereeArtifactWriter",
                daemon=True,
            )
            self._thread.start()

        return self._out_dir

    def enqueue_frames(self, raw_frame: np.ndarray, overlay_frame: np.ndarray) -> None:
        """Non-blocking copy & enqueue of raw + overlay frames (drops on full queue)."""
        if not self._active or not self._record_video or self._q is None:
            return
        try:
            # Explicit .copy() so subsequent in-place draws never mutate raw_overhead.mp4
            self._q.put_nowait((raw_frame.copy(), overlay_frame.copy()))
        except queue.Full:
            self._dropped_frames += 1

    def _writer_loop(self) -> None:
        assert self._q is not None and self._out_dir is not None
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        raw_path = str(self._out_dir / "raw_overhead.mp4")
        ov_path = str(self._out_dir / "overlay_overhead.mp4")

        try:
            while True:
                item = self._q.get()
                if item is None:
                    break
                raw_fr, ov_fr = item
                if self._raw_writer is None:
                    rh, rw = raw_fr.shape[:2]
                    self._raw_writer = cv2.VideoWriter(raw_path, fourcc, self._recorded_fps, (rw, rh))
                if self._ov_writer is None:
                    oh, ow = ov_fr.shape[:2]
                    self._ov_writer = cv2.VideoWriter(ov_path, fourcc, self._recorded_fps, (ow, oh))
                if self._raw_writer.isOpened():
                    self._raw_writer.write(raw_fr)
                if self._ov_writer.isOpened():
                    self._ov_writer.write(ov_fr)
                self._written_frames += 1
        finally:
            if self._raw_writer is not None:
                try:
                    self._raw_writer.release()
                except Exception:
                    pass
                self._raw_writer = None
            if self._ov_writer is not None:
                try:
                    self._ov_writer.release()
                except Exception:
                    pass
                self._ov_writer = None

    def _flush_video_writer(self) -> None:
        if self._q is not None:
            # Ensure sentinel fits even if queue is momentarily full
            try:
                self._q.put(None, timeout=1.5)
            except queue.Full:
                try:
                    self._q.get_nowait()
                    self._q.put_nowait(None)
                except Exception:
                    pass
        if self._thread is not None:
            self._thread.join(timeout=4.0)
            self._thread = None
        self._q = None

    def finalize(self, summary_payload: dict[str, Any]) -> Optional[Path]:
        """Flush video writers and write summary.json + summary.csv."""
        with self._lock:
            if not self._active or self._out_dir is None:
                return None
            self._active = False
            self._flush_video_writer()

            out_dir = self._out_dir
            payload = dict(summary_payload)
            payload["race_id"] = self._race_id
            payload["timestamp_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            payload["recorded_fps"] = round(self._recorded_fps, 2)
            payload["recorded_frames"] = int(self._written_frames)
            payload["dropped_rec_frames"] = int(self._dropped_frames)
            payload["video_recorded"] = bool(self._record_video)

            (out_dir / "summary.json").write_text(
                json.dumps(payload, indent=2),
                encoding="utf-8",
            )

            # Write flat per-car summary.csv
            csv_path = out_dir / "summary.csv"
            cars = payload.get("cars", {})
            fieldnames = [
                "car_id",
                "laps",
                "lpm",
                "final_lpm",
                "best_lap_s",
                "last_lap_s",
                "fouls",
                "finished",
                "finish_time_s",
            ]
            if "gear" in payload:
                fieldnames.append("gear")
            for extra_col in ("sim_pipeline", "scenario_id", "collision_count", "in_parking_bay"):
                if extra_col in payload:
                    fieldnames.append(extra_col)
            with csv_path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=fieldnames)
                writer.writeheader()
                for cid in sorted(cars.keys()):
                    c = cars[cid]
                    row = {k: c.get(k) for k in fieldnames}
                    row["car_id"] = c.get("car_id") or cid
                    if "gear" in fieldnames:
                        row["gear"] = c.get("gear") or payload.get("gear", "D")
                    for extra_col in ("sim_pipeline", "scenario_id", "collision_count", "in_parking_bay"):
                        if extra_col in fieldnames and row.get(extra_col) is None:
                            row[extra_col] = payload.get(extra_col)
                    writer.writerow(row)

            return out_dir

    def abort_or_close(self) -> None:
        """Cleanly flush and close any active writers (e.g., on stop or restart)."""
        with self._lock:
            self._active = False
            self._flush_video_writer()