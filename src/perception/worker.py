"""Non-blocking latest-frame-wins background perception worker + sync test path."""

from __future__ import annotations

import threading
import time
from typing import Optional

import numpy as np

from src.perception.types import DetectedObject
from src.perception.yolo_seg_onnx import YoloSegOnnxDetector


class PerceptionWorker:
    """Thread-isolated CPU perception worker (queue_size=1, latest-frame-wins)."""

    def __init__(
        self,
        detector: Optional[YoloSegOnnxDetector] = None,
        include_obstacles: bool = False,
        include_vehicles: bool = False,
    ) -> None:
        self._detector = detector or YoloSegOnnxDetector()
        self._include_obstacles = bool(include_obstacles)
        self._include_vehicles = bool(include_vehicles)
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._pending_frame: Optional[np.ndarray] = None
        self._pending_ts: float = 0.0
        self._latest_dets: list[DetectedObject] = []
        self._latest_ts: float = 0.0
        self._latest_infer_ms: float = 0.0

    @property
    def available(self) -> bool:
        return self._detector.available

    @property
    def status_note(self) -> str:
        return self._detector.status_note

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop.clear()
            self._event.clear()
            self._pending_frame = None
            self._latest_dets = []
            self._latest_ts = 0.0
            self._thread = threading.Thread(
                target=self._loop,
                name="PerceptionWorker",
                daemon=True,
            )
            self._thread.start()

    def stop(self, timeout_s: float = 1.5) -> None:
        self._stop.set()
        self._event.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=timeout_s)
        with self._lock:
            self._thread = None
            self._pending_frame = None

    def clear(self) -> None:
        with self._lock:
            self._pending_frame = None
            self._latest_dets = []
            self._latest_ts = 0.0

    def submit_frame(self, frame_bgr: np.ndarray, timestamp_s: Optional[float] = None) -> None:
        """Enqueue newest frame non-blockingly (overwrites any unprocessed older frame)."""
        if not self._detector.available or frame_bgr is None:
            return
        ts = time.perf_counter() if timestamp_s is None else float(timestamp_s)
        with self._lock:
            self._pending_frame = frame_bgr.copy()
            self._pending_ts = ts
        self._event.set()

    def get_latest(self) -> tuple[list[DetectedObject], float, float]:
        """Return (detections, timestamp_s, last_infer_ms) without blocking."""
        with self._lock:
            return list(self._latest_dets), self._latest_ts, self._latest_infer_ms

    def infer_sync(
        self, frame_bgr: np.ndarray, timestamp_s: Optional[float] = None
    ) -> list[DetectedObject]:
        """Deterministic synchronous inference path for headless tests and offline analysis."""
        ts = time.perf_counter() if timestamp_s is None else float(timestamp_s)
        dets = self._detector.detect(
            frame_bgr,
            include_obstacles=self._include_obstacles,
            include_vehicles=self._include_vehicles,
        )
        with self._lock:
            self._latest_dets = dets
            self._latest_ts = ts
            self._latest_infer_ms = self._detector.last_infer_ms
        return dets

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._event.wait(timeout=0.05)
            self._event.clear()
            if self._stop.is_set():
                break
            with self._lock:
                frame = self._pending_frame
                ts = self._pending_ts
                self._pending_frame = None
            if frame is None:
                continue
            dets = self._detector.detect(
                frame,
                include_obstacles=self._include_obstacles,
                include_vehicles=self._include_vehicles,
            )
            with self._lock:
                self._latest_dets = dets
                self._latest_ts = ts
                self._latest_infer_ms = self._detector.last_infer_ms
