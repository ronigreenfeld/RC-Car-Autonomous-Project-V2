"""Non-blocking, hang-proof passive FPV raw video recorder (fpv_raw.mp4).

Strict guarantees:
- ZERO imports or calls to `src/vision_core.py` (passive raw frame recording only).
- Fast TCP socket reachability probe (~0.8 s timeout) for `rtsp://` URLs before
  calling `cv2.VideoCapture(..., cv2.CAP_FFMPEG)` so an offline RC car never
  causes a 30-second Windows FFmpeg hang.
- Bounded `stop_and_flush(timeout_s <= 2.0)` always releases `cv2.VideoWriter`
  and `cv2.VideoCapture` cleanly so E-STOP, disconnect, and ZIP download never hang.
- Any RTSP failure or mid-run disconnect is strictly non-fatal: logs a clear
  status note and exits cleanly without affecting overhead driving.
"""

from __future__ import annotations

import os
from pathlib import Path
import socket
import threading
import time
from typing import Optional
from urllib.parse import urlparse

import cv2
import numpy as np

from src.hardware.car_config import DEFAULT_CONFIG

DEFAULT_FPV_RTSP_URL = DEFAULT_CONFIG.rtsp_url  # Matches Live Control exactly: rtsp://172.16.11.1/live/ch00_1
PIP_W, PIP_H = 192, 108
REC_W, REC_H = 640, 360
MAX_REC_FPS = 15.0


def render_fpv_offline_jpeg(label: str = "FPV OFFLINE", sub: str = "Check car Wi-Fi") -> bytes:
    """Render a clean minimal 192x108 placeholder JPEG when FPV stream is unavailable."""
    img = np.full((PIP_H, PIP_W, 3), (20, 25, 34), dtype=np.uint8)
    cv2.rectangle(img, (1, 1), (PIP_W - 2, PIP_H - 2), (48, 60, 80), 1)
    cv2.putText(
        img,
        label,
        (36, PIP_H // 2 - 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (175, 190, 210),
        1,
        cv2.LINE_AA,
    )
    if sub:
        cv2.putText(
            img,
            sub[:26],
            (22, PIP_H // 2 + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (120, 138, 162),
            1,
            cv2.LINE_AA,
        )
    ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 74])
    return enc.tobytes() if ok else b""


def probe_rtsp_tcp(url: str, timeout_s: float = 0.8) -> tuple[bool, str]:
    """Fast non-hanging TCP reachability check for rtsp:// host:port."""
    parsed = urlparse(url)
    if parsed.scheme.lower() != "rtsp":
        return True, "local_source"
    host = parsed.hostname
    port = parsed.port or 554
    if not host:
        return False, "Invalid RTSP URL (missing host)"
    try:
        with socket.create_connection((host, port), timeout=max(0.1, float(timeout_s))):
            return True, f"TCP {host}:{port} reachable"
    except OSError as exc:
        return False, f"FPV RTSP unreachable ({host}:{port}: {exc.__class__.__name__})"


class PassiveFpvRecorder:
    """Background thread capturing raw FPV frames directly to `fpv_raw.mp4`."""

    def __init__(self, tcp_probe_timeout_s: float = 0.8) -> None:
        self._lock = threading.Lock()
        self._tcp_probe_timeout_s = max(0.1, float(tcp_probe_timeout_s))
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._active: bool = False
        self._recording: bool = False
        self._status_note: str = "OFF"
        self._target_dir: Optional[Path] = None
        self._output_path: Optional[Path] = None
        self._frames_written: int = 0
        self._source_url: str = DEFAULT_FPV_RTSP_URL
        self._push_writer: Optional[cv2.VideoWriter] = None
        self._push_fps: float = 22.0
        self._pip_jpeg: Optional[bytes] = None
        self._pip_seq: int = 0
        self._last_pip_ts: float = 0.0
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_frame_seq: int = 0
        self._latest_frame_ts: float = 0.0
        self._preview_only: bool = False

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self._active

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._recording

    @property
    def status_note(self) -> str:
        with self._lock:
            return self._status_note

    @property
    def target_dir(self) -> Optional[Path]:
        with self._lock:
            return self._target_dir

    @property
    def output_path(self) -> Optional[Path]:
        with self._lock:
            return self._output_path

    @property
    def frames_written(self) -> int:
        with self._lock:
            return self._frames_written

    def get_latest_pip_jpeg(self) -> tuple[int, Optional[bytes]]:
        with self._lock:
            return self._pip_seq, self._pip_jpeg

    def get_latest_frame(self) -> tuple[int, Optional[np.ndarray], float]:
        """Non-blocking snapshot of the latest raw FPV BGR frame, sequence ID, and perf_counter timestamp."""
        with self._lock:
            return self._latest_frame_seq, self._latest_frame, self._latest_frame_ts

    def inject_frame(self, frame: np.ndarray, ts_s: Optional[float] = None) -> None:
        """Store a raw FPV frame directly (used for deterministic testing or external frame sources)."""
        now = time.perf_counter() if ts_s is None else float(ts_s)
        with self._lock:
            self._latest_frame = frame
            self._latest_frame_seq += 1
            self._latest_frame_ts = now
            self._update_pip_unlocked(frame)

    def publish_overlay_pip(self, frame: np.ndarray, force: bool = False) -> None:
        """Publish an annotated FPV frame (e.g., AEB/Overtake overlay) to the live PiP JPEG stream."""
        with self._lock:
            self._update_pip_unlocked(frame, force=force)

    def _update_pip_unlocked(self, frame: np.ndarray, force: bool = False) -> None:
        now = time.perf_counter()
        if not force and (now - self._last_pip_ts) < 0.095:  # ~10 FPS PiP cap
            return
        self._last_pip_ts = now
        small = cv2.resize(frame, (PIP_W, PIP_H), interpolation=cv2.INTER_AREA)
        ok, enc = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        if ok:
            self._pip_jpeg = enc.tobytes()
            self._pip_seq += 1

    def start_push(self, out_dir: Path | str, fps: float = 22.0) -> None:
        """Start push-mode recording (used by closed-loop simulator to write fpv_raw.mp4)."""
        self.stop_and_flush()
        dest_dir = Path(out_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        out_path = dest_dir / "fpv_raw.mp4"
        with self._lock:
            self._active = True
            self._recording = True
            self._target_dir = dest_dir
            self._output_path = out_path
            self._frames_written = 0
            self._push_fps = max(10.0, float(fps))
            self._push_writer = None
            self._status_note = "Recording sim fpv_raw.mp4"

    def push_frame(self, frame: np.ndarray) -> None:
        """Write a single simulated FPV frame in push mode and update the PiP preview."""
        with self._lock:
            self._update_pip_unlocked(frame)
            if not self._active or self._output_path is None:
                return
            if self._push_writer is None:
                h, w = frame.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                wtr = cv2.VideoWriter(str(self._output_path), fourcc, self._push_fps, (w, h))
                if not wtr.isOpened():
                    self._recording = False
                    self._status_note = "FPV writer failed"
                    return
                self._push_writer = wtr
            self._push_writer.write(frame)
            self._frames_written += 1

    def start_preview(
        self,
        source_url: str = DEFAULT_FPV_RTSP_URL,
        fallback_fps: float = 20.0,
    ) -> None:
        """Start lightweight passive FPV preview for PiP (no disk write until start() is called)."""
        self.stop_and_flush()
        with self._lock:
            self._stop_event.clear()
            self._active = True
            self._recording = False
            self._preview_only = True
            self._target_dir = None
            self._output_path = None
            self._frames_written = 0
            self._source_url = str(source_url)
            self._status_note = "FPV preview connecting..."
            self._thread = threading.Thread(
                target=self._record_loop,
                args=(self._source_url, None, float(fallback_fps)),
                name="PassiveFpvPreview",
                daemon=True,
            )
            self._thread.start()

    def start(
        self,
        out_dir: Path | str,
        source_url: str = DEFAULT_FPV_RTSP_URL,
        fallback_fps: float = 20.0,
    ) -> None:
        """Start passive raw FPV recording into `out_dir / 'fpv_raw.mp4'` on a daemon thread."""
        self.stop_and_flush()

        dest_dir = Path(out_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        out_path = dest_dir / "fpv_raw.mp4"

        with self._lock:
            self._stop_event.clear()
            self._active = True
            self._recording = False
            self._preview_only = False
            self._target_dir = dest_dir
            self._output_path = out_path
            self._frames_written = 0
            self._source_url = str(source_url)
            self._status_note = "Connecting to FPV stream..."
            self._thread = threading.Thread(
                target=self._record_loop,
                args=(self._source_url, out_path, float(fallback_fps)),
                name="PassiveFpvRecorder",
                daemon=True,
            )
            self._thread.start()

    def _record_loop(self, source_url: str, out_path: Optional[Path], fallback_fps: float) -> None:
        cap: Optional[cv2.VideoCapture] = None
        writer: Optional[cv2.VideoWriter] = None
        try:
            is_rtsp = source_url.lower().startswith("rtsp://")
            if is_rtsp:
                reachable, probe_msg = probe_rtsp_tcp(source_url, timeout_s=self._tcp_probe_timeout_s)
                if not reachable or self._stop_event.is_set():
                    with self._lock:
                        self._status_note = probe_msg if not reachable else "Stopped"
                        self._recording = False
                        self._active = False
                    return
                # Match Live Control's exact UDP low-latency RTSP transport with zero buffering
                os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                    "rtsp_transport;udp|fflags;nobuffer+discardcorrupt|flags;low_delay|"
                    "framedrop;1|reorder_queue_size;0|max_delay;0|stimeout;1500000"
                )
                cap = cv2.VideoCapture(source_url, cv2.CAP_FFMPEG)
                try:
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                except Exception:
                    pass
            else:
                cap = cv2.VideoCapture(source_url)

            if cap is None or not cap.isOpened():
                with self._lock:
                    self._status_note = "FPV stream unavailable (open failed)"
                    self._recording = False
                    self._active = False
                return

            src_fps = cap.get(cv2.CAP_PROP_FPS)
            raw_fps = float(src_fps) if (src_fps and 5.0 <= src_fps <= 60.0) else max(10.0, fallback_fps)
            rec_fps = min(MAX_REC_FPS, raw_fps) if is_rtsp else raw_fps
            min_write_dt = (1.0 / MAX_REC_FPS) if is_rtsp else 0.0
            last_write_ts = 0.0
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")

            while not self._stop_event.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    with self._lock:
                        if self._frames_written > 0:
                            self._status_note = f"FPV stream ended ({self._frames_written} frames saved)"
                        else:
                            self._status_note = "FPV stream unavailable (no frames)"
                    break

                now_f = time.perf_counter()
                with self._lock:
                    self._latest_frame = frame
                    self._latest_frame_seq += 1
                    self._latest_frame_ts = now_f

                if out_path is not None:
                    now_w = time.perf_counter()
                    if min_write_dt > 0.0 and (now_w - last_write_ts) < min_write_dt:
                        with self._lock:
                            self._update_pip_unlocked(frame)
                        continue
                    last_write_ts = now_w

                    h, w = frame.shape[:2]
                    rec_frame = (
                        cv2.resize(frame, (REC_W, REC_H), interpolation=cv2.INTER_AREA)
                        if (w != REC_W or h != REC_H)
                        else frame
                    )
                    if writer is None:
                        writer = cv2.VideoWriter(str(out_path), fourcc, rec_fps, (REC_W, REC_H))
                        if not writer.isOpened():
                            with self._lock:
                                self._status_note = "FPV writer failed to open"
                            break
                        with self._lock:
                            self._recording = True
                            self._status_note = "Recording fpv_raw.mp4"

                    writer.write(rec_frame)
                    with self._lock:
                        self._frames_written += 1
                        self._update_pip_unlocked(rec_frame)
                else:
                    with self._lock:
                        self._status_note = "FPV Live Preview"
                        self._update_pip_unlocked(frame)

                if not is_rtsp:
                    # Pace local/test files gently so stop_and_flush responds cleanly
                    time.sleep(0.005)
        except Exception as exc:
            with self._lock:
                self._status_note = f"FPV recorder note: {exc.__class__.__name__}"
        finally:
            if writer is not None:
                try:
                    writer.release()
                except Exception:
                    pass
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            with self._lock:
                self._recording = False
                self._active = False
                # Remove empty 0-byte file if no frames were ever written
                if self._frames_written == 0 and out_path is not None and out_path.exists():
                    try:
                        out_path.unlink()
                    except Exception:
                        pass

    def stop_and_flush(self, timeout_s: float = 2.0) -> Optional[Path]:
        """Signal stop, join writer thread within bounded timeout, and flush fpv_raw.mp4."""
        self._stop_event.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=min(2.0, max(0.1, float(timeout_s))))
        with self._lock:
            if self._push_writer is not None:
                try:
                    self._push_writer.release()
                except Exception:
                    pass
                self._push_writer = None
            self._thread = None
            self._recording = False
            self._active = False
            self._latest_frame = None
            self._latest_frame_ts = 0.0
            path = self._output_path
            frames = self._frames_written
            if frames > 0 and path is not None and path.exists():
                self._status_note = f"Saved fpv_raw.mp4 ({frames} frames)"
                return path
            if frames == 0 and path is not None and path.exists():
                try:
                    path.unlink()
                except Exception:
                    pass
            return None
