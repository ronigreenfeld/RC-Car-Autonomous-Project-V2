"""
Ultra-low-latency RTSP video streaming layer for the WiFi FPV RC car.

Shared by both `manual_drive.py` and autonomous vision modules.

Why the default `ffmpeg` backend is dramatically lower latency than OpenCV's
`cv2.VideoCapture`:
  - OpenCV enables multi-threaded H.264 frame decoding (`FF_THREAD_FRAME`),
    which buffers 4-16 frames (~300-800ms of artificial delay) inside libavcodec,
    and ignores decoder-level flags like `-flags low_delay` and `-avioflags direct`.
  - Driving FFmpeg directly with `-threads 1 -fflags nobuffer+discardcorrupt
    -flags low_delay -avioflags direct -probesize 32768 -analyzeduration 0
    -max_delay 0 -reorder_queue_size 0 -flush_packets 1` eliminates both
    demuxer and decoder frame buffering, reading raw yuv420p frames over an
    unbuffered pipe directly into a single latest-frame slot (converted to BGR via OpenCV SIMD).
  - Falls back automatically to OpenCV (`backend="opencv"`) if FFmpeg is not
    available.
"""

from __future__ import annotations

import importlib
import os
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from src.hardware.car_config import CarConfig, DEFAULT_CONFIG


def resolve_ffmpeg_exe() -> str | None:
    """Find an FFmpeg executable (prefers bundled imageio-ffmpeg, then PATH)."""
    try:
        imageio_ffmpeg = importlib.import_module("imageio_ffmpeg")
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.isfile(exe):
            return exe
    except Exception:
        pass
    return shutil.which("ffmpeg")


def build_ffmpeg_low_latency_options(transport: str = "udp") -> str:
    """Build OPENCV_FFMPEG_CAPTURE_OPTIONS for the OpenCV fallback backend."""
    proto = transport.lower().strip()
    if proto not in ("udp", "tcp"):
        raise ValueError(f"Unsupported RTSP transport: {transport!r} (expected 'udp' or 'tcp')")
    return f"rtsp_transport;{proto}|fflags;nobuffer|flags;low_delay|framedrop;1"


def build_ffmpeg_pipe_cmd(
    ffmpeg_exe: str,
    rtsp_url: str,
    width: int,
    height: int,
    transport: str = "udp",
    io_timeout_us: int = 3_000_000,
    pix_fmt: str = "yuv420p",
) -> list[str]:
    """Build an FFmpeg command tuned for smooth, minimal-latency RTSP output.

    Outputs `yuv420p` by default (1.5 bytes/px = half the pipe bandwidth of
    bgr24, skipping FFmpeg's YUV->BGR sws_scale) and converts in OpenCV SIMD.
    """
    proto = transport.lower().strip()
    if proto not in ("udp", "tcp"):
        raise ValueError(f"Unsupported RTSP transport: {transport!r} (expected 'udp' or 'tcp')")

    return [
        ffmpeg_exe,
        "-hide_banner",
        "-loglevel", "error",
        "-fflags", "nobuffer+discardcorrupt",
        "-flags", "low_delay",
        "-flags2", "fast",
        "-avioflags", "direct",
        "-rtsp_transport", proto,
        "-reorder_queue_size", "0",
        "-timeout", str(io_timeout_us),
        "-thread_queue_size", "1",
        "-probesize", "32768",
        "-analyzeduration", "0",
        "-max_delay", "0",
        "-threads", "1",
        "-i", rtsp_url,
        "-an", "-sn", "-dn",
        "-fps_mode", "passthrough",
        "-vf", f"scale={width}:{height}:flags=fast_bilinear",
        "-f", "rawvideo",
        "-pix_fmt", pix_fmt,
        "-flush_packets", "1",
        "pipe:1",
    ]


@dataclass(frozen=True)
class FramePacket:
    """A single captured video frame with monotonic timestamp and sequence ID."""

    frame: np.ndarray
    frame_id: int
    timestamp: float

    @property
    def age_ms(self) -> float:
        return max(0.0, (time.monotonic() - self.timestamp) * 1000.0)


@dataclass(frozen=True)
class StreamStats:
    """Live telemetry about the RTSP video stream."""

    connected: bool
    status: str  # "STOPPED" | "CONNECTING" | "LIVE" | "RECONNECTING"
    backend: str
    fps: float
    frame_age_ms: float
    width: int
    height: int
    frames_received: int
    reconnects: int
    transport: str = "udp"
    last_error: str = ""
    stderr_tail: tuple[str, ...] = ()


class VideoStream:
    """Thread-safe, non-blocking, ultra-low-latency RTSP video stream reader."""

    def __init__(
        self,
        rtsp_url: str | None = None,
        config: CarConfig | None = None,
        width: int = 640,
        height: int = 360,
        transport: str = "udp",
        backend: str = "auto",  # "auto" | "ffmpeg" | "opencv"
        reconnect_delay_s: float = 1.0,
        auto_reconnect: bool = True,
    ) -> None:
        cfg = config or DEFAULT_CONFIG
        self.rtsp_url = rtsp_url or cfg.rtsp_url
        self.width = int(width)
        self.height = int(height)
        if self.width < 2 or self.height < 2:
            raise ValueError(f"VideoStream dimensions must be >= 2x2, got {self.width}x{self.height}")
        if transport not in ("tcp", "udp"):
            raise ValueError(f"Unsupported RTSP transport {transport!r}; expected 'tcp' or 'udp'")
        self.transport = transport
        self.reconnect_delay_s = max(0.2, float(reconnect_delay_s))
        self.auto_reconnect = auto_reconnect

        self._ffmpeg_exe = resolve_ffmpeg_exe()
        if backend == "auto":
            self.backend = "ffmpeg" if self._ffmpeg_exe else "opencv"
        elif backend in ("ffmpeg", "opencv"):
            if backend == "ffmpeg" and not self._ffmpeg_exe:
                raise RuntimeError(
                    "FFmpeg backend requested, but neither imageio-ffmpeg nor system ffmpeg was found."
                )
            self.backend = backend
        else:
            raise ValueError(f"Unsupported backend: {backend!r} (expected 'auto', 'ffmpeg', or 'opencv')")

        self._lock = threading.Lock()
        self._frame_cond = threading.Condition(self._lock)
        self._stop_event = threading.Event()
        self._frame_ready_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc: subprocess.Popen[bytes] | None = None

        self._latest_packet: FramePacket | None = None
        self._connected = False
        self._status = "STOPPED"
        self._frames_received = 0
        self._reconnects = 0
        self._actual_width = 0
        self._actual_height = 0
        self._frame_times: deque[float] = deque(maxlen=30)
        self._stderr_lines: deque[str] = deque(maxlen=20)
        self._last_error: str = ""
        self._stderr_thread: threading.Thread | None = None

    def start(self) -> None:
        """Start the background capture thread (non-blocking)."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._frame_ready_event.clear()
            self._latest_packet = None
            self._frame_times.clear()
            self._status = "CONNECTING"
            target = self._run_ffmpeg_loop if self.backend == "ffmpeg" else self._run_opencv_loop
            self._thread = threading.Thread(
                target=target,
                name=f"VideoStreamReader-{self.backend}",
                daemon=True,
            )
            self._thread.start()

    def _publish_frame(self, frame: np.ndarray) -> None:
        now = time.monotonic()
        h, w = frame.shape[:2]
        with self._lock:
            self._connected = True
            self._status = "LIVE"
            self._frames_received += 1
            self._actual_width = w
            self._actual_height = h
            self._frame_times.append(now)
            self._latest_packet = FramePacket(
                frame=frame,
                frame_id=self._frames_received,
                timestamp=now,
            )
            self._frame_cond.notify_all()
        self._frame_ready_event.set()

    def _read_exact_into(self, stream: Any, buf: bytearray) -> bool:
        """Zero-copy read of `len(buf)` bytes directly into `buf`."""
        size = len(buf)
        view = memoryview(buf)
        received = 0
        while received < size:
            if self._stop_event.is_set():
                return False
            try:
                n = stream.readinto(view[received:])
            except (OSError, ValueError, RuntimeError):
                return False
            if not n:
                return False
            received += n
        return True

    def _terminate_proc(self) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
        if proc is not None:
            if proc.poll() is None:
                try:
                    proc.kill()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=1.0)
                except Exception:
                    pass
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except (OSError, ValueError, RuntimeError):
                    pass
            if proc.stderr is not None:
                try:
                    proc.stderr.close()
                except (OSError, ValueError, RuntimeError):
                    pass

    def _drain_stderr(self, pipe: Any) -> None:
        """Lightweight non-blocking drain of FFmpeg stderr into a 20-line ring buffer."""
        try:
            for raw_line in iter(pipe.readline, b""):
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                with self._lock:
                    self._stderr_lines.append(line)
                    self._last_error = line
        except (OSError, ValueError, RuntimeError):
            pass

    def _run_ffmpeg_loop(self) -> None:
        assert self._ffmpeg_exe is not None
        # Ensure even dimensions for YUV420p (1.5 bytes/pixel = half pipe size of BGR24)
        w = self.width - (self.width % 2)
        h = self.height - (self.height % 2)
        yuv_frame_bytes = (w * h * 3) // 2
        yuv_buf = bytearray(yuv_frame_bytes)
        creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        first_attempt = True

        while not self._stop_event.is_set():
            with self._lock:
                self._connected = False
                self._status = "CONNECTING" if first_attempt else "RECONNECTING"
            first_attempt = False

            cmd = build_ffmpeg_pipe_cmd(
                ffmpeg_exe=self._ffmpeg_exe,
                rtsp_url=self.rtsp_url,
                width=w,
                height=h,
                transport=self.transport,
                pix_fmt="yuv420p",
            )
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    bufsize=max(65536, yuv_frame_bytes),
                    creationflags=creationflags,
                )
                with self._lock:
                    self._proc = proc
                if proc.stderr is not None:
                    self._stderr_thread = threading.Thread(
                        target=self._drain_stderr,
                        args=(proc.stderr,),
                        name="VideoStreamStderr",
                        daemon=True,
                    )
                    self._stderr_thread.start()

                stdout = proc.stdout
                assert stdout is not None
                while not self._stop_event.is_set():
                    if not self._read_exact_into(stdout, yuv_buf):
                        break
                    yuv = np.frombuffer(yuv_buf, dtype=np.uint8).reshape(((h * 3) // 2, w))
                    frame = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)
                    self._publish_frame(frame)
            except OSError as exc:
                with self._lock:
                    self._last_error = str(exc)
            finally:
                self._terminate_proc()
                with self._lock:
                    self._connected = False

            if not self.auto_reconnect or self._stop_event.is_set():
                break

            with self._lock:
                self._reconnects += 1
                self._status = "RECONNECTING"
            self._stop_event.wait(self.reconnect_delay_s)

        with self._lock:
            self._connected = False
            self._status = "STOPPED"

    def _run_opencv_loop(self) -> None:
        first_attempt = True
        while not self._stop_event.is_set():
            with self._lock:
                self._connected = False
                self._status = "CONNECTING" if first_attempt else "RECONNECTING"
            first_attempt = False

            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = build_ffmpeg_low_latency_options(
                self.transport
            )
            cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            if not cap.isOpened():
                cap.release()
                if not self.auto_reconnect or self._stop_event.is_set():
                    break
                with self._lock:
                    self._reconnects += 1
                    self._status = "RECONNECTING"
                self._stop_event.wait(self.reconnect_delay_s)
                continue

            try:
                while not self._stop_event.is_set():
                    if not cap.grab():
                        break
                    if self._stop_event.is_set():
                        break
                    ok, frame = cap.retrieve()
                    if not ok or frame is None:
                        break
                    if frame.shape[1] != self.width or frame.shape[0] != self.height:
                        frame = cv2.resize(frame, (self.width, self.height))
                    self._publish_frame(frame)
            finally:
                cap.release()
                with self._lock:
                    self._connected = False

            if not self.auto_reconnect or self._stop_event.is_set():
                break

            with self._lock:
                self._reconnects += 1
                self._status = "RECONNECTING"
            self._stop_event.wait(self.reconnect_delay_s)

        with self._lock:
            self._connected = False
            self._status = "STOPPED"

    def get_latest_packet(self) -> FramePacket | None:
        """Non-blocking fetch of the newest `FramePacket` (with `frame_id` & `age_ms`)."""
        with self._lock:
            return self._latest_packet

    def get_latest_frame(self) -> tuple[bool, Any]:
        """Non-blocking fetch returning `(is_active, bgr_frame_or_None)`."""
        with self._lock:
            active = not self._stop_event.is_set()
            frame = self._latest_packet.frame if self._latest_packet is not None else None
            return active, frame

    def wait_for_frame(self, timeout_s: float = 5.0) -> FramePacket | None:
        """Wait up to `timeout_s` seconds for the first frame to arrive."""
        if self._frame_ready_event.wait(timeout=timeout_s):
            return self.get_latest_packet()
        return None

    def wait_for_next_packet(
        self, last_frame_id: int, timeout_s: float = 0.05
    ) -> FramePacket | None:
        """Block until a packet newer than `last_frame_id` arrives or `timeout_s` elapses."""
        with self._frame_cond:
            if self._latest_packet is not None and self._latest_packet.frame_id != last_frame_id:
                return self._latest_packet
            self._frame_cond.wait_for(
                lambda: self._stop_event.is_set()
                or (
                    self._latest_packet is not None
                    and self._latest_packet.frame_id != last_frame_id
                ),
                timeout=timeout_s,
            )
            if self._latest_packet is not None and self._latest_packet.frame_id != last_frame_id:
                return self._latest_packet
            return None

    def get_stats(self) -> StreamStats:
        """Return live FPS (decaying to 0.0 on stall), frame age, resolution, backend, and diagnostics."""
        with self._lock:
            now = time.monotonic()
            age_ms = self._latest_packet.age_ms if self._latest_packet is not None else 0.0
            fps = 0.0
            # Decay FPS to 0.0 whenever the stream has stalled (> 0.5s since last frame)
            if (
                self._latest_packet is not None
                and age_ms <= 500.0
                and len(self._frame_times) >= 2
                and (now - self._frame_times[-1]) <= 0.5
            ):
                dt = self._frame_times[-1] - self._frame_times[0]
                if dt > 0:
                    fps = (len(self._frame_times) - 1) / dt

            return StreamStats(
                connected=self._connected,
                status=self._status,
                backend=self.backend,
                fps=fps,
                frame_age_ms=age_ms,
                width=self._actual_width,
                height=self._actual_height,
                frames_received=self._frames_received,
                reconnects=self._reconnects,
                transport=self.transport,
                last_error=self._last_error,
                stderr_tail=tuple(self._stderr_lines),
            )

    def stop(self) -> None:
        """Immediately terminate capture and stop the background reader thread."""
        self._stop_event.set()
        with self._frame_cond:
            self._frame_cond.notify_all()
        self._terminate_proc()
        with self._lock:
            thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        with self._lock:
            self._thread = None
            self._connected = False
            self._status = "STOPPED"

    def __enter__(self) -> VideoStream:
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()
