"""
Manual driving layer (Hold-to-Drive) for the WiFi FPV RC car.

Features:
  - True hold-to-drive controls on Windows via `GetAsyncKeyState` (no external
    dependencies, works regardless of Hebrew/English keyboard layout):
      W / S      hold to drive forward / reverse; release to stop immediately
      A / D      hold to steer full left (0%) / full right (100%); release to center (50%)
      W+A / W+D  simultaneous drive + steer supported natively
  - Live speed preset control:
      UP / DOWN (or +/-)  adjust drive speed by +/-10%
      1..9, 0             set speed preset directly (10%..90%, 0 = 100%)
  - Safety:
      Window focus check  if the control window loses focus, the car stops & centers
      SPACE               emergency stop (latched)
      E                   clear E-STOP latch and resume driving
      Q / ESC / close X   clean exit (stops & centers the car)
  - Calibration:
      Loads `car_calibration.json` by default (`--no-calibration` falls back to defaults)

Live video integration:
  By default (`enable_video=True`), overlays the HUD directly onto the live
  RTSP camera feed via `VideoStream` (`--no-video` falls back to a HUD canvas).
"""

from __future__ import annotations

import argparse
import ctypes
import os
import sys
import time
from typing import Any, Callable

import cv2
import numpy as np

from src.hardware.calibration import load_calibration
from src.hardware.car_config import CarConfig, DEFAULT_CONFIG
from src.hardware.car_control import CarController, CarState
from src.hardware.video_stream import StreamStats, VideoStream

SCREENSHOT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
WINDOW_TITLE = "WiFi Car Manual Control (Hold-to-Drive)"
CANVAS_WIDTH = 640
CANVAS_HEIGHT = 360

# Windows Virtual-Key codes (layout-independent: work in both English & Hebrew)
VK_ESCAPE = 0x1B
VK_SPACE = 0x20
VK_UP = 0x26
VK_DOWN = 0x28
VK_0 = 0x30
VK_1 = 0x31
VK_9 = 0x39
VK_A = 0x41
VK_D = 0x44
VK_E = 0x45
VK_P = 0x50
VK_Q = 0x51
VK_S = 0x53
VK_W = 0x57
VK_OEM_PLUS = 0xBB
VK_OEM_MINUS = 0xBD
VK_ADD = 0x6B
VK_SUBTRACT = 0x6D


class WindowsKeyPoller:
    """Low-latency key state reader using Win32 GetAsyncKeyState."""

    def __init__(self, window_title: str) -> None:
        if sys.platform != "win32":
            raise RuntimeError("WindowsKeyPoller requires Windows (win32).")
        self._user32 = ctypes.windll.user32
        self._window_title = window_title
        self._prev_down: dict[int, bool] = {}

    def is_window_focused(self) -> bool:
        hwnd = self._user32.FindWindowW(None, self._window_title)
        if not hwnd:
            return False
        return self._user32.GetForegroundWindow() == hwnd

    def is_down(self, vk_code: int) -> bool:
        return bool(self._user32.GetAsyncKeyState(vk_code) & 0x8000)

    def was_just_pressed(self, vk_code: int) -> bool:
        """Edge-triggered check: True only on the transition from up -> down."""
        now_down = self.is_down(vk_code)
        prev = self._prev_down.get(vk_code, False)
        self._prev_down[vk_code] = now_down
        return now_down and not prev

    def reset_edges(self) -> None:
        self._prev_down.clear()


def compute_drive_command(
    w_down: bool,
    s_down: bool,
    a_down: bool,
    d_down: bool,
    speed_pct: float,
) -> tuple[float, float]:
    """Convert currently held WASD keys into `(throttle_pct, steering_pct)`."""
    if w_down and not s_down:
        throttle_pct = float(speed_pct)
    elif s_down and not w_down:
        throttle_pct = -float(speed_pct)
    else:
        throttle_pct = 0.0

    if a_down and not d_down:
        steering_pct = 0.0
    elif d_down and not a_down:
        steering_pct = 100.0
    else:
        steering_pct = 50.0

    return throttle_pct, steering_pct


def draw_hud(
    frame: np.ndarray,
    state: CarState,
    speed_pct: int,
    focused: bool,
    held_keys: tuple[bool, bool, bool, bool],
    video_stats: StreamStats | None = None,
    estop_latched: bool = False,
) -> np.ndarray:
    """Render live telemetry (speed %, steering %, angle, video FPS/age, active keys)."""
    h, w = frame.shape[:2]

    # Semi-transparent top & bottom banners for readability over live video
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 126), (20, 20, 20), -1)
    cv2.rectangle(overlay, (0, h - 42), (w, h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    # Focus / E-STOP status badge
    if estop_latched:
        status_text = "E-STOP LATCHED (Press E to resume)"
        status_color = (60, 60, 255)
    else:
        status_text = "ACTIVE - READY TO DRIVE" if focused else "CLICK WINDOW TO FOCUS"
        status_color = (80, 220, 100) if focused else (0, 165, 255)
    cv2.putText(frame, status_text, (16, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, status_color, 2)
    cv2.putText(
        frame,
        f"Speed Preset: {speed_pct}%",
        (w - 205, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        2,
    )

    # Telemetry text
    cv2.putText(
        frame,
        f"Throttle: {state.throttle_pct:+6.1f}%  (raw 0x{state.raw_throttle:02X})",
        (16, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (230, 230, 230),
        1,
    )
    cv2.putText(
        frame,
        f"Steering: {state.steering_pct:5.1f}% | {state.steering_deg:+5.1f} deg  (raw 0x{state.raw_steering:02X})",
        (16, 76),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (230, 230, 230),
        1,
    )

    # Steering bar (0% .. 100%, marker at 50% center)
    bar_x, bar_y, bar_w, bar_h = 16, 86, 300, 12
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (90, 90, 90), 1)
    center_x = bar_x + bar_w // 2
    cv2.line(frame, (center_x, bar_y - 2), (center_x, bar_y + bar_h + 2), (160, 160, 160), 1)
    pos_x = int(bar_x + (state.steering_pct / 100.0) * bar_w)
    cv2.rectangle(
        frame,
        (min(center_x, pos_x), bar_y + 2),
        (max(center_x, pos_x), bar_y + bar_h - 2),
        (255, 190, 40),
        -1,
    )

    # Video telemetry line
    if video_stats is None:
        vid_text = "Video: OFF (--no-video)"
        vid_color = (160, 160, 160)
    elif video_stats.connected:
        vid_text = (
            f"Video [{video_stats.backend}]: LIVE | {video_stats.fps:4.1f} FPS | "
            f"age {video_stats.frame_age_ms:4.0f} ms | {video_stats.width}x{video_stats.height}"
        )
        vid_color = (80, 220, 100) if video_stats.frame_age_ms < 250 else (0, 200, 255)
    else:
        vid_text = f"Video [{video_stats.backend}]: {video_stats.status}..."
        vid_color = (0, 165, 255)

    cv2.putText(frame, vid_text, (16, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.5, vid_color, 1)

    # Held keys indicator (W A S D)
    w_down, a_down, s_down, d_down = held_keys
    key_boxes = [
        ("W", 470, 48, w_down),
        ("A", 435, 82, a_down),
        ("S", 470, 82, s_down),
        ("D", 505, 82, d_down),
    ]
    for label, kx, ky, active in key_boxes:
        fill = (80, 220, 100) if active else (55, 55, 55)
        text_col = (15, 15, 15) if active else (200, 200, 200)
        cv2.rectangle(frame, (kx, ky), (kx + 28, ky + 26), fill, -1)
        cv2.rectangle(frame, (kx, ky), (kx + 28, ky + 26), (140, 140, 140), 1)
        cv2.putText(frame, label, (kx + 7, ky + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, text_col, 2)

    # Prominent center E-STOP banner when latched
    if estop_latched:
        banner_y0 = h // 2 - 26
        banner_y1 = h // 2 + 26
        cv2.rectangle(frame, (40, banner_y0), (w - 40, banner_y1), (0, 0, 190), -1)
        cv2.rectangle(frame, (40, banner_y0), (w - 40, banner_y1), (255, 255, 255), 2)
        cv2.putText(
            frame,
            "E-STOP LATCHED  -  PRESS E TO RESUME",
            (68, h // 2 + 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (255, 255, 255),
            2,
        )

    # Footer controls legend
    cv2.putText(
        frame,
        "W/S: drive | A/D: steer | UP/DOWN,1-0: speed | P: snap | SPACE: E-STOP | E: resume | Q/ESC: quit",
        (10, h - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (210, 210, 210),
        1,
    )
    return frame


def resolve_manual_car_config(
    config: CarConfig | None = None,
    use_calibration: bool = True,
) -> CarConfig:
    """Resolve the CarConfig for manual driving (loads car_calibration.json by default)."""
    if config is not None:
        return config
    try:
        return load_calibration(enabled=use_calibration).to_car_config()
    except Exception:
        return DEFAULT_CONFIG


def run_manual_drive(
    config: CarConfig | None = None,
    initial_speed_pct: int = 40,
    enable_video: bool = True,
    rtsp_transport: str = "udp",
    video_backend: str = "auto",
    rtsp_url: str | None = None,
    frame_provider: Callable[[], tuple[bool, Any]] | None = None,
    use_calibration: bool = True,
) -> None:
    """Run the hold-to-drive manual control loop (with live RTSP video by default).

    Args:
        config: Optional `CarConfig` override. If omitted, loads `car_calibration.json`
            when `use_calibration=True` (falling back to `DEFAULT_CONFIG` if missing).
        initial_speed_pct: Starting forward/reverse speed percentage (10..100).
        enable_video: If True (default) and `frame_provider` is None, starts a
            `VideoStream` automatically in the background.
        rtsp_transport: RTSP transport protocol ("udp" or "tcp").
        video_backend: Video backend ("auto", "ffmpeg", or "opencv").
        rtsp_url: Optional RTSP URL override (e.g. to test ch00_0 vs ch00_1).
        frame_provider: Optional custom callable returning `(is_active, bgr_frame)`.
        use_calibration: Whether to load `car_calibration.json` when `config` is None.
    """
    cfg = resolve_manual_car_config(config=config, use_calibration=use_calibration)
    speed_pct = max(10, min(100, int(initial_speed_pct)))
    poller = WindowsKeyPoller(WINDOW_TITLE)

    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_AUTOSIZE)
    blank_canvas = np.full((CANVAS_HEIGHT, CANVAS_WIDTH, 3), 28, dtype=np.uint8)

    owned_stream: VideoStream | None = None
    try:
        if frame_provider is None and enable_video:
            owned_stream = VideoStream(
                rtsp_url=rtsp_url,
                config=cfg,
                width=CANVAS_WIDTH,
                height=CANVAS_HEIGHT,
                transport=rtsp_transport,
                backend=video_backend,
            )
            owned_stream.start()
            frame_provider = owned_stream.get_latest_frame

        last_cmd: tuple[float, float] = (0.0, 50.0)
        last_rendered: np.ndarray | None = None
        last_frame_id = -1
        last_ui_signature: Any = None
        last_render_time = 0.0

        print("Manual Hold-to-Drive started.")
        print(f"Target car: {cfg.car_ip}:{cfg.control_port} (heartbeat {cfg.heartbeat_hz:.0f} Hz)")
        if owned_stream is not None:
            print(
                f"Video stream: {owned_stream.rtsp_url} "
                f"(backend={owned_stream.backend}, transport={rtsp_transport}, low-latency)"
            )
        print("Controls (click the window first; works in English or Hebrew layout):")
        print("  HOLD W / S          drive forward / reverse (release = instant stop)")
        print("  HOLD A / D          steer full left / full right (release = center)")
        print("  UP / DOWN or +/-    change speed preset by +/-10%")
        print("  1..9, 0             set speed preset to 10%..90%, 0 = 100%")
        print("  P                   save screenshot to ./assets")
        print("  SPACE               emergency stop (latched)")
        print("  E                   clear E-STOP latch and resume driving")
        print("  Q / ESC             quit safely")

        with CarController(config=cfg) as car:
            while True:
                # Exit if the user closed the OpenCV window via the title-bar X button
                if cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1:
                    break

                focused = poller.is_window_focused()

                if focused:
                    if poller.was_just_pressed(VK_ESCAPE) or poller.was_just_pressed(VK_Q):
                        break

                    if poller.was_just_pressed(VK_SPACE):
                        car.emergency_stop()
                        last_cmd = (0.0, 50.0)
                        print("E-STOP latched. Press E to resume driving.")

                    if poller.was_just_pressed(VK_E) and car.estop_latched:
                        car.clear_estop()
                        last_cmd = (0.0, 50.0)
                        print("E-STOP cleared. Ready to drive.")

                    if poller.was_just_pressed(VK_P) and last_rendered is not None:
                        os.makedirs(SCREENSHOT_DIR, exist_ok=True)
                        filename = f"camera_feed_{int(time.time())}.png"
                        path = os.path.join(SCREENSHOT_DIR, filename)
                        cv2.imwrite(path, last_rendered)
                        print(f"Saved screenshot: {path}")

                    # Live speed adjustment (edge-triggered — poll all keys unconditionally so
                    # short-circuiting never skips updating _prev_down on secondary keys)
                    inc_pressed = any((
                        poller.was_just_pressed(VK_UP),
                        poller.was_just_pressed(VK_OEM_PLUS),
                        poller.was_just_pressed(VK_ADD),
                    ))
                    dec_pressed = any((
                        poller.was_just_pressed(VK_DOWN),
                        poller.was_just_pressed(VK_OEM_MINUS),
                        poller.was_just_pressed(VK_SUBTRACT),
                    ))
                    if inc_pressed:
                        speed_pct = min(100, speed_pct + 10)
                    elif dec_pressed:
                        speed_pct = max(10, speed_pct - 10)

                    for digit in range(1, 10):
                        if poller.was_just_pressed(VK_1 + (digit - 1)):
                            speed_pct = digit * 10
                    if poller.was_just_pressed(VK_0):
                        speed_pct = 100

                    w_down = poller.is_down(VK_W)
                    s_down = poller.is_down(VK_S)
                    a_down = poller.is_down(VK_A)
                    d_down = poller.is_down(VK_D)
                else:
                    poller.reset_edges()
                    w_down = s_down = a_down = d_down = False

                cmd = compute_drive_command(w_down, s_down, a_down, d_down, speed_pct)
                if cmd != last_cmd or (cmd[0] != 0.0 and car.get_state().throttle_pct == 0.0 and not car.estop_latched):
                    car.drive(cmd[0], cmd[1])
                    last_cmd = cmd
                elif cmd[0] != 0.0:
                    car.touch_watchdog()

                # Fetch latest frame without blocking; redraw ONLY on a new frame
                # or HUD state change so we don't flood Win32 cv2.imshow at 200 Hz.
                now = time.monotonic()
                video_stats = owned_stream.get_stats() if owned_stream is not None else None
                raw_frame: Any = None
                new_frame = False

                if owned_stream is not None:
                    pkt = owned_stream.get_latest_packet()
                    if pkt is not None:
                        raw_frame = pkt.frame
                        if pkt.frame_id != last_frame_id:
                            last_frame_id = pkt.frame_id
                            new_frame = True
                elif frame_provider is not None:
                    stream_ok, raw_frame = frame_provider()
                    if not stream_ok:
                        print("Video stream stopped.")
                        break
                    new_frame = raw_frame is not None

                ui_signature = (
                    cmd,
                    speed_pct,
                    focused,
                    car.estop_latched,
                    (w_down, a_down, s_down, d_down),
                    video_stats.status if video_stats is not None else None,
                )
                need_redraw = (
                    new_frame
                    or ui_signature != last_ui_signature
                    or (now - last_render_time) >= 0.05
                )

                if need_redraw:
                    if raw_frame is not None:
                        if raw_frame.shape[1] == CANVAS_WIDTH and raw_frame.shape[0] == CANVAS_HEIGHT:
                            canvas = raw_frame.copy()
                        else:
                            canvas = cv2.resize(raw_frame, (CANVAS_WIDTH, CANVAS_HEIGHT))
                    else:
                        canvas = blank_canvas.copy()

                    draw_hud(
                        canvas,
                        car.get_state(),
                        speed_pct,
                        focused,
                        (w_down, a_down, s_down, d_down),
                        video_stats=video_stats,
                        estop_latched=car.estop_latched,
                    )
                    last_rendered = canvas
                    last_ui_signature = ui_signature
                    last_render_time = now
                    cv2.imshow(WINDOW_TITLE, canvas)

                # Pump Win32 window messages with 1ms wait (no 5-10ms artificial display lag)
                cv2.waitKey(1)
    finally:
        if owned_stream is not None:
            owned_stream.stop()
        cv2.destroyAllWindows()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Manual Hold-to-Drive for WiFi FPV RC Car")
    parser.add_argument(
        "--no-video",
        action="store_true",
        help="Run with dashboard HUD only (do not open RTSP video stream).",
    )
    parser.add_argument(
        "--transport",
        choices=("udp", "tcp"),
        default="udp",
        help="RTSP transport protocol (default: udp for lowest latency).",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "ffmpeg", "opencv"),
        default="auto",
        help="Video capture backend (default: auto -> ffmpeg zero-buffer pipe).",
    )
    parser.add_argument(
        "--url",
        type=str,
        default=None,
        help="Optional RTSP URL override (e.g. rtsp://172.16.11.1/live/ch00_0).",
    )
    parser.add_argument(
        "--speed",
        type=int,
        default=40,
        help="Initial speed preset percentage 10..100 (default: 40).",
    )
    parser.add_argument(
        "--no-calibration",
        action="store_true",
        help="Ignore car_calibration.json and use DEFAULT_CONFIG.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_manual_drive(
        initial_speed_pct=args.speed,
        enable_video=not args.no_video,
        rtsp_transport=args.transport,
        video_backend=args.backend,
        rtsp_url=args.url,
        use_calibration=not args.no_calibration,
    )

