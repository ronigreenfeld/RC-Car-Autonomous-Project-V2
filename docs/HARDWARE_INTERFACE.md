# Hardware Interface, UDP Control & Low-Latency Video Streaming

**Target Hardware:** Tech FPV Car (mini WiFi FPV RC car with roof-mounted camera AP)  
**Modules:** `src/hardware/car_config.py`, `src/hardware/car_control.py`, `src/hardware/video_stream.py`, `manual_drive.py`

---

## 1. Network & Communication Protocol

| Parameter | Default Value (`CarConfig`) | Description |
| :--- | :--- | :--- |
| **Car IP** | `172.16.11.1` | Car's standalone WiFi access point |
| **RTSP Stream** | `rtsp://172.16.11.1/live/ch00_1` | Live H.264 FPV video stream |
| **UDP Control Port** | `23458` | 16-byte real-time driving packet |
| **Heartbeat Rate** | `40.0 Hz` (`25 ms`) | Background keep-alive to satisfy car watchdog |

### 16-Byte UDP Control Packet
* **Base template:** `ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99`
* `packet[9]` (**Steering** `0x00`–`0xFF`): `0x74` (`116`) = calibrated center (`0°`); `< 0x74` = left; `> 0x74` = right.
* `packet[10]` (**Throttle** `0x00`–`0xFF`): `0x80` (`128`) = stop; `0x81`–`0xFF` = forward; `0x7F`–`0x00` = reverse.
* `packet[14]` (**Checksum**): `packet[9] ^ packet[10] ^ packet[11]`.

> **Hardware Behavior:** The car is stateless and enforces a built-in safety watchdog—if UDP packets stop arriving, the motors automatically cut off.

---

## 2. Layered Software Architecture

1. **`src/hardware/car_config.py` (`CarConfig`):** Single source of truth for network endpoints, UDP offsets, steering geometry (`max_steer_deg = 19.0°`, aligned 1:1 with `VehicleConfig` and `VisionConfig`), raw byte calibration (`steering_raw_center = 0x74`, `steering_raw_min/max`, `throttle_raw_min/stop/max`, `throttle_deadzone_raw`), and axis inversion flags.
2. **`src/hardware/car_control.py` (`CarController`):** Thread-safe UDP controller exposing normalized APIs:
   * `steering_pct` in `[0.0, 100.0]` (`0%` = `-19°`, `50%` = `0°`, `100%` = `+19°`) via piecewise-linear mapping around `steering_raw_center`.
   * `throttle_pct` in `[-100.0, +100.0]` (`0%` = stop, `+100%` = full forward).
   * Angle API: `drive_angle(throttle_pct, steering_deg)` and `set_steering_angle(deg)`.
   * **Instant Dispatch + 40 Hz Heartbeat:** Every command sends a UDP packet immediately (`< 1 ms`), while a background thread refreshes state at 40 Hz.
   * **Fail-Safe:** Context-manager cleanup and `emergency_stop()` transmit 10 repeated stop-and-center packets (`0%`, `50%`) at `30 ms` intervals.
3. **`src/hardware/video_stream.py` (`VideoStream`):** Non-blocking, latest-frame RTSP receiver:
   * Uses a direct **FFmpeg pipe** (via `imageio-ffmpeg`, with automatic OpenCV fallback) configured with `-threads 1`, `-fflags nobuffer`, `-flags low_delay`, `-avioflags direct`, `-max_delay 0`, and `-fps_mode passthrough -flush_packets 1` to eliminate multi-threaded H.264 decoder buffering.
   * Transfers `yuv420p` frames (half the pipe bandwidth of `bgr24`) via zero-copy `readinto()` and converts to BGR using OpenCV SIMD (`COLOR_YUV2BGR_I420`).
   * Maintains a single latest-frame slot (`FramePacket` with `frame`, `frame_id`, `timestamp`, `age_ms`) and auto-reconnects on transient WiFi drops.
   * **Measured Latency:** Reduced from `> 1.0 s` (stock OpenCV `VideoCapture`) to **`~0.21–0.22 s`** on screen (`~0.18–0.19 s` headless in autonomous mode).
4. **`manual_drive.py`:** Standalone Windows Hold-to-Drive manual controller (`GetAsyncKeyState`, layout-independent `W/A/S/D`, focus-loss auto-stop, default `40%` speed with `1`–`9`/`0` presets and `↑`/`↓` or `+`/`-` `±10%` live adjustment, `SPACE` emergency stop).

---

## 3. Integration with `LaneController` & Web Dashboard

* **Web Dashboard (`src/app.py`):** Exposes `live:manual` (low-latency `/ws/manual` WebSocket + `POST /api/manual` fallback, `W/A/S/D` + touch pad, `350 ms` browser watchdog, independent `Manual Speed` `10%–100%` with default `40%`, `1`–`0` presets and `+`/`-` `±10%`, toggleable real-time Vision Overlay) and `live:auto` (closed-loop `LaneController` with a live `Speed Cap` slider `5%–40%`, default `16%`, two-stage corner throttle, `0.35 s` `TRACK LOST` auto-stop, stale-frame safety timeout, `SPACE` Emergency Stop, hardware recording, `snapshot.jpg` capture, and bundled ZIP export `/download/all.zip`).

```python
from src.hardware import CarController, VideoStream
from src.vision_core import LaneController

controller = LaneController()
with CarController() as car, VideoStream(width=640, height=360) as stream:
    last_id = 0
    while True:
        pkt = stream.get_latest_packet()
        if pkt is None or pkt.frame_id == last_id:
            continue
        last_id = pkt.frame_id
        res = controller.process_frame(pkt.frame, draw_overlay=False)
        car.drive(throttle_pct=res.speed, steering_pct=res.wheel)
```

