# Hardware Interface & Calibration Guide

This document describes the physical WiFi FPV RC car protocol, low-latency RTSP ingestion, physical vehicle measurements, and the unified `calibrate.py` calibration workflow.

---

## 1. Network & Protocol Summary (`src/hardware/car_config.py`)

| Subsystem | Parameter | Value |
| :--- | :--- | :--- |
| **Control Transport** | Protocol / Endpoint | 16-byte UDP packets to `172.16.11.1:23458` (configurable) |
| **Control Refresh** | Heartbeat / Dispatch | `40 Hz` background heartbeat + immediate dispatch on update |
| **Fail-Safe** | Watchdog & Error Guard | Atomic `_estop_latched`, `0.5 s` command-age watchdog + `touch_watchdog()` keepalive, `350 ms` manual WS watchdog, consecutive `OSError` guard in `CarController.drive()` |
| **Video Transport** | RTSP / Decoder | `rtsp://172.16.11.1/live/ch00_1` via FFmpeg subprocess (`yuv420p`, UDP default, `640×360 @ 25 FPS`) |
| **Low-Latency Flags** | FFmpeg Options | `-fflags nobuffer+discardcorrupt -flags low_delay -reorder_queue_size 0` + zero-queue latest-frame slot |
| **End-to-End Latency** | Measured Live Lag | `~180–220 ms` (`~5` frames at `25 FPS`) |

---

## 2. Measured Physical Vehicle Geometry

Measured directly on the reference micro-RC chassis with a tape measure and confirmed against live `640×360` frames:

| Physical Property | Measured Value | Config Field |
| :--- | :---: | :--- |
| **Wheelbase** (rear axle to front axle) | `4.0 cm` (`0.040 m`) | `VisionConfig.wheelbase_m` |
| **Camera Blind Spot** (`y_bot = 0.90`) | `8.8 cm` (`0.088 m`) | Base A4 measurement |
| **Camera Blind Spot** (`y_bot = 0.96`) | `7.55 cm` (`0.0755 m`) | `VisionConfig.camera_blind_spot_m` (active live default) |
| **Car Width** (widest rear track) | `3.2 cm` (`0.032 m`) | `RealisticVehicle.car_width_m` |
| **Turning Diameter (Right / Left)** | `25.0 cm` / `36.0 cm` | `min_turn_radius_right_m = 0.125`, `left_m = 0.180` |
| **Neutral Servo Byte** | `0x74` (`116`) | `CarConfig.steering_raw_center` |
| **Live Corner Floor / Straight Cap** | `14.8% (0x93)` / `17.0%` | `live_corner_floor`, `LIVE_SPEED_CAP` (live UI slider + PWM hex display) |

---

## 3. Unified Calibration Workflow (`calibrate.py`)

Run `python calibrate.py` whenever switching cars, surfaces, or camera mounting angles (add `--dry-run` to test without hardware). Before every blocking `input()` prompt, `calibrate.py` calls `stop_throttle()`, and `Ctrl+C` triggers `emergency_stop()`.

```mermaid
flowchart LR
    M1["Module 1<br/>Straight Trim<br/>(steering_trim_raw)"] --> M2["Module 2<br/>Slow Radii + Fast Slip<br/>(R_right, R_left, slip%)"]
    M2 --> M3["Module 3<br/>Both-Lock Stall Floor<br/>(live_corner_floor)"]
    M3 --> M4["Module 4<br/>A4 Sheet IPM Check<br/>(top/bot cx, visual BEV)"]
    M4 --> JSON["car_calibration.json<br/>(gitignored, clamped)"]
```

| Module | CLI Flag | What It Measures | Safety & Validation Guardrails |
| :--- | :--- | :--- | :--- |
| **1. Servo Trim** | `--module 1` | Straight-roll drift at `Wheel = 50%` | Clamped `steering_trim_raw ∈ [-20, 20]` raw counts |
| **2. Turning Radii & Slip** | `--module 2` | Full-right & full-left slow circles (`12%–13%`) + optional fast slip pass (`16%–18%`) | Radii computed strictly from slow `D_slow / 2` (`[0.08, 0.50] m`); `slip_*_pct` stored as diagnostic metadata only |
| **3. Corner Floor** | `--module 3` | Minimum throttle that moves cleanly at **both** full-right (`100%`) and full-left (`0%`) lock | Uses the higher of both directions + recommends `+0.5%–1.0%` battery-sag margin; clamped `[9.0, 15.0]%` |
| **4. A4 IPM Alignment** | `--module 4` | A4 sheet edges at `y = 0.60` and `y = 0.90` (`top_cx`, `bot_cx`) | Checks perspective width ratio (`2.5×–5.0×`) and displays warped BEV preview before saving |

### Profile Management & Clamping (`src/hardware/calibration.py`)
- All JSON loading, profile switching (`car_profiles/`), default fallbacks, and finite-value clamping (`math.isfinite`) live in one central helper: `src/hardware/calibration.py`.
- `car_calibration.json` and `car_profiles/` are listed in `.gitignore` so per-car physical trims never conflict in Git.
- On `src/app.py` startup, the active calibration summary (`profile`, `trim`, `R_right/R_left`, `live_corner_floor`, `custom IPM`) is logged to the console and dashboard status.
- `tests/test_system.py`, `run_sim.py`, and `run_video.py` bypass local calibration files to guarantee deterministic offline behavior.

---

## 4. Standalone Manual Testing

```powershell
# Hold-to-Drive manual check over car WiFi (loads car_calibration.json by default; SPACE = latched E-STOP, E = clear E-STOP)
python manual_drive.py
python manual_drive.py --no-calibration

# Run full interactive calibration (or single module)
python calibrate.py
python calibrate.py --module 1
python calibrate.py --dry-run
```
