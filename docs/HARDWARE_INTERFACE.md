# Hardware Interface & Control Authority — V2 Expansion

> **Baseline Reference:** The physical RC car UDP packet format (`0x80` neutral heartbeat, 40 Hz command loop, 0.5 s command-age watchdog), steering trim/radii calibration (`src/hardware/calibration.py`), and RTSP FPV stream setup are inherited unchanged (`0` diff) from the [V1 / Assignment 4 Repository](https://github.com/ronigreenfeld/Real-time-Autonomous-Control-of-RC-cars). This document covers the **V2 multi-sensor hardware interfaces and safety arbitration**.

---

## 1. Sensor & Actuator Topology

| Interface | Hardware | Owner Process / Module | Role in V2 |
| :--- | :--- | :--- | :--- |
| **UDP Wi-Fi Actuator** | RC Car MCU/ESC (`src/hardware/car_control.py`, V1) | Arbitrated via `SharedCarRegistry` + `ControlAuthorityLock` | Receives `(throttle_pct, steering_pct)` from whichever tab holds exclusive control authority (`FPV_AUTO`, `FPV_MANUAL`, or `OVERHEAD_AUTO`). |
| **Nose FPV Camera** | Car RTSP Stream (`src/hardware/video_stream.py`, V1) | `FPV Drive` loop or `PassiveFpvRecorder` (`Overhead Drive`) | Primary lane/perception input in `FPV Drive`; non-blocking PiP + live AEB/Overtake input in `Overhead Drive` (automatically paused in Reverse `R`). |
| **Overhead USB Camera** | External ceiling/tripod webcam (`usb:0`, `usb:1`, ...) | `RefereeProcessManager` (`src/referee/worker.py`) | Exclusive single-process owner; warps mat via ArUco homography to `640×360` and publishes read-only `OverheadWorldState` to `OverheadDriveService`. |

---

## 2. Control Authority & Safety Guarantees (`src/overhead_drive/authority.py`)

To prevent two tabs or background threads from ever issuing conflicting commands to the RC car:
1. **Exclusive Lock (`ControlAuthorityLock`):**
   - Starting `FPV Drive` (Auto or Manual) acquires `FPV_AUTO` / `FPV_MANUAL`.
   - Starting `Overhead Drive` acquires `OVERHEAD_AUTO`.
   - Attempting to start a second controller while another owns the lock is cleanly rejected without disturbing the active driver.
2. **Pre-Arming Heartbeat:**
   - Connecting `Overhead Drive` in `live` mode pre-arms the shared `CarController` with neutral `0x80` packets before `START` is pressed, eliminating the 2.5 s ESC cold-start delay.
3. **20 ms Independent Watchdog & Lock-Free E-STOP:**
   - Pressing `SPACE` (or calling `/api/overhead_drive/estop`) dispatches `throttle = 0%, steer = 50%` lock-free before acquiring service locks (`< 1 ms` typical, `<= 50 ms` guaranteed), latches `E_STOP`, and releases `ControlAuthorityLock`.
   - During transient `SAFETY_PAUSE` (e.g., temporary car occlusion or stale overhead feed `> 250–300 ms`), the watchdog holds `0%` throttle at `<= 4 Hz` (never flooding UDP) while retaining `OVERHEAD_AUTO` until tracking cleanly recovers.

---

## 3. Overhead Camera Calibration & ArUco Corner Markers

### 3.1 Physical ArUco Corner Markers (`Auto 4C`)
To enable one-click perspective rectification (`Auto 4C`) without manual corner picking, four printed **ArUco fiducial markers** are placed flat at the four outer corners of the track mat:

- **Dictionary:** OpenCV **`DICT_4X4_50`**
- **Corner Layout (Clockwise from Top-Left):**

| Marker ID | Mat Corner | Role |
| :---: | :--- | :--- |
| **`0`** | Top-Left (`TL`) | Upper-left homography anchor |
| **`1`** | Top-Right (`TR`) | Upper-right homography anchor |
| **`2`** | Bottom-Right (`BR`) | Lower-right homography anchor |
| **`3`** | Bottom-Left (`BL`) | Lower-left homography anchor |

- **Padded Homography (`14%` outer margin):** `compute_padded_homography()` maps the 4 detected marker corners into a padded `640×360` top-down canvas so a car that drifts off-track remains visible inside the warped frame instead of being clipped.
- **Placement Tips:** Generate printable markers directly with `python tools/generate_aruco_corners.py`, print with a crisp white quiet border (`~6–8 cm` square), tape flat outside the painted lane borders so they never occlude the road, and keep them evenly lit. If any marker is obscured, **`Pick 4 Manual`** provides an immediate 4-click fallback (`TL -> TR -> BR -> BL`).

### 3.2 4-Step Calibration Wizard (`Smart Referee` Tab)
1. `Capture Empty Track` — Reference LAB background for `Solo FG-Only` subtraction.
2. `Auto 4C` (ArUco `DICT_4X4_50`, IDs `0–3`) or `Pick 4 Manual` — Perspective homography to `640×360`.
3. `Auto Mask` / `Wand` / `Brush` — Road surface segmentation + automatic centerline extraction.
4. `Draw Finish Line` — Shared checkered finish line + auto-placed `S1–S3` sector gates.

Profiles are persisted locally under `runs/referee/profiles/` and auto-loaded when connecting `Overhead Drive` in `live` mode.
