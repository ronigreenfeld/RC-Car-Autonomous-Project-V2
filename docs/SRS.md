# Software Requirements Specification (SRS)

**Project:** Real-time Autonomous Control of RC Cars (Ex4: The Amazing Race)  
**Version:** 1.6  

---

## 1. Introduction

### 1.1 Purpose
This document defines the functional, performance, interface, and environmental requirements for the autonomous FPV RC car control system. It serves as the reference for implementation, simulation, testing, and live demonstration.

### 1.2 Scope
The system processes real-time FPV video from a mini RC car or a calibrated FPV simulator, detects the drivable lane and dashed centerline across both dark-asphalt and white-mat track surfaces, computes autonomous steering and throttle commands, renders a live telemetry overlay, and exports synchronized run artifacts.

---

## 2. Functional Requirements

### 2.1 Video Ingestion & Processing
* **FR-1 (Multi-Source Input):** The vision/control core shall accept continuous BGR video frames from interchangeable sources:
  1. Recorded FPV video files (`.mp4` / `.avi`) in `data/`.
  2. The built-in FPV simulator (3 selectable tracks: Lab Mat, Original Track, and Track 3 White/Black).
  3. Live RC car FPV video stream (`src/hardware/video_stream.py` + `src/hardware/car_control.py`, documented in `docs/HARDWARE_INTERFACE.md`).
* **FR-2 (Real-Time Processing):** Each frame shall be processed sequentially in real time without blocking the control loop or web server.

### 2.2 Lane Detection & Overlay
* **FR-3 (Rolling Polarity, Raycast Borders & Bidirectional Dash Fusion):** The vision module shall continuously adapt between `white_on_dark` and `black_on_white` (via a 15-frame hysteresis window), track continuous left/right road borders via wall raycasting (`black_on_white`) with anti-border-swap protection, gate chained centerline dashes inside the road corridor, cross-validate borders and dashes by confidence, and fit a smooth lane trajectory.
* **FR-4 (Visual Overlay):** The system shall render an overlay onto each frame showing:
  * Translucent road-surface layer, continuous road-border curves (cyan), chained centerline dashes (magenta), fitted centerline curve (yellow), steering lookahead target (orange), and braking lookahead target with connecting line (green).
  * Real-time control values displayed on screen as `Wheel: XX%` and `Speed: YY%`.

### 2.3 Autonomous Control Computation
* **FR-5 (Control Output Format & Scale):** For every frame, the controller shall output two normalized percentage values:
  * **Wheel (`0%` – `100%`):** Steering command, where **`50%` = straight ahead**, `< 50%` = steer left (`0%` = full left), and `> 50%` = steer right (`100%` = full right).
  * **Speed (`0%` – `100%`):** Forward throttle command (`0%` = stop, `100%` = max forward speed; reverse is not required).
* **FR-6 (Closed-Loop Actuation):** In Simulation and Live RC Car modes, computed `(wheel, speed)` commands shall drive the vehicle with **no human in the loop**.

### 2.4 Data Logging & Export
* **FR-7 (Run Artifacts):** Every completed run shall automatically save:
  1. **Original Video** (`raw.mp4`) at the source frame rate.
  2. **Overlay Video** (`overlay.mp4`) with the detected centerline and Wheel/Speed HUD.
  3. **Telemetry CSV** (`telemetry.csv`) containing one row per frame with exact header:
     ```csv
     time,frame,wheel,speed
     ```
     * `time`: Elapsed timestamp in seconds from run start.
     * `frame`: Zero-based integer frame index.
     * `wheel`: Steering percentage (`0.0` to `100.0`).
     * `speed`: Speed percentage (`0.0` to `100.0`).

### 2.5 KISS Web Application (Smartphone & Desktop UI)
* **FR-8 (Web Interface):** The system shall provide a lightweight FastAPI web dashboard (`python -m src.app`, port `8000`) accessible from desktop and mobile browsers to:
  * Select the operating mode from the browser dropdown (3 Simulator tracks and Live RC Car Manual/Autonomous; recorded `.mp4` videos in `data/` are supported via `run_video.py` and the `/api/mode` backend endpoint).
  * Start, restart (`R`), pause/resume (Simulator & Video), stop, or trigger Emergency Stop (`SPACE` in Live modes), with an F1 3-2-1-GO start countdown (`M` mute) and 60s progress bar.
  * Drive manually over a low-latency WebSocket (`/ws/manual`, `W/A/S/D` or touch pad with a `350 ms` server watchdog) with independent `Manual Speed` (`10%–100%`, default `40%`) and toggleable real-time Vision Overlay, or run Live Autonomous mode with an adjustable `Speed Cap` (`5%–40%`, default `16%`), two-stage corner throttle, `0.35 s` `TRACK LOST` auto-stop, and stale-frame safety stop.
  * View the live MJPEG stream, SVG cockpit gauges, RTSP status, and real-time telemetry (`Wheel`, `Speed`, `Laps`, `Off-Track`, `Time`).
  * Capture instant snapshots (`snapshot.jpg`) and download `raw.mp4`, `overlay.mp4`, `telemetry.csv`, `snapshot.jpg`, or a bundled archive (`rc_run_artifacts.zip` via `/download/all.zip`).

---

## 3. Performance Requirements & Success Criteria

* **PR-1 (Pass Criteria):** Complete at least **1 full lap** in **under 60 seconds** without leaving the lane.
* **PR-2 (Optimization Goal):** Maximize completed laps within **60 seconds** while minimizing off-track foul events (`off_track_events`) and off-track frames (`off_track_frames`).
* **PR-3 (Real-Time Frame Rate Synchronization):** Per-frame vision/control latency must stay strictly below the frame budget (`< 33 ms` at 30 FPS / `< 40 ms` at 25 FPS).
* **PR-4 (Track Generalization):** Vision and control logic shall not be hardcoded to a single track layout or color polarity; it must generalize across unseen track geometries and both dark-road and white-mat surfaces.

---

## 4. System & Environmental Requirements

* **SR-1 (Full Autonomy):** Zero human intervention during driving ("no human in the loop").
* **SR-2 (Simulation Fidelity):** The simulator shall model low-angle wide-FOV perspective projection, Ackermann bicycle kinematics, motor lag, and realistic RC servo dynamics (EMA filtering, slew-rate limit, deadband, and steering noise).
* **SR-3 (KISS Principle & Accessibility):**
  * Single-command launch (`python -m src.app` for Web UI, `python run_sim.py` for CLI simulator).
  * Minimal standard Python dependencies (`opencv-python`, `numpy`, `fastapi`, `uvicorn`, `websockets`, `imageio-ffmpeg`).
  * Concise documentation usable by non-CS students.

---

## 5. Acceptance & Verification Matrix

| Requirement ID | Verification Method | Success Metric |
| :--- | :--- | :--- |
| FR-3, FR-4 | Visual inspection on dark-asphalt & white-mat FPV videos | Correct auto-polarity; yellow centerline tracks dashes; Wheel/Speed HUD visible |
| FR-5, FR-7 | Automated CSV & video check (`tests/test_system.py`) | CSV matches `time,frame,wheel,speed` schema and source frame count |
| PR-1, PR-2 | 60-second headless simulator runs (`run_sim.py`) | $\ge 1$ lap in 60s; `0` off-track fouls across Lab Mat, Original, and Track 3 (White/Black) |
| PR-3 | Per-frame latency benchmark | Mean vision time `< 15 ms/frame` (well under 33–40 ms budget) |
| FR-8, SR-3 | Web API integration tests & browser check | Launch via `python -m src.app`; operate and download artifacts via browser |
