# Software Requirements Specification (SRS)

**Project:** Real-time Autonomous Control of RC Cars (Ex4: The Amazing Race)  
**Version:** 1.0  

---

## 1. Introduction

### 1.1 Purpose
This document defines the functional, performance, interface, and environmental requirements for the end-to-end autonomous FPV RC car control system. It serves as the single source of truth for implementation, simulation, testing, and live demonstration.

### 1.2 Scope
The software processes real-time FPV video from a mini RC car (or a matching FPV simulator), detects the drivable lane, computes steering and throttle commands without human intervention, visualizes telemetry as a live video overlay, and logs synchronized run data.

---

## 2. Functional Requirements

### 2.1 Video Ingestion & Processing
* **FR-1 (Multi-Source Input):** The system shall accept continuous video frames from three interchangeable sources:
  1. Recorded FPV video files (`.mp4` / `.avi`).
  2. The built-in FPV simulator.
  3. Live RC car FPV video stream.
* **FR-2 (Real-Time Processing):** Each frame shall be processed sequentially in real time without blocking the control loop.

### 2.2 Lane Detection & Overlay
* **FR-3 (Lane Boundary & Centerline Detection):** For each frame, the vision module shall identify the track lane boundaries and compute the geometric centerline of the lane.
* **FR-4 (Visual Overlay):** The system shall render an overlay onto the video frame showing:
  * The computed lane centerline clearly marked (e.g., **yellow** line/curve).
  * Real-time control values displayed on screen as `Wheel: XX%` and `Speed: YY%`.

### 2.3 Autonomous Control Computation
* **FR-5 (Control Output Format & Scale):** For every frame, the controller shall compute two normalized percentage values:
  * **Wheel (`0%` – `100%`):** Steering command, where **`50%` = straight ahead**, `< 50%` = steer left (`0%` = full left), and `> 50%` = steer right (`100%` = full right). *(Matches the assignment specification: e.g., `55%` is slightly right of forward.)*
  * **Speed (`0%` – `100%`):** Forward throttle command, where `0%` = stop and `100%` = maximum forward speed. Reverse gear is **not** required.
* **FR-6 (Closed-Loop Actuation):** In Simulation and Live RC Car modes, the computed `(wheel, speed)` commands shall be sent directly to the simulator or vehicle actuator with **no human in the loop**.

### 2.4 Data Logging & Export
* **FR-7 (Run Artifacts):** Every completed run shall automatically save:
  1. **Original Video** (`raw.mp4`) at the source frame rate.
  2. **Overlay Video** (`overlay.mp4`) with the yellow centerline and Wheel/Speed HUD.
  3. **Telemetry CSV** (`telemetry.csv`) containing one row per frame with exact header:
     ```csv
     time,frame,wheel,speed
     ```
     * `time`: Timestamp in seconds (relative to run start, e.g., `0.0333`).
     * `frame`: Zero-based or one-based integer frame index.
     * `wheel`: Steering percentage (`0.0` to `100.0`).
     * `speed`: Speed percentage (`0.0` to `100.0`).

### 2.5 KISS Web Application (Smartphone & Desktop UI)
* **FR-8 (Web Interface):** The system shall provide a lightweight web-based application accessible from any browser (including smartphones on the same network) that allows a non-technical user to:
  * Select the operating mode (Recorded Video / Simulator / Live RC Car).
  * Start and stop a run with a single click.
  * View the live video feed with the real-time overlay.
  * Access and download the generated `raw.mp4`, `overlay.mp4`, and `telemetry.csv`.

---

## 3. Performance Requirements & Success Criteria

* **PR-1 (Pass Criteria):** Complete at least **1 full lap** on the given track in **under 60 seconds** without leaving the lane.
* **PR-2 (Optimization Goal):** Maximize the total number of completed laps within **60 seconds** while staying strictly within the lane boundaries.
* **PR-3 (Real-Time Frame Rate Synchronization):** The control pipeline and CSV logger shall operate at the original video frame rate (e.g., 30 FPS), ensuring per-frame processing latency stays below the frame budget (`< 33 ms` at 30 FPS).
* **PR-4 (Track Generalization):** The vision and control algorithms shall not be hardcoded to a single track layout; they must adapt to unseen track geometries ("the actual track may change").

---

## 4. System & Environmental Requirements

* **SR-1 (Full Autonomy):** Zero human intervention during driving ("no human in the loop"). All perception, decision-making, and actuation run autonomously on the host computer.
* **SR-2 (Simulation Fidelity):** The simulation environment must closely match the physical FPV camera perspective (low mount height, wide FOV, perspective distortion) and mini RC car kinematics (steering radius, acceleration, control latency).
* **SR-3 (KISS Principle & Accessibility):**
  * Single-command startup (e.g., `python app.py`).
  * Minimal, standard Python dependencies (`opencv-python`, `numpy`, `fastapi`/`uvicorn`, `pygame` or similar).
  * Clear documentation so students outside Computer Science can install, run, and test the system effortlessly.

---

## 5. Acceptance & Verification Matrix

| Requirement ID | Verification Method | Success Metric |
| :--- | :--- | :--- |
| FR-3, FR-4 | Visual inspection on real FPV videos | Yellow centerline aligns with track center; Wheel/Speed HUD visible |
| FR-5, FR-7 | Automated CSV & video check | CSV has `time,frame,wheel,speed` matching exact frame count & FPS |
| PR-1, PR-2 | 60-second timed simulation & track runs | >= 1 full lap in < 60s (pass); maximize laps with 0 lane exits |
| PR-3 | Per-frame latency benchmark | Mean processing time < 33 ms/frame (30 FPS capable) |
| FR-8, SR-3 | Fresh-user usability check | Launch via 1 command; operate via browser/smartphone UI |

