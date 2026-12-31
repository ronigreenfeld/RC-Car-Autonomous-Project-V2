# Software Requirements Specification (SRS) — V2 Expansion

> **Baseline Reference:** Core FPV lane-following, hardware UDP protocol, and V1 dashboard requirements are defined in the [V1 / Assignment 4 Repository](https://github.com/ronigreenfeld/Real-time-Autonomous-Control-of-RC-cars). This SRS specifies the **V2 Expansion** requirements implemented in `RC-Car-Autonomous-Project-V2`.

---

## 1. Architectural & Compatibility Requirements

- **REQ-V2-001 (V1 Zero-Diff Core):** `src/vision_core.py`, `src/hardware/*`, `src/realistic_sim.py`, and `src/static/styles.css` MUST maintain `0` diff against the V1 `main` baseline.
- **REQ-V2-002 (Control Authority Arbitration):** Exactly one control source (`FPV_AUTO`, `FPV_MANUAL`, or `OVERHEAD_AUTO`) may hold actuator control at any time via `ControlAuthorityLock`.
- **REQ-V2-003 (100vh Pit-Wall UI Cohesion):** All three workspace tabs (`FPV Drive`, `Overhead Drive`, `Smart Referee`) MUST share the matte-carbon Pit-Wall theme and fit within a `100vh` zero-scroll desktop viewport (`>= 1280×720`) with tab-scoped keyboard shortcuts and MJPEG stream detachment on tab switch.

---

## 2. Smart Referee (`src/referee/`, `specs/001-overhead-smart-referee/`)

- **REQ-REF-001 (Process Isolation):** Overhead camera capture and computer vision MUST run in an isolated child process (`RefereeProcessManager`) to prevent GIL contention with FastAPI/actuation.
- **REQ-REF-002 (4-Step Mat Calibration):** Support empty-track background capture, ArUco `Auto 4C` (plus manual 4-corner fallback) homography to `640×360` top-down space, `Auto Mask` / Magic Wand / Brush road segmentation, and shared finish line + auto-generated `S1–S3` sector gates with persistent named profiles.
- **REQ-REF-003 (Solo & Head-to-Head Officiating):** Track Solo (`FG-Only` with Euclidean distance-transform stroke-thickness filtering) and Head-to-Head (`HSV` roof-sticker + foreground) cars, enforcing sequential sector arming, lap/LPM timing, off-track foul debouncing, and isolated ZIP artifact exports.

---

## 3. Overhead Autonomous Driving (`src/overhead_drive/`, `specs/002-overhead-autonomous-driving/` & `specs/003-overhead-reverse-driving/`)

- **REQ-OD-001 (Shared Overhead Vision):** In `live` mode, `OverheadDriveService` MUST consume read-only `OverheadWorldState` from `RefereeProcessManager` without opening a second USB camera handle.
- **REQ-OD-002 (Forward `D` & Reverse `R` Pure Pursuit):** Support closed-loop autonomous driving in both Drive (`D`) and Reverse (`R`) across `CW`/`CCW` directions, restricting gear shifts and direction flips strictly to stopped states (`IDLE`/`E_STOP`).
- **REQ-OD-003 (20 ms Safety Watchdog):** Guarantee `throttle = 0%, steer = 50%` dispatch within `<= 50 ms` on manual E-STOP (`SPACE`), lost car tracking, or stale overhead feed (`> 250–300 ms`), with automatic recovery from `SAFETY_PAUSE` and latched manual reset for `E_STOP`.
- **REQ-OD-004 (Live FPV PiP & Safety Integration):** In Drive (`D`), ingest non-blocking nose FPV frames via `PassiveFpvRecorder` for live `Pedestrian AEB` and `Obstacle Overtake`; automatically bypass forward FPV perception in Reverse (`R`) (`BYPASSED_R`).

---

## 4. Unified Dual-Pipeline Scenario Simulator (`src/sim_scenarios/`, `specs/004-unified-scenario-simulator/`)

- **REQ-SIM-001 (Dual Pipeline Parity):** Provide a single Frenet `(s, d)` `ScenarioEngine` driving both `SIM · FPV ONLY` (`RealisticSimAdapter`) and `SIM · OVERHEAD + FPV` (`OverheadSimAdapter`).
- **REQ-SIM-002 (Deterministic Presets):** Support `clean` (strict zero-overhead no-op), `pedestrian_crossing`, `static_obstacles`, `lead_vehicle` (`FPV Drive` only), `parking_bay` (static marked roadside stall for simulator geometry/heading-alignment evaluation — no autonomous parking controller), and `mixed_traffic`, allowing scenario changes only while stopped.
- **REQ-SIM-003 (Zero Ground-Truth Cheating):** Perception and planning algorithms MUST NEVER read `ScenarioTickMetrics` or simulator entity ground truth.
- **REQ-SIM-004 (Real-Time CPU Budget):** Scenario stepping + FPV sprite compositing MUST average `< 2.0 ms/frame` on CPU (measured: `~0.33 ms/frame`).

---

## 5. Pedestrian Detection & Yield AEB (`src/perception/`, `specs/004-unified-scenario-simulator/`)

- **REQ-AEB-001 (CPU-Only ONNX Inference):** Detect Playmobil pedestrians strictly from FPV BGR frames using `yolo11n-seg-480.onnx` via `onnxruntime` (no PyTorch runtime dependency), with graceful `available=False` fallback if the model file is absent.
- **REQ-AEB-002 (BEV Corridor & Background Rejection):** Trigger `SLOWING` / `YIELD_STOP` (`0%` speed, `50%` steer, opaque `Speed: 0% (AEB)` HUD override) only when the pedestrian's ground-contact point sits inside the calibrated forward corridor, rejecting background people above the mat horizon.
- **REQ-AEB-003 (Zero Phantom Stops):** Produce `0` false `YIELD_STOP` / `SLOWING` triggers across clean tracks on all 3 FPV themes (`pink`, `white`, `dark`) and `Overhead Drive`.

---

## 6. Hybrid Obstacle Detection & Adaptive Overtaking (`src/perception/`, `src/planning/`, `specs/005-obstacle-detection-overtaking/`)

- **REQ-OVT-001 (2-Layer Hybrid Detection):** Combine zero-extra-cost YOLO non-person/non-vehicle classes with a color-agnostic `CIE Lab` road-anomaly detector (`< 3.0 ms/frame` CPU), strictly excluding `person` and `lead_vehicle` masks and suppressing dark lane dashes/borders.
- **REQ-OVT-002 (1D Free-Space Gap Planner):** Evaluate all in-corridor obstacles in the active longitudinal slice to choose the widest passable gap (`LEFT`, `RIGHT`, or internal gap `>= 0.40` between dual cones), commanding `BLOCKED` (`0%` speed) when no gap is passable.
- **REQ-OVT-003 (Safety Priority & Early Slowdown):** Apply early approach slowdown (`depth >= 0.14`) without commanding `0%` coast stalls on live hardware, respect `Border Guard` to stay on-mat, and always yield to `Pedestrian AEB`.

---

## 7. Lead-Vehicle Following / ACC (`FPV Drive` Only — `src/perception/`, `src/planning/`, `specs/006-lead-vehicle-following/`)

- **REQ-ACC-001 (Swappable Hybrid Lead Detection — `FPV Drive`):** Detect lead vehicles on the `FPV Drive` pipeline via Layer 1 (YOLO COCO vehicle classes) and Layer 2 (red taillights in sim; royal-blue underglow LED pair in live), rejecting overly wide background boxes.
- **REQ-ACC-002 (Continuous Gap Control — `FPV Drive`):** Modulate `FPV Drive` speed smoothly via `AccPlanner` (`CRUISE` / `FOLLOW` / `STOP_AND_GO`) with instant deceleration, rate-limited acceleration recovery, fast integral bleed-off, and `Speed: 0% (ACC)` HUD override on full stop.
- **REQ-ACC-003 (Pure Following Isolation — `FPV Drive`):** Exclude confirmed `lead_vehicle` boxes (with grace window) from `HybridObstacleDetector` and suppress `AdaptiveOvertakePlanner` while following so the ego car never attempts to overtake the lead vehicle.

---

## 8. Out-of-Scope / Deferred Features

- **Autonomous Reverse Parking:** Prototyped and intentionally removed (`not planned`) for V2 due to physical steering-radius vs. compact indoor mat geometry constraints; tracked cleanly as future work. *(Note: the `parking_bay` simulator preset in `Overhead Drive` provides static stall markings for geometry/alignment visualization only, without an autonomous parking controller.)*
