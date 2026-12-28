# Autonomous RC Car Platform — V2 Expansion

> **Built on top of [Real-Time Autonomous Control of RC Cars (V1 / Assignment 4)](https://github.com/ronigreenfeld/Real-time-Autonomous-Control-of-RC-cars)**
>
> V1 established the real-time FPV monocular lane-following pipeline (BEV + Pure Pursuit), UDP Wi-Fi car control, multi-surface FPV simulator, and GT7/F1 Pit-Wall dashboard. **V2 extends that foundation** — while preserving strictly **`0` diff** in V1's core files (`src/vision_core.py`, `src/hardware/*`, `src/realistic_sim.py`, `src/static/styles.css`) — into a multi-sensor autonomous driving, perception, planning, and race-officiating platform.
>
> For full V1 background, hardware calibration, and Assignment 4 demos, see the [V1 Repository](https://github.com/ronigreenfeld/Real-time-Autonomous-Control-of-RC-cars).

---

## Live Demonstrations (V2 Capabilities)

### 1. Autonomous Overhead Driving — Forward (`D`) & Reverse (`R`)
External overhead USB camera with ArUco homography, Solo FG-Only tracking, mechanical `D`/`R` gear shifting, and an independent 20 ms safety watchdog.

![Overhead Autonomous Drive Forward D and Reverse R](docs/media/v2_overhead_drive_d_r.gif)

- **Forward (`D`):** 4 consecutive autonomous laps with **0 off-track fouls** on the physical track mat.
- **Reverse (`R`):** 3 consecutive autonomous reverse laps with **0 off-track fouls** using Ackermann reverse steering inversion, distance-anchored heading fusion, and speed-gated steering-drag compensation.

### 2. Playmobil Pedestrian Detection & Yield-to-Pedestrian AEB
Real CPU-only **`yolo11n-seg-480.onnx`** instance segmentation running asynchronously on the FPV feed with feet-in-corridor BEV projection and strict safety priority (`E-STOP > AEB > Overtake > ACC > Lane Keeping`).

| Live Pedestrian AEB Run (`SLOWING -> YIELD STOP 0%`) | Peak Detection Frame (`PED 0.84` + `AEB STOP: 0%`) |
| :---: | :---: |
| ![Live Pedestrian AEB GIF](docs/media/v2_pedestrian_aeb_live.gif) | ![Live Pedestrian AEB Still](docs/media/v2_pedestrian_aeb_live.jpg) |

### 3. Hybrid Obstacle Detection & Adaptive Overtaking
2-layer CPU-only obstacle detector (zero-extra-cost YOLO non-person classes + color-agnostic `CIE Lab` road-anomaly segmentation with strict `person`/`lead_vehicle` mask exclusion) paired with a 1D multi-obstacle free-space gap planner (`LEFT` / `RIGHT` / internal-gap threading / `BLOCKED`).

![Live Hybrid Obstacle Overtaking](docs/media/v2_obstacle_overtake_live.gif)

### 4. Lead-Vehicle Detection & Adaptive Cruise Control (ACC)
Zero-extra-cost YOLO vehicle detection + rear-marker lock (red taillights in sim, royal-blue underglow LED pair on the physical lead car) feeding a smooth continuous PI gap controller (`CRUISE` / `FOLLOW` / `STOP_AND_GO`).

![Live Lead-Vehicle ACC](docs/media/v2_lead_acc_live.jpg)

### 5. Unified Dual-Pipeline Scenario Simulator
Single Frenet `(s, d)` scenario engine driving **both** `SIM · FPV ONLY` (wrapping V1's `realistic_sim.py` externally with `0` diff) and `SIM · OVERHEAD + FPV` (synchronized top-down + nose-mounted FPV PiP at `~0.33 ms/frame` CPU).

![Unified Dual-Pipeline Scenario Simulator](docs/media/v2_unified_simulator.jpg)

---

## V1 Baseline vs. V2 Expansion

| Component | Origin | Scope & Highlights |
| :--- | :---: | :--- |
| FPV BEV Lane Following (`src/vision_core.py`) | **Inherited (V1)** | Unmodified (`0` diff vs. V1 `main`); remains the sole lane-keeping anchor for FPV Drive. |
| UDP Car Hardware & Calibration (`src/hardware/*`) | **Inherited (V1)** | Unmodified (`0` diff); shared safely via V2's `ControlAuthorityLock` (`FPV_AUTO`, `FPV_MANUAL`, `OVERHEAD_AUTO`). |
| Multi-Surface FPV Sim (`src/realistic_sim.py`) | **Inherited (V1)** | Unmodified (`0` diff); wrapped externally by V2's `RealisticSimAdapter`. |
| Pit-Wall Dark Theme (`src/static/styles.css`) | **Inherited (V1)** | Unmodified (`0` diff); extended cleanly by `src/static/v2_tabs.css` across 3 unified tabs. |
| **Smart Referee (`src/referee/*`)** | **New in V2** | Multiprocessing overhead officiating for Solo & Head-to-Head races, 4-step ArUco calibration, Solo FG-Only distance-transform tracking, lap/sector timing, foul detection, and ZIP exports. |
| **Overhead Drive `D`/`R` (`src/overhead_drive/*`)** | **New in V2** | Closed-loop overhead Pure Pursuit in Drive (`D`) and Reverse (`R`), mechanical gear shifter, 20 ms watchdog, passive FPV PiP + live FPV AEB/Overtake integration. |
| **Unified Scenario Simulator (`src/sim_scenarios/*`)** | **New in V2** | 6 deterministic presets (`clean`, `pedestrian_crossing`, `static_obstacles`, `lead_vehicle`, `parking_bay`, `mixed_traffic`) with real Playmobil/cone/car RGBA sprites. |
| **Perception (`src/perception/*`)** | **New in V2** | Async ONNX `yolo11n-seg-480.onnx` worker, `PedestrianAebGate`, `HybridObstacleDetector`, and `LeadVehicleDetector`. |
| **Planning (`src/planning/*`)** | **New in V2** | `AdaptiveOvertakePlanner` (1D free-space gap analysis + road-anchored clearance) and `AccPlanner` (continuous PI gap control + stop-and-go). |

---

## Quick Start

### 1. Install Dependencies
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Optional: Export `yolo11n-seg-480.onnx` (One-Time Setup)
Runtime perception uses CPU-only `onnxruntime` (no PyTorch required at runtime). Place `yolo11n-seg-480.onnx` under `models/` or generate it once via:
```bash
python -m src.perception.export_model
```
*(If the ONNX file is absent, the app degrades gracefully with perception marked unavailable.)*

### 3. Run the Pit-Wall Web Server
```bash
python -m src.app
```
Open **`http://localhost:8000`** to access all three Pit-Wall tabs:
- **FPV Drive** — Live autonomous/manual control, multi-surface FPV simulator, scenario presets, Pedestrian AEB, Obstacle Overtake, and Lead-Vehicle ACC.
- **Overhead Drive** — Live overhead camera or closed-loop `SIM · OH+FPV`, mechanical `D`/`R` shifter, FPV PiP, Pedestrian AEB, Obstacle Overtake, and ZIP run export.
- **Smart Referee** — Passive Solo / Head-to-Head officiating, 4-step ArUco mat calibration, and race archive export.

### 4. Run the Verification Suite
```bash
python -m unittest discover -s tests -v
```
Current verification status: **`210 / 210` tests passing** (`test_system.py`, `test_referee.py`, `test_overhead_drive.py`, `test_sim_scenarios.py`, `test_pedestrian_aeb.py`, `test_obstacle_overtake.py`, `test_lead_vehicle_acc.py`).

---

## Documentation Map

- **[ARCHITECTURE.md](ARCHITECTURE.md)** — Full V2 system architecture, process isolation, control authority, perception/planning priority chain, and V1 zero-diff boundaries.
- **[docs/SRS.md](docs/SRS.md)** — Software Requirements Specification covering V2 functional & safety requirements.
- **[docs/TESTING_STRATEGY.md](docs/TESTING_STRATEGY.md)** — Automated test pyramid (`210` tests), performance budgets, and live-run offline replay methodology.
- **[docs/SIMULATION_REVIEW.md](docs/SIMULATION_REVIEW.md)** — Unified Dual-Pipeline Scenario Simulator design, Frenet adapters, and sim-to-real validation.
- **[docs/HARDWARE_INTERFACE.md](docs/HARDWARE_INTERFACE.md)** — UDP protocol, RTSP FPV stream, USB overhead camera, and `ControlAuthorityLock` arbitration.
- **[specs/](specs/)** — Spec Kit design artifacts (`001`–`006`) tracking each V2 capability from specification to implementation.
