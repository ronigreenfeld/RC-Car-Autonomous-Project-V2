# Autonomous RC Car Platform — V2 Expansion

> **Built on top of [Real-Time Autonomous Control of RC Cars (V1 / Assignment 4)](https://github.com/ronigreenfeld/Real-time-Autonomous-Control-of-RC-cars)**
>
> V1 established the real-time FPV monocular lane-following pipeline (BEV + Pure Pursuit), UDP Wi-Fi car control, multi-surface FPV simulator, and GT7/F1 Pit-Wall dashboard. **V2 extends that foundation** — while preserving strictly **`0` diff** in V1's core files (`src/vision_core.py`, `src/hardware/*`, `src/realistic_sim.py`, `src/static/styles.css`) — into a multi-sensor autonomous driving, perception, planning, and race-officiating platform.
>
> For full V1 background, hardware calibration, and Assignment 4 demos, see the [V1 Repository](https://github.com/ronigreenfeld/Real-time-Autonomous-Control-of-RC-cars).

---

## Live Demonstrations (V2 Capabilities)

### 1. Autonomous Overhead Driving — Forward (`D`) & Reverse (`R`)
External overhead USB camera with ArUco homography, Solo FG-Only tracking, mechanical `D`/`R` gear shifting, and an independent 20 ms safety watchdog. All clips below play at **true 1.0× real-time speed**.

![Overhead Autonomous Drive Forward D (1.0x Real-Time)](docs/media/v2_overhead_forward_d.gif)

- **Forward (`D`) — 4 consecutive laps, 0 off-track fouls:** [Watch real-time MP4 (`v2_overhead_forward_d.mp4`)](docs/media/v2_overhead_forward_d.mp4)
- **Reverse (`R`) — 3 consecutive reverse laps, 0 off-track fouls:** [Watch real-time MP4 (`v2_overhead_reverse_r.mp4`)](docs/media/v2_overhead_reverse_r.mp4) — Ackermann reverse steering inversion, distance-anchored heading fusion, and speed-gated steering-drag compensation.

### 2. Playmobil Pedestrian Detection & Yield-to-Pedestrian AEB
Real CPU-only **`yolo11n-seg-480.onnx`** instance segmentation running asynchronously on the FPV feed with feet-in-corridor BEV projection and strict safety priority (`E-STOP > AEB > ACC > Overtake > Lane Keeping`).

| Live Pedestrian AEB Run (`SLOWING -> YIELD STOP 0%`) | Peak Detection Frame (`PED 0.84` + `SIDE` Awareness) |
| :---: | :---: |
| ![Live Pedestrian AEB GIF](docs/media/v2_pedestrian_aeb_live.gif) | ![Live Pedestrian AEB Still](docs/media/v2_pedestrian_aeb_live.jpg) |

- **Corridor-Aware Gating (No False Braking on Off-Track Figures):** Notice in the right frame how **`PED 0.84`** (Playmobil figure standing inside the forward red corridor) triggers an immediate **`YIELD: PEDESTRIAN | AEB STOP: 0%`**, whereas off-corridor figures — **`PED 0.45 (SIDE)`** on the right and **`PED 0.87 (SIDE)`** beside the mat — are still detected and rendered in muted cyan for awareness **without** causing false stops.

### 3. Hybrid Obstacle Detection & Adaptive Overtaking
2-layer CPU-only obstacle detector (zero-extra-cost YOLO non-person classes + color-agnostic `CIE Lab` road-anomaly segmentation with strict `person`/`lead_vehicle` mask exclusion) paired with a 1D multi-obstacle free-space gap planner (`LEFT` / `RIGHT` / internal-gap threading / `BLOCKED`).

| 1. Cone Detection & Pass Decision (`OBS` + `OVT: PASS LEFT`) | 2. Cleared Cones & Re-Centering (`OVT: RETURN TO CENTER`) |
| :---: | :---: |
| ![Live Obstacle Detection and Shift](docs/media/v2_obstacle_detect_shift.jpg) | ![Live Obstacle Return to Center](docs/media/v2_obstacle_return_center.jpg) |

### 4. Lead-Vehicle Detection & Adaptive Cruise Control (ACC)
Zero-extra-cost YOLO vehicle detection + rear-marker lock (red taillights in sim, royal-blue underglow LED pair on the physical lead car) feeding a smooth continuous PI gap controller (`CRUISE` / `FOLLOW` / `STOP_AND_GO`). The live frame below shows both the **`LEAD 0.53`** lock overlay on the lead RC car and the active **`ACC: FOLLOW 83%`** speed modulation banner.

![Live Lead-Vehicle ACC with LEAD Overlay](docs/media/v2_lead_acc_live.jpg)

### 5. Unified Dual-Pipeline Scenario Simulator
Single Frenet `(s, d)` scenario engine driving **both** `SIM · FPV ONLY` (wrapping V1's `realistic_sim.py` externally with `0` diff) and `SIM · OVERHEAD + FPV` (synchronized top-down + nose-mounted FPV PiP at `~0.33 ms/frame` CPU). Each panel below shows the simulator running live with our real perception & planning overlays active — zero ground-truth cheating:

![Unified Dual-Pipeline Scenario Simulator with Live Overlays](docs/media/v2_unified_simulator.jpg)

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
| **Unified Scenario Simulator (`src/sim_scenarios/*`)** | **New in V2** | 6 deterministic presets (`clean`, `pedestrian_crossing`, `static_obstacles`, `lead_vehicle`, static `parking_bay` geometry marker, `mixed_traffic`) with real Playmobil/cone/car RGBA sprites. |
| **Perception (`src/perception/*`)** | **New in V2** | Async ONNX `yolo11n-seg-480.onnx` worker, `PedestrianAebGate`, `HybridObstacleDetector`, and `LeadVehicleDetector`. |
| **Planning (`src/planning/*`)** | **New in V2** | `AdaptiveOvertakePlanner` (1D free-space gap analysis + road-anchored clearance) and `AccPlanner` (continuous PI gap control + stop-and-go). |

---

## Quick Start

**Prerequisites:** Python `3.10+` (CPU-only; no GPU or PyTorch required at runtime).

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/ronigreenfeld/RC-Car-Autonomous-Project-V2.git
cd RC-Car-Autonomous-Project-V2
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
# source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Optional: Export `yolo11n-seg-480.onnx` (One-Time Setup for Pedestrian AEB)
Runtime perception uses lightweight CPU-only `onnxruntime`. Place `yolo11n-seg-480.onnx` under `models/`, or generate it once (requires a one-time `pip install ultralytics` in your setup environment):
```bash
pip install ultralytics
python -m src.perception.export_model
```
*(If the ONNX file is absent, the app starts normally and degrades gracefully with YOLO perception marked unavailable.)*

### 3. Run the Pit-Wall Web Server
```bash
python -m src.app
```
Open **`http://localhost:8000`** in your browser:

- **Try Immediately Without Hardware (Simulators):**
  - **FPV Drive -> Simulator:** Choose a surface (`Pink` / `White` / `Dark`) and a scenario (`Pedestrian Crossing`, `Static Obstacles`, `Lead Vehicle`, or `Mixed Traffic`), then press **`START`** (`Enter`).
  - **Overhead Drive -> Simulator:** Switch between Drive (**`D`**) and Reverse (**`R`**) gear, pick a scenario, and press **`START`** (`Enter`).
- **Run on Physical Hardware (Live):**
  - Connect to the RC car's Wi-Fi network (and plug in the overhead USB camera if using Overhead Drive / Smart Referee).
  - Print the 4 ArUco corner markers via `python tools/generate_aruco_corners.py` (`DICT_4X4_50`, IDs `0–3`), run the 4-step calibration in the **Smart Referee** tab, then drive autonomously from **FPV Drive** or **Overhead Drive**.

### 4. Run the Verification Suite
```bash
python -m unittest discover -s tests -v
```
Current verification status: **`210 / 210` tests passing** (`test_system.py`, `test_referee.py`, `test_overhead_drive.py`, `test_sim_scenarios.py`, `test_pedestrian_aeb.py`, `test_obstacle_overtake.py`, `test_lead_vehicle_acc.py`). *(ONNX-backed perception tests skip cleanly if `models/yolo11n-seg-480.onnx` has not been exported yet.)*

---

## Documentation Map

- **[ARCHITECTURE.md](ARCHITECTURE.md)** — Full V2 system architecture, process isolation, control authority, perception/planning priority chain, and V1 zero-diff boundaries.
- **[docs/SRS.md](docs/SRS.md)** — Software Requirements Specification covering V2 functional & safety requirements.
- **[docs/TESTING_STRATEGY.md](docs/TESTING_STRATEGY.md)** — Automated test pyramid (`210` tests), performance budgets, and live-run offline replay methodology.
- **[docs/SIMULATION_REVIEW.md](docs/SIMULATION_REVIEW.md)** — Unified Dual-Pipeline Scenario Simulator design, Frenet adapters, and sim-to-real validation.
- **[docs/HARDWARE_INTERFACE.md](docs/HARDWARE_INTERFACE.md)** — UDP protocol, RTSP FPV stream, USB overhead camera, and `ControlAuthorityLock` arbitration.
- **[specs/](specs/)** — Spec Kit design artifacts (`001`–`006`) tracking each V2 capability from specification to implementation.
