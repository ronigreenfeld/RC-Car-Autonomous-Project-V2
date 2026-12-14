# Simulation Review & Sim-to-Real Architecture

This document summarizes the two simulation tiers in the repository: the **Legacy Kinematic Simulator** (`src/simulator.py`) and the **Realistic Sim-to-Real Testbench** (`src/realistic_sim.py`).

---

## 1. Legacy Kinematic Simulator (`src/simulator.py`)

Provides three fast, deterministic C2-smoothed closed-loop tracks with a symmetric Ackermann bicycle model (`RCVehicle`), `0 ms` latency, and the default `VisionConfig()` (`320×220` BEV, `0.44` horizon):

| Key | Track ID | Surface / Polarity | Layout Highlights |
| :---: | :--- | :--- | :--- |
| `[1]` | `lab` | Dark asphalt (`white_on_dark`) | Lab mat with S-curves and 180° hairpins |
| `[2]` | `original` | Dark asphalt (`white_on_dark`) | Original loop with inner S-bend |
| `[3]` | `white` | White mat (`black_on_white`) | Continuous black borders, dashed black centerline, 9 turns (`<= 100°`) |

All three legacy tracks serve as a permanent regression floor: **60s `--headless` runs must remain at `0` off-track**.

---

## 2. Realistic Sim-to-Real Testbench (`src/realistic_sim.py`)

Built directly from real FPV and overhead recordings to reproduce physical live-track failure modes (`200 ms` latency, asymmetric turning radii, tight U-turns, adjacent parallel lanes, and surface-edge transitions) using the exact **`VisionConfig.for_live_camera()`** profile (`400×251` BEV, `k = 1.25`, `y_bot = 0.96`).

```mermaid
flowchart LR
    ENV["Realistic Track Renderer<br/>pink_realistic / white_realistic<br/>(640×360 FPV + Room Horizon)"] -->|Frame t| FIFO["200 ms FIFO Delay<br/>(5 frames @ 25 FPS)"]
    FIFO -->|Delayed Frame t-5| VC["VisionConfig.for_live_camera()<br/>AutonomousVisionController"]
    VC -->|wheel%, speed%| VEH["RealisticVehicle<br/>25 cm R / 36 cm L, Slew 0.20s, Inertia"]
    VEH -->|Pose x,y,θ| ENV
```

### Key Realistic Fidelity Features
1. **Unified Controlled A/B Track Geometry (`[4] pink_realistic` & `[5] white_realistic`):**
   - Both tracks share the **exact same C-shaped centerline, lane width, tight U-turns, and adjacent parallel return-lane spacing** so neighboring lanes genuinely enter the camera FOV and BEV during turns.
   - Only surface appearance changes: pink vinyl mat + wood table (`black_on_pink`) vs. white Bristol paper + lab floor (`black_on_white`), plus upper room clutter above `y = 0.56`.
2. **Deterministic 200 ms Latency Pipeline:**
   - Runs at a fixed `25 FPS` (`dt = 0.04 s`) with a configurable `--latency-ms` FIFO buffer (default `200 ms` = `5` frames).
3. **Physical Asymmetric Vehicle Dynamics (`RealisticVehicle`):**
   - `wheelbase_m = 0.040`, `car_width_m = 0.032`, `min_turn_radius_right_m = 0.125` (`25 cm` diameter) vs. `min_turn_radius_left_m = 0.180` (`36 cm` diameter).
   - Finite steering servo slew rate (`~0.20 s` lock-to-lock), first-order throttle/coasting inertia, and video-calibrated physical speed mapping (`14%–17%` throttle).
4. **Directional Start/Finish Gate & Virtual A4 Verification:**
   - Start/finish crossing requires `>= 75%` track waypoint progress in the active direction (`CW` or `CCW`), drawn on the minimap (never as a black bar across the road surface).
   - Includes a Virtual A4 calibration test verifying that a virtual A4 sheet placed in front of the simulated camera warps to a parallel rectangle in BEV with `< 5%` scale error and `< 3%` parallelism error.

---

## 3. Interactive & Headless Usage (`run_sim.py` & Web UI)

| Control / Flag | Function |
| :--- | :--- |
| `[1] [2] [3]` | Switch to Legacy tracks (`lab`, `original`, `white`) — resets FIFO & controller state |
| `[4] [5]` | Switch to Realistic tracks (`pink_realistic`, `white_realistic`) with `for_live_camera()` |
| `[D]` | Toggle `CW` / `CCW` direction on realistic tracks |
| `[X]` | Toggle `1x` real-time vs. `2x` fast playback speed |
| `[SPACE] / [N] / [R]` | Pause/Resume, single-frame step, reset car to start/finish |
| `--realistic --headless --duration 60` | Run deterministic 60s benchmark and export `raw.mp4`, `overlay.mp4`, `telemetry.csv` |

All 5 tracks, `CW/CCW` direction switching, and `1x/2x` speed controls are also integrated into the **Simulator** tab of the FastAPI Web Dashboard (`src/app.py`).
