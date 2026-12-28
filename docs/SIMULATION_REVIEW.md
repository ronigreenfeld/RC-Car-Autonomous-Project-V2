# Simulation Review & Sim-to-Real Architecture

This document reviews relevant external autonomous-driving simulators against our Ex4 project constraints, documents our single custom **Realistic Sim-to-Real Testbench** (`src/realistic_sim.py`), and summarizes empirical Sim-to-Real validation results and known limitations.

---

## 1. Related Simulations Technical Review (Comparative Analysis)

Before consolidating on a custom testbench, we evaluated three established open-source simulators that could theoretically be used for vision-based autonomous lane following: **DonkeyCar (`gym-donkeycar`)**, **Duckietown (`gym-duckietown`)**, and **CARLA**.

| Simulator | Engine & Dependencies | Vehicle Kinematics | Custom Mat & Lighting Fidelity | Latency & Fault Determinism | Student Laptop KISS Setup |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **DonkeyCar** (`gym-donkeycar`) | Unity (`sdsandbox`) + OS-specific binary, TCP/JSON (`9091`) / Gym API | Front-steered RC (`steering` `-1..1`, `throttle`) | Requires Unity scene editing & binary rebuilds for custom mats/CIELAB | Harder to inject exact `200 ms` FIFO, asymmetric radii & `seed=42` CV faults | Medium–Heavy (platform Unity binaries, friction in headless `unittest`) |
| **Duckietown** (`gym-duckietown`) | Python + OpenGL (`Pyglet`), Gym API, `YAML` tile maps | **Differential-drive** (independent L/R wheel speeds) | Discrete square Duckietown tiles + lens distortion / domain randomization | Built-in domain randomization; no Ackermann asymmetric radii | Medium (requires OpenGL display context: `Xvfb`/`freeglut` for headless Linux/CI and GPU/OpenGL drivers on Windows; heavier than pure NumPy/OpenCV) |
| **CARLA** | Unreal Engine 4 (`UE 4.26`) + Python API | Full-scale urban vehicles | Full-scale city roads (not a `4 cm` car on a floor mat) | High-fidelity sensors, overkill for 1:64 indoor mat | Heavy (dedicated GPU `6–8 GB` VRAM, tens of GB disk) |
| **Ours** (`src/realistic_sim.py`) | Pure Python (`OpenCV`, `NumPy`) — zero extra deps | Asymmetric Ackermann (`R_R=0.125 m`, `R_L=0.180 m`, servo slew, inertia) | Exact C-track + 3 polarities (`pink`/`white`/`dark`) + calibrated CIELAB `dim`/`uneven` | Exact `200 ms` (`5`-frame) FIFO + deterministic `seed=42` fault bursts | **KISS** (`pip install -r requirements.txt`, runs in `unittest` & Web UI) |

### External Simulator Trade-Offs
- **DonkeyCar (`gym-donkeycar`):** Unity-based (`sdsandbox`) simulator exposing a TCP/JSON (port `9091`) and Gymnasium API that accepts `steering` (`-1..1`) and `throttle` for an FPV RC car; it is technically usable with a classic OpenCV pipeline even though the DonkeyCar ecosystem centers on Behavioral Cloning and RL. However, recreating our exact physical mat (tight 180° U-turns, adjacent parallel return lanes, and room background) and CIELAB lighting requires Unity scene editing and rebuilding binaries, it is harder to replicate our exact `200 ms` FIFO delay, asymmetric `25 cm / 36 cm` turning radii, and deterministic `seed=42` vision fault bursts, and OS-specific Unity binaries add setup friction for non-CS students and headless `unittest` suites.
- **Duckietown (`gym-duckietown`):** Python + OpenGL (`Pyglet`) Gym environment with `YAML` tile maps, lens distortion, and domain randomization, explicitly built for miniature indoor lane-following. However, it models **differential-drive** kinematics (independent left/right wheel speeds) rather than front-steered Ackermann kinematics with large asymmetric turning radii, is restricted to discrete square Duckietown tiles rather than continuous custom C-shaped mats across pink/white/dark polarities, and its OpenGL (`Pyglet`) stack requires an OpenGL display context (`Xvfb`/`freeglut` for headless Linux/CI and GPU/OpenGL drivers on Windows), making it heavier than pure NumPy/OpenCV.
- **CARLA:** Unreal Engine 4 (`UE 4.26`) simulator with a Python API designed for full-scale urban autonomous driving. Its full-scale city geometry does not match a `4 cm`-wheelbase mini-RC car positioned centimeters above an indoor floor mat, and it requires a dedicated GPU (`6 GB` VRAM minimum, `8 GB` recommended) plus tens of GB of disk space—directly conflicting with the assignment's lightweight KISS goal.

### Build vs. Buy Verdict
While DonkeyCar or Duckietown could theoretically run an OpenCV lane follower, neither provides exact zero-divergence parity with our physical `1:64` car's asymmetric turning radii, `200 ms` RTSP FIFO latency, three-polarity custom mat geometry, and calibrated CIELAB lighting/fault profiles without heavy external binaries or engine modifications. Building a self-contained pure-Python (`OpenCV`/`NumPy`) testbench that executes the **exact production `VisionConfig.for_live_camera()` controller** directly inside `run_sim.py`, `src/app.py`, and `unittest` delivers higher Sim-to-Real fidelity with minimal KISS dependencies.

---

## 2. Realistic Sim-to-Real Architecture (`src/realistic_sim.py`)

Built directly from real FPV and overhead recordings to reproduce physical live-track failure modes (`200 ms` latency, asymmetric turning radii, tight U-turns, adjacent parallel lanes, and surface-edge transitions) using the exact **`VisionConfig.for_live_camera()`** profile (`400×251` BEV, `k = 1.25`, `y_bot = 0.96`). *(An earlier Phase-1 kinematic prototype with `0 ms` latency was retired once `src/realistic_sim.py` achieved full live-profile parity, leaving a single source of truth.)*

```mermaid
flowchart LR
    ENV["Realistic Track Renderer<br/>pink_realistic / white_realistic / dark_realistic<br/>(640×360 FPV + Room Horizon)"] -->|Frame t| FIFO["200 ms FIFO Delay<br/>(5 frames @ 25 FPS)"]
    FIFO -->|Delayed Frame t-5| VC["VisionConfig.for_live_camera()<br/>LaneController"]
    VC -->|wheel%, speed%| VEH["RealisticVehicle<br/>25 cm R / 36 cm L, Slew 0.20s, Inertia"]
    VEH -->|Pose x,y,θ| ENV
```

![Unified Realistic Simulator Tracks & Stress Profile](media/sim_tracks_comparison.png)
*Identical curved-bend pose across all three controlled A/B polarities (`pink_realistic`, `white_realistic`, `dark_realistic`) plus calibrated `uneven` lighting & deterministic `--faults` (`seed=42`).*

### Key Realistic Fidelity Features
1. **Unified Controlled A/B Track Geometry (`[1] pink_realistic`, `[2] white_realistic`, `[3] dark_realistic`):**
   - All three tracks share the **exact same C-shaped centerline, lane width (`17.2 cm`), tight 180° U-turns (`R = 0.20 m`), and adjacent parallel return-lane spacing** so neighboring lanes genuinely enter the camera FOV and BEV during turns.
   - Only surface appearance and polarity change:
     - `[1] pink_realistic` (`black_on_pink`): pink vinyl mat + wood-grain table surround.
     - `[2] white_realistic` (`black_on_white`): white Bristol paper + lab tile floor surround.
     - `[3] dark_realistic` (`white_on_dark`): dark charcoal asphalt (`L < 95`), white dashed centerline, alternating red/white border curbs + dark-green surround.
   - All three render a yaw-scrolling 360° room panorama above the horizon (`y < 0.56`).
2. **Deterministic 200 ms Latency Pipeline:**
   - Runs at a fixed `25 FPS` (`dt = 0.04 s`) with a configurable `--latency-ms` FIFO buffer (`LatencyQueue`, default `200 ms` = `5` frames).
3. **Physical Asymmetric Vehicle Dynamics (`RealisticVehicle`):**
   - `wheelbase_m = 0.040`, `car_width_m = 0.032`, `camera_blind_spot_m = 0.088` (baseline at `y_bot = 0.90`; automatically shortened to `0.0755 m` along the calibrated pinhole ray by `VisionConfig.for_live_camera()` at expanded `y_bot = 0.96` and forwarded to `RealisticVehicleConfig` by `run_sim.py` / `src/app.py`), `min_turn_radius_right_m = 0.125` (`25 cm` diameter) vs. `min_turn_radius_left_m = 0.180` (`36 cm` diameter).
   - Finite steering servo slew rate (`lock_to_lock_s = 0.20 s`), first-order throttle/coasting inertia (`speed_lag_tau_s = 0.16 s`), `8.5%` throttle deadzone, and video-calibrated physical speed mapping (`14%–18%` throttle).
4. **Directional Start/Finish Gate & Virtual A4 Verification:**
   - Start/finish crossing requires `>= 75%` sequential track waypoint progress in the active direction (`CW` or `CCW`), drawn on the minimap only (never as a black bar across the road surface).
   - Includes a Virtual A4 calibration test verifying that a virtual `21.0 × 29.7 cm` A4 sheet warps to a parallel rectangle in BEV with `< 5%` scale error and `< 3%` parallelism error.

---

## 3. Calibrated Lighting & Fault Injection (`--lighting`, `--faults`, `--glare`)

The renderer includes calibrated CIELAB illumination profiles modeled on real lab recordings (`run_45`–`run_48`) plus deterministic per-seed (`seed=42`) vision faults:

| Lighting Profile | Sim `L_med` | Sim `A_med` | Sim `A - B` | Real Target Reference (`pink_realistic`) |
| :--- | :---: | :---: | :---: | :--- |
| `normal` (default) | `131.0` | `175.0` | `61.0` | `run_45` bright room (`L ≈ 134`) |
| `dim` | `85.0` | `141.0` | `17.0` | `run_46`/`run_47` target (`L ~ 75–95`, `A ~ 139–144`, `A-B ~ 14–18`) |
| `uneven` | `133.0` | `138.0` | `14.0` | `run_48` grazing light (`A_top ≈ 138`, `A-B ≈ 14`) + spatial gradient, dim U-turn shadow, glare patch, and `0.40 s` Auto-Exposure (AE) gain lag (`[0.78, 1.25]`) |

- **Deterministic Fault Injection (`--faults` / `--fault-profile standard --seed 42`):**
  - **Focus blur bursts:** `5–8` frames of `GaussianBlur(7×7, 1.8)` every `110–160` frames.
  - **Border contrast flicker:** `1`-frame contrast washout (`0.42·img + 0.58·mean`) every `95–140` frames.
  - **Top-edge 2-blob noise:** `1–2` frames of spurious dark blobs near extreme top-left/top-right BEV margins every `85–130` frames.
  - **Camera pitch micro-jitter:** smooth `±1.0°` AR(1) optical vertical shift (vehicle physics untouched).
  - **Optional overhead glare (`--glare`):** yaw-modulated fluorescent glare band across the mat.

---

## 4. Empirical Sim-to-Real Validation & Current Benchmark (`60s`, `seed=42`)

Running deterministic stress tests in `src/realistic_sim.py` directly exposed **two real controller bugs** before live track testing:
1. **Cold-start polarity lock under dim/uneven lighting:** `_resolve_polarity()` still had hardcoded pink thresholds (`A >= 145`, `A - B >= 20`) while `_lab_masks()` was already illumination-adaptive—causing `85%–93% TRACK LOST` under `dim` and `uneven` lighting. Aligning `_resolve_polarity()` to the same illumination-adaptive formula dropped `TRACK LOST` to **`0.00%`**.
2. **Missing curb `walls_mask` in `white_on_dark`:** `dark_realistic CW` exposed that `_lab_masks()` returned `walls_mask = None` for `white_on_dark`, capping `Wall-Hold` at `20` frames (`0.80 s`) instead of `40` frames (`1.60 s`) in tight 180° U-turns (`87.47% LOST`, `0` laps). Adding curb/asphalt-rim `walls_mask` detection strictly inside the `white_on_dark` branch (excluding interior white dashes) raised `dark_realistic CW` to **`3` laps, `0` off-track, `0.00% LOST`** with bit-identical results on `pink_realistic` and `white_realistic`.

### Verified 60-Second Headless Benchmark (`200 ms` FIFO, `seed=42`, `run_sim.py` defaults `CAP 16.0% / FLR 14.5%`)

| Track | Direction | Profile | Detected Polarity | Laps | Off-Track (ev / f) | `TRACK LOST %` (f) | `Str \|ΔW\|` | Status |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `pink_realistic` | `CW` | clean | `black_on_pink` | `3` | `0 (0f)` | `0.00% (0f)` | `0.92` | **PASS** |
| `pink_realistic` | `CW` | `combined_stress` (`uneven` + `--faults`) | `black_on_pink` | `2` | `0 (0f)` | `0.00% (0f)` | `1.16` | **PASS** |
| `white_realistic` | `CW` | clean | `black_on_white` | `2` | `0 (0f)` | `0.00% (0f)` | `0.87` | **PASS** |
| `dark_realistic` | `CW` | clean | `white_on_dark` | `3` | `0 (0f)` | `0.00% (0f)` | `0.88` | **PASS** |
| `dark_realistic` | `CCW` | clean | `white_on_dark` | `3` | `0 (0f)` | `0.00% (0f)` | `1.14` | **PASS** |

---

## 5. Known Sim-to-Real Limitations

Four real-world hardware phenomena observed on the physical RC car are **not yet modeled** in `src/realistic_sim.py` and remain validated directly on the physical track:
1. **Discrete UDP PWM Byte Quantization & Gearbox Stiction:** Simulated throttle is continuous rather than quantized to integer UDP bytes (`0x92 = 13.8–14.5%`, `0x93 = 14.6–15.3%`, `0x94 = 15.4–16.1%`), and does not model plastic-gearbox static friction / `0.4–0.5 s` restart pauses after brief `0%` pulses.
2. **LiPo Battery Voltage Sag:** Simulated speed stays constant across `60–90 s` rather than gradually sagging as battery voltage drops.
3. **Stochastic RTSP / Wi-Fi Frame Stalls:** Latency is a fixed `5`-frame (`200 ms`) FIFO without random `100–180 ms` Wi-Fi frame-freeze bursts or variable `dt` jitter.
4. **Printed Mat Decals & Specular Floor Reflections:** The simulated track does not include printed in-island decals (e.g., red/black yield signs) or glossy floor reflections that can introduce false dark strokes.

---

## 6. Interactive & Headless Usage (`run_sim.py` & Web UI)

| Control / Flag | Function |
| :--- | :--- |
| `[1] [2] [3]` | Switch realistic track live: `[1] pink_realistic`, `[2] white_realistic`, `[3] dark_realistic` (resets FIFO & controller state) |
| `[D]` | Toggle `CW` / `CCW` loop direction |
| `[X]` | Toggle `1x` real-time vs. `2x` fast playback speed |
| `[SPACE] / [N] / [R] / [Q]` | Pause/Resume, single-frame step, reset to start/finish, quit |
| `--track {pink_realistic,white_realistic,dark_realistic}` | Select track theme (default: `pink_realistic`) |
| `--lighting {normal,dim,uneven}` / `--faults` / `--glare` / `--seed 42` | Configure lighting, deterministic fault injection, glare, and RNG seed |
| `--headless --duration 60` (`--no-video`) | Run deterministic 60s benchmark and export `raw.mp4`, `overlay.mp4`, `telemetry.csv` |

All 3 realistic tracks, `CW/CCW` direction switching, and `0.5x/1x/2x` playback controls are also integrated into the **Simulator** tab of the FastAPI Web Dashboard (`src/app.py`).
