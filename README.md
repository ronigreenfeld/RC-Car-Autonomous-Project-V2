# Real-Time Autonomous Control of RC Cars (Ex4: The Amazing Race)

An end-to-end, real-time autonomous driving framework for a mini WiFi FPV RC car, built under the **KISS** (Keep It Simple, Stupid) principle using pure Python (`OpenCV`, `NumPy`, `FastAPI`, `Uvicorn`).

See [ARCHITECTURE.md](ARCHITECTURE.md) for system diagrams, pipeline stages, and parameter tables, and [AUDIT_REPORT.md](AUDIT_REPORT.md) for the engineering audit report.

---

## 1. Problem Statement

Given a continuous First-Person View (FPV) RTSP video feed (`640×360 @ 25 FPS`, `~200 ms` end-to-end latency) from a mini RC car, implement a **real-time, closed-loop autonomous control system** ("no human in the loop") that completes **as many laps as possible within 60 seconds** while staying strictly inside the track boundaries.

---

## 2. Implemented System Modules

1. **Real-Time Vision & Control Core (`src/vision_core.py`)**
   * **3-Surface Polarity Detection:** Supports `white_on_dark` (asphalt), `black_on_white` (white Bristol mat, locked once acquired in live mode via `lock_white_polarity=True`), and `black_on_pink` (pink vinyl mat via CIELAB `A >= 142`, `A - B >= 16`, `L >= 55`).
   * **Expanded Metric BEV (`400×251`, `k = 1.25`, `y_bot = 0.96`):** Preserves the A4-calibrated `3.91×` perspective ratio and isotropic `1/880 m/px` scale, with an eroded `valid_bev_mask` excluding out-of-FOV black triangles from all masks and raycasts.
   * **Glare-Immune Border/Dash Separation & Forward Chaining:** Uses `7×7` elliptical closing strictly for connected-component classification (bridging glare cracks without distorting dash/edge geometry), dual-border raycasting with an arch-closing guard, bottom-seed forward-only dash chaining (`cy <= curr_y + 2.0`, `_segment_crosses_wall`), 5-dash steering polynomial fitting, and geometric unit tangent projection for near-horizontal hairpins.
   * **Strict 3-Layer Steering Controller:**
     1. Asymmetric physical **Pure Pursuit** from the rear axle (`wheelbase = 0.040 m`, `blind_spot = 0.0755 m`, `25 cm` R / `36 cm` L diameters, `steer_gain = 1.25`) + $C^1$-smooth progressive boost (`alpha = 3.0` above `|s| = 0.50`) + fast-attack / slow-release lookahead EMA (`0.80 / 0.22`).
     2. **Derivative Damping** (`kd_cte = 6.5`, clamped `±14%`).
     3. **Lowest-Observed-Row Virtual Bumper** (`y in [0.85·bh, 0.96·bh]`, zero downward extrapolation, `±18%`, suppressed during Wall-Hold).
   * **Unified Wall-Hold & Frame-1 `TRACK LOST` Safety:** Holds sharp-turn steering during brief blind hairpin sweeps (`40`-frame cap when on-surface with clear wall `walls_px >= 800` or `>= 2` edges; `20`-frame cap otherwise) before expiring into `TRACK LOST (speed = 0.0%)`. Off-surface loss (wood table / gray floor) stops immediately on Frame 1.

2. **Legacy & Realistic Sim-to-Real Simulators (`src/simulator.py`, `src/realistic_sim.py`, `run_sim.py`)**
   * **Legacy Tracks (`[1]–[3]`):** `lab` (dark asphalt), `original` (dark asphalt S-bend), `white` (white mat, symmetric bicycle model, `0 ms` latency).
   * **Realistic Sim-to-Real Tracks (`[4]–[5]`):** `pink_realistic` (`black_on_pink`) and `white_realistic` (`black_on_white`) sharing a unified C-shaped track geometry with tight U-turns and adjacent parallel lanes, running `VisionConfig.for_live_camera()`, asymmetric `RealisticVehicle` (`25/36 cm` radii, servo slew, inertia), `200 ms` (`5`-frame) FIFO latency at `25 FPS`, `[D]` CW/CCW direction toggle, and `[X]` `1x/2x` playback speed.

3. **KISS Web Dashboard (`src/app.py`)**
   * Three top-level mode tabs: **Live Drive** (`live:manual` WebSocket + `live:auto` with live `Speed Cap` slider, default `16%`, `live_corner_floor = 14.0%`, `SPACE` E-Stop), **Simulator** (`[1]–[5]`, `CW/CCW`, `1x/2x`), and **Recorded Video** (local `data/` replay + browser `.mp4` upload via `/api/upload_video`).
   * SVG cockpit gauges, F1 start lights & audio (`M` mute), 60s progress bar, snapshot (`C`), and downloadable run artifacts (`raw.mp4`, `overlay.mp4`, `telemetry.csv`, `snapshot.jpg`, `rc_run_artifacts.zip`).

4. **Physical WiFi FPV Hardware & Unified Calibration (`src/hardware/`, `calibrate.py`, `manual_drive.py`)**
   * Thread-safe 16-byte UDP controller (`40 Hz` heartbeat, fail-safe stop, consecutive `OSError` guard) + ultra-low-latency FFmpeg `yuv420p` RTSP stream (`nobuffer+discardcorrupt`, `-reorder_queue_size 0`).
   * **`calibrate.py`** interactive 4-module car calibration suite (servo trim, slow kinematic radii + optional fast lateral slip check, both-lock stall floor, A4 IPM visual BEV confirmation) saved to gitignored `car_calibration.json` via the central clamped loader `src/hardware/calibration.py`.

5. **CLI Runners & Automated Tests**
   * `run_sim.py`: Interactive GUI (`SPACE`, `N`, `1–5`, `D`, `X`, `R`, `Q/ESC`) and `--headless` 60s benchmark runner.
   * `run_video.py`: Offline FPV `.mp4` overlay & telemetry exporter.
   * `tests/test_system.py`: **42 automated unit & FastAPI integration tests** (100% isolated from local `car_calibration.json`).

---

## 3. Quick Start

```powershell
# Install dependencies
pip install -r requirements.txt

# 1. Launch the KISS Web Dashboard (http://localhost:8000)
python -m src.app

# 2. Calibrate a physical car (Modules 1-4; add --dry-run to test offline)
python calibrate.py

# 3. Run the simulator (legacy: lab | original | white; realistic: --realistic --track pink_realistic | white_realistic)
python run_sim.py --track pink_realistic --realistic --direction cw

# 4. Run a 60s headless realistic benchmark
python run_sim.py --track pink_realistic --realistic --headless --duration 60

# 5. Process a recorded FPV video
python run_video.py --video data\original.mp4

# 6. Run automated unit & integration tests (42 tests)
python -m unittest tests/test_system.py -v
```

---

## 4. Repository Structure

```text
.
├── README.md                   # Project overview & quick start
├── ARCHITECTURE.md             # System diagrams, 6-stage pipeline & parameter tables
├── AUDIT_REPORT.md             # Engineering code audit & prioritized risk register
├── requirements.txt            # Minimal Python dependencies
├── calibrate.py                # Unified 4-module interactive car calibration CLI
├── run_sim.py                  # Legacy & Realistic Sim-to-Real simulator CLI runner
├── run_video.py                # Recorded FPV video overlay & telemetry exporter
├── manual_drive.py             # Standalone Hold-to-Drive manual controller
├── docs/
│   ├── SRS.md                  # Software Requirements Specification
│   ├── SIMULATION_REVIEW.md    # Legacy & Realistic Sim-to-Real design review
│   ├── TESTING_STRATEGY.md     # Verification pyramid, 42 tests & 7-track benchmarks
│   └── HARDWARE_INTERFACE.md   # WiFi UDP protocol, RTSP stream & calibration guide
├── src/
│   ├── vision_core.py          # 6-stage BEV vision, 3-layer steering & Wall-Hold safety
│   ├── simulator.py            # Legacy RCVehicle kinematics & 3 procedural tracks
│   ├── realistic_sim.py        # Realistic Sim-to-Real tracks, 200 ms FIFO & Virtual A4
│   ├── app.py                  # FastAPI + MJPEG 3-tab Web Dashboard
│   └── hardware/               # Physical WiFi FPV RC car interface
│       ├── car_config.py       # Network, UDP protocol & default car geometry
│       ├── calibration.py      # Central clamped JSON calibration & profile loader
│       ├── car_control.py      # Thread-safe UDP CarController (40 Hz heartbeat)
│       └── video_stream.py     # Low-latency FFmpeg yuv420p RTSP VideoStream
├── tests/
│   └── test_system.py          # 42 automated unit & FastAPI integration tests
├── data/                       # Recorded FPV videos & milestones (local, gitignored)
└── runs/                       # Generated raw.mp4, overlay.mp4, telemetry.csv (gitignored)
```
