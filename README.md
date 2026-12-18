# Real-Time Autonomous Control of RC Cars (Ex4: The Amazing Race)

A real-time, closed-loop autonomous driving framework for a mini WiFi FPV RC car (`640×360 @ 25 FPS`, `~200 ms` latency), built under the **KISS** principle in pure Python (`OpenCV`, `NumPy`, `FastAPI`, `Uvicorn`).

* **Full Technical Specification:** [docs/SRS.md](docs/SRS.md) (exact algorithms, thresholds, state machine, API endpoints, and calibration schema)
* **Architecture & Pipeline Notes:** [ARCHITECTURE.md](ARCHITECTURE.md)

---

## Key Verified Capabilities (`63/63` Tests Passing)

* **Illumination-Adaptive Metric BEV Vision (`src/vision_core.py`):**
  * `400×251` metric BEV (`k = 1.25`, `y_bot = 0.96`, `1/880 m/px`) with eroded `valid_bev_mask`.
  * Adaptive CIELAB & blackhat thresholds (`a_min = 133..136`, `ab_min = 10..13`, `bh_thresh = 12..18`) in both `_resolve_polarity()` and `_lab_masks()` supporting `black_on_pink`, `black_on_white` (locked in live mode), and `white_on_dark`.
  * Geometry & noise guards: `7×7` elliptical glare-crack closing, calibrated `min_half_w` (`47.12 px` live) island rejection, per-frame `L ↔ R` border identity swap lock, `3-clique` sign rejection, forward-only wall-bounded dash chaining, and adaptive `LapVar` Blur Gate (`D-term` damping + `d == 0` Wall-Hold blur guard).
* **3-Layer Control & Fail-Safe Wall-Hold (`src/vision_core.py`, `src/app.py`):**
  * Asymmetric rear-axle Pure Pursuit (`R_right = 0.125 m`, `R_left = 0.180 m`, `steer_gain = 1.25`, $C^1$ `alpha = 3.0`), blur-damped CTE `D-term` (`±14%`), and lowest-observed-row Virtual Bumper (`±18%`).
  * Unified Wall-Hold (`|lastW - 50| >= 25%`, `38.0°` slope guard with `h <= 19` cap, `H6` `d == 2` reversal guard, `3`-frame `walls_px < 800` debounce on `40f -> 20f` cap) + immediate Frame-1 `TRACK LOST` (`0.0%` throttle) on off-surface loss or Hold expiry.
  * Horizon-guarded speed planner mapping onto `[live_corner_floor = 14.5%, LIVE_SPEED_CAP]` (default `16%`).
* **Sim-to-Real Stress Simulator (`src/realistic_sim.py`, `run_sim.py`):**
  * `pink_realistic` & `white_realistic` (`CW`/`CCW`, `200 ms` 5-frame FIFO latency, asymmetric kinematics) with calibrated `--lighting {normal,dim,uneven}` (spatial gradient, shadow, glare, `0.40s` AE lag) and deterministic `--faults` (`GaussianBlur` bursts, border flicker, top-edge 2-blob noise, `±1.0°` optical pitch jitter).
* **Hardware Safety & 3-Tab Web Dashboard (`src/hardware/`, `src/app.py`, `calibrate.py`):**
  * Thread-safe `40 Hz` UDP `CarController` (NaN/Inf guards, heartbeat `OSError` neutral reset), FFmpeg low-latency RTSP `VideoStream`, non-blocking E-STOP, 4-module `calibrate.py` -> gitignored `car_calibration.json`, and downloadable run artifacts (`raw.mp4`, `overlay.mp4`, `telemetry.csv`, `rc_run_artifacts.zip`).

---

## Quick Start

```powershell
# Install dependencies
pip install -r requirements.txt

# 1. Launch the FastAPI Web Dashboard (http://localhost:8000)
python -m uvicorn src.app:app --host 0.0.0.0 --port 8000

# 2. Run the Realistic Simulator (with optional --lighting dim|uneven --faults --seed 42)
python run_sim.py --realistic --track pink_realistic --direction cw --lighting uneven --faults --seed 42

# 3. Run a 60s headless stress benchmark (skipping MP4 encoding)
python run_sim.py --realistic --track pink_realistic --direction cw --headless --no-video --duration 60

# 4. Calibrate a physical car (Modules 1-4; add --dry-run to test offline)
python calibrate.py

# 5. Run the full automated unit & integration test suite (63 tests)
python -m unittest tests/test_system.py -v
```

---

## Repository Structure

```text
.
├── README.md                  # Project overview & quick start
├── ARCHITECTURE.md            # High-level architecture & pipeline notes
├── requirements.txt           # Minimal Python dependencies
├── calibrate.py               # 4-module interactive car calibration CLI
├── run_sim.py                 # Legacy & Realistic Sim-to-Real simulator CLI
├── run_video.py               # Offline FPV video overlay & telemetry exporter
├── manual_drive.py            # Standalone Hold-to-Drive manual controller
├── docs/
│   ├── SRS.md                 # Code-faithful Software Requirements Specification (v3.0)
│   ├── SIMULATION_REVIEW.md   # Legacy & Realistic simulator design review
│   ├── TESTING_STRATEGY.md    # Verification pyramid & benchmark matrix
│   └── HARDWARE_INTERFACE.md  # WiFi UDP protocol, RTSP stream & calibration guide
├── src/
│   ├── vision_core.py         # Metric BEV vision, Blur Gate, 3-layer control & Wall-Hold
│   ├── simulator.py           # Legacy RCVehicle kinematics & 3 procedural tracks
│   ├── realistic_sim.py       # Realistic tracks, 200 ms FIFO, dim/uneven lighting & faults
│   ├── app.py                 # FastAPI + MJPEG 3-tab Web Dashboard
│   └── hardware/              # car_config.py, calibration.py, car_control.py, video_stream.py
├── tests/
│   └── test_system.py         # 63 automated unit & FastAPI integration tests
├── data/                      # Local recordings, Golden Suite & reports (gitignored)
└── runs/                      # Generated raw.mp4, overlay.mp4, telemetry.csv (gitignored)
```
