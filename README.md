# Real-Time Autonomous Control of RC Cars (Ex4: The Amazing Race)

A real-time, closed-loop autonomous driving framework for a mini WiFi FPV RC car (`640×360 @ 25 FPS`, `~200 ms` RTSP latency), built under the **KISS** principle in pure Python (`OpenCV`, `NumPy`, `FastAPI`, `Uvicorn`).

* **Full Technical Specification:** [docs/SRS.md](docs/SRS.md) (exact algorithms, thresholds, state machines, API endpoints, and calibration schema)
* **Architecture & Pipeline Guide:** [ARCHITECTURE.md](ARCHITECTURE.md)
* **Hardware Protocol & Calibration:** [docs/HARDWARE_INTERFACE.md](docs/HARDWARE_INTERFACE.md)
* **Testing & Sim-to-Real Benchmarks:** [docs/TESTING_STRATEGY.md](docs/TESTING_STRATEGY.md) | [docs/SIMULATION_REVIEW.md](docs/SIMULATION_REVIEW.md)

---

## 60-Second, 3-Lap Autonomous Driving Demo (Overhead + FPV)

Autonomous closed-loop runs on the physical pink vinyl race track (`CAP 16%`, `live_corner_floor = 14.5%`, `~200 ms` RTSP latency, `~3.0 laps/min`):

| View | Clip (60 s / 3 Laps) | Notes |
|---|---|---|
| **Combined Overhead + FPV** | [demo_60s_3laps_side_by_side.mp4](docs/media/demo_60s_3laps_side_by_side.mp4) | Synchronized 60 s segment from the verified 8-lap milestone pair (`run_45`, `~3 laps/min`) |
| **Overhead Camera** | [demo_60s_3laps_overhead.mp4](docs/media/demo_60s_3laps_overhead.mp4) | External top-down view of the same 60 s, 3-lap sequence |
| **Onboard FPV + Overlay** | [demo_60s_3laps_fpv.mp4](docs/media/demo_60s_3laps_fpv.mp4) | Verified `60.7 s`, 3-lap `0.00% TRACK LOST` run (`run61`, `e25a0d3`) with BEV/Pure-Pursuit HUD |

---

## Key Verified Capabilities (`94/94` Tests Passing)

* **Illumination-Adaptive Metric BEV Vision (`src/vision_core.py`):**
  * `400×251` metric BEV (`k = 1.25`, `y_bot = 0.96`, `1/880 m/px`) with eroded `valid_bev_mask`.
  * Adaptive CIELAB & blackhat thresholds (`a_min = 133..136`, `ab_min = 10..13`, `bh_thresh = 12..18`) in both `_resolve_polarity()` and `_lab_masks()` supporting `black_on_pink`, `black_on_white`, and `white_on_dark`.
  * Dual polarity locks (`lock_pink_polarity=True`, `lock_white_polarity=True` in live mode) so drifting onto bright gray lab floor immediately triggers `TRACK LOST` (`0.0%` throttle) instead of flipping polarity.
  * Geometry & noise guards: `7×7` glare-crack closing, calibrated `min_half_w` (`47.12 px` live) + `_lane_half_width_ema` outlier rejection (`<= 1.25×`) and `[0.75, 1.15]×` clamping, per-frame `L ↔ R` border swap lock, `V3` dash-anchor rule for dual-edge `d == 0` corridors, `3-clique` sign rejection, forward-only wall-bounded dash chaining, and adaptive `LapVar` Blur Gate.
* **Latency-Aware 3-Layer Control & State Hygiene (`src/vision_core.py`):**
  * Asymmetric rear-axle Pure Pursuit (`R_right = 0.125 m`, `R_left = 0.180 m`, `steer_gain = 1.25`, $C^1$ `alpha = 3.0`, localized $C^1$ center-softening `c = 0.70` for `|u| < 0.35`), cliff-free smooth straightaway `la_ratio` (`>= 0.45`, `alpha_up = 0.30`), blur-damped `D-term` (`kd_cte = 6.5`, `±14%`), and Return-Aware Virtual Bumper (`±18%`, smoothly suppressed when returning toward center).
  * Continuous $C^0$ Heading-Invariant **Bend Guard** (`d >= 3`, `guard_alpha` over `30..52 px`) smoothly blending lookahead, attenuating opposing bumper/`D-term`, and locking corner floor before sharp turns.
  * Full state reset (`_smooth_poly`, `_smooth_target_x`, `_smooth_d_cte`) on every `HOLD`/`LOST -> PP` exit, `4-frame Same-Side Sharp-Turn Memory` for Wall-Hold arming, plus `40 px`-span forward-horizon speed planner (`0.42 * bh` default, gated `0.48 * bh` on verified straights) with crooked-car floor gate (`|W - 50| > 15%`).
  * Unified Wall-Hold (`|lastW - 50| >= 25%`, `38.0°` slope guard with `h <= 19` cap, `H6` `d == 2` reversal guard, `3`-frame `walls_px < 800` debounce on `40f -> 20f` cap) + Frame-1 `TRACK LOST` (`0.0%` throttle).
* **Hardware Safety & Web Dashboard (`src/hardware/`, `src/app.py`, `calibrate.py`):**
  * Thread-safe `40 Hz` UDP `CarController` with atomic `_estop_latched`, `0.5 s` command-age watchdog + `touch_watchdog()` keepalive, NaN/Inf clamping, and consecutive `OSError` neutral reset.
  * Low-latency FFmpeg RTSP `VideoStream`, live `Ctrl Hz | Cam Hz | dt_ms` dashboard badge, live `CAP %` (default `17%`) and `Flr %` (default `14.8% (0x93)`) sliders with hardware PWM hex display, 4-module `calibrate.py` -> gitignored `car_calibration.json`, and downloadable run artifacts (`raw.mp4`, `overlay.mp4`, `telemetry.csv`, `rc_run_artifacts.zip`).
* **Sim-to-Real Stress Simulator (`src/realistic_sim.py`, `run_sim.py`):**
  * Single unified 25 FPS simulator with 3 controlled A/B polarities (`pink_realistic`, `white_realistic`, `dark_realistic`, `CW`/`CCW`, `200 ms` 5-frame FIFO latency, asymmetric kinematics), calibrated `--lighting {normal,dim,uneven}`, and deterministic `--faults` (`GaussianBlur` bursts, border flicker, top-edge 2-blob noise, `±1.0°` optical pitch jitter).

---

## Quick Start

```powershell
# Install dependencies
pip install -r requirements.txt

# 1. Launch the FastAPI Web Dashboard (http://localhost:8000)
python -m uvicorn src.app:app --host 0.0.0.0 --port 8000

# 2. Run the Realistic Simulator (tracks: pink_realistic | white_realistic | dark_realistic)
python run_sim.py --track pink_realistic --direction cw --lighting uneven --faults --seed 42

# 3. Run a 60s headless stress benchmark (skipping MP4 encoding)
python run_sim.py --track pink_realistic --direction cw --lighting uneven --faults --seed 42 --headless --no-video --duration 60

# 4. Calibrate a physical car (Modules 1-4; add --dry-run to test offline)
python calibrate.py

# 5. Run the full automated unit & integration test suite (94 tests)
python -m unittest tests/test_system.py -v
```

---

## Repository Structure

```text
.
├── README.md                  # Project overview, 60s 3-lap demo & quick start
├── ARCHITECTURE.md            # High-level architecture & pipeline diagrams
├── requirements.txt           # Minimal Python dependencies
├── calibrate.py               # 4-module interactive car calibration CLI
├── run_sim.py                 # Realistic Sim-to-Real simulator CLI (pink/white/dark)
├── run_video.py               # Offline FPV video overlay & telemetry exporter
├── manual_drive.py            # Standalone Hold-to-Drive manual controller
├── docs/
│   ├── SRS.md                 # Code-faithful Software Requirements Specification (v3.1)
│   ├── SIMULATION_REVIEW.md   # External simulator review & Realistic Sim-to-Real architecture
│   ├── TESTING_STRATEGY.md    # Verification pyramid & benchmark matrix
│   ├── HARDWARE_INTERFACE.md  # WiFi UDP protocol, RTSP stream & calibration guide
│   └── media/                 # Compressed GitHub-ready 60s 3-lap demo clips (.mp4)
├── src/
│   ├── vision_core.py         # Metric BEV vision, Blur Gate, 3-layer control & Wall-Hold
│   ├── realistic_sim.py       # Realistic tracks (pink/white/dark), 200 ms FIFO, lighting & faults
│   ├── app.py                 # FastAPI + MJPEG 3-tab Web Dashboard
│   └── hardware/              # car_config.py, calibration.py, car_control.py, video_stream.py
├── tests/
│   └── test_system.py         # 94 automated unit & FastAPI integration tests
├── data/                      # Local recordings, Golden Suite & reports (gitignored)
└── runs/                      # Generated raw.mp4, overlay.mp4, telemetry.csv (gitignored)
```
