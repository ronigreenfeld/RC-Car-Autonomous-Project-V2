# Real-Time Autonomous Control of RC Cars (Ex4: The Amazing Race)

A real-time autonomous driving system for a mini WiFi FPV RC car that runs smoothly on a regular CPU laptop (`OpenCV`, `NumPy`, `FastAPI`). Designed under the **KISS** principle, it turns a live onboard camera stream into smooth steering and speed commands—handling `~200 ms` wireless delay, tight 180° U-turns, and changing room lighting without needing any GPU or machine-learning dataset.

---

## 60-Second Autonomous Driving Demos (2 Physical Tracks, Zero Code Changes)

Real closed-loop autonomous runs on two different physical race tracks (`~200 ms` RTSP latency, `0.00% TRACK LOST`), demonstrating automatic surface adaptation with the exact same codebase:

### 1. White Track — 5 Laps in 60s (`black_on_white`, `0.00%` Lost)

![60s 5-Lap White Track Demo Preview](docs/media/demo_preview_white.jpg)

| View | Video Clip (60 s / 5 Laps) | Description |
| :--- | :--- | :--- |
| **Combined Overhead + FPV** | [demo_60s_5laps_white_side_by_side.mp4](docs/media/demo_60s_5laps_white_side_by_side.mp4) | Synchronized overhead camera + onboard FPV from a verified 5-lap/min run (`~12.0 s/lap`) |
| **Overhead Camera** | [demo_60s_5laps_white_overhead.mp4](docs/media/demo_60s_5laps_white_overhead.mp4) | External top-down view of the same 60-second white-track autonomous run |
| **Onboard FPV + Overlay** | [demo_60s_5laps_white_fpv.mp4](docs/media/demo_60s_5laps_white_fpv.mp4) | Onboard camera view with live lane-detection & steering HUD (`0.00%` lost; bystanders softly blurred) |

### 2. Pink Track — 3 Laps in 60s (`black_on_pink`, Tight 180° U-Turns, `0.00%` Lost)

![60s 3-Lap Pink Track Demo Preview](docs/media/demo_preview.jpg)

| View | Video Clip (60 s / 3 Laps) | Description |
| :--- | :--- | :--- |
| **Combined Overhead + FPV** | [demo_60s_3laps_side_by_side.mp4](docs/media/demo_60s_3laps_side_by_side.mp4) | Synchronized overhead camera + onboard FPV from a verified 3-lap/min run |
| **Overhead Camera** | [demo_60s_3laps_overhead.mp4](docs/media/demo_60s_3laps_overhead.mp4) | External top-down view of the same 60-second autonomous sequence |
| **Onboard FPV + Overlay** | [demo_60s_3laps_fpv.mp4](docs/media/demo_60s_3laps_fpv.mp4) | Onboard camera view with live lane-detection & steering HUD (`60.7 s`, 3 laps, `0.00%` lost) |

---

## How It Works (At a Glance)

```mermaid
flowchart LR
    A["Onboard FPV Camera<br/>(640×360 @ 25 FPS)"] --> B["Bird's-Eye Lane Detection<br/>(OpenCV Metric BEV)"]
    B --> C["Steering & Speed Control<br/>(Pure Pursuit + Lookahead)"]
    C --> D["WiFi RC Car & Safety Stop<br/>(UDP + E-STOP + Watchdog)"]
```

![Vision Pipeline Stages](docs/media/pipeline_stages.png)

- **Automatic 3-Surface Vision (No ML Training Needed):** Works automatically on pink, white, and dark-asphalt tracks using fast CPU-only OpenCV (`~4–7 ms/frame`), adapting to dim or uneven lighting and overhead glare.
- **Built for Real `200 ms` Latency:** Smooth geometric Pure Pursuit steering with adaptive corner lookahead, early bend preparation, and blind U-turn recovery (`Wall-Hold`).
- **Fail-Safe by Default:** Instant motor stop (`0%` throttle) when leaving the track, atomic one-click Emergency Stop, and an automatic `0.5 s` hardware safety watchdog.
- **Realistic Sim-to-Real Testbench:** Built-in Python simulator matching the real car's `200 ms` delay, asymmetric turning radii, 3 track colors, lighting stress, and camera faults.
- **Interactive Web Dashboard & Guided Calibration:** Browser Pit-Wall control for Live Drive, Simulator, and Recorded Video replay with real-time lap counting—plus a 4-step `calibrate.py` wizard and `99/99` automated tests (`0 skipped`).

### Pit-Wall Web Dashboard (Live Autonomous Run)

![Pit-Wall Web Dashboard — Live Autonomous Run](docs/media/dashboard_live_pitwall.jpg)
*Live autonomous run on the white track (`Ctrl 24.5 Hz | Cam 25.8 Hz | 34 ms`), showing real-time Pure Pursuit HUD, steering & speed telemetry gauges, automatic lap timing (`LAPS: 2 | 11.6s · ★11.6s`), and one-click E-STOP / artifact export.*

---

## Quick Start

**Prerequisites:** Python 3.10+ (pure Python dependencies). FFmpeg on PATH is only needed for low-latency live RTSP streaming from the physical RC car—not for the simulator, offline video replay, or unit tests.

```powershell
# 1. Install dependencies (pure Python — no GPU or Unity/Unreal binaries)
pip install -r requirements.txt

# 2. Launch the Web Dashboard (open http://localhost:8000 in your browser)
python -m uvicorn src.app:app --host 0.0.0.0 --port 8000

# 3. Run the Realistic Simulator (default: pink_realistic; press [1]/[2]/[3] to switch pink/white/dark)
python run_sim.py
# Optional lighting & vision-fault stress test:
# python run_sim.py --track pink_realistic --direction cw --lighting uneven --faults --seed 42

# 4. Calibrate a physical car (4 guided steps; add --dry-run to preview offline)
python calibrate.py

# 5. Run the automated test suite (99/99 tests)
python -m unittest tests/test_system.py -v
```

---

## Documentation Map

For full engineering specifications, algorithms, and benchmark numbers, see:

| Document | Contents |
| :--- | :--- |
| [ARCHITECTURE.md](ARCHITECTURE.md) | System overview, 6-stage vision/control pipeline, state machine, and design trade-offs |
| [docs/SRS.md](docs/SRS.md) | Full Software Requirements Specification (exact algorithms, thresholds, API & calibration schema) |
| [docs/SIMULATION_REVIEW.md](docs/SIMULATION_REVIEW.md) | Comparison with DonkeyCar / Duckietown / CARLA, Sim-to-Real design, and 60s benchmarks |
| [docs/TESTING_STRATEGY.md](docs/TESTING_STRATEGY.md) | 3-tier testing pyramid, 5-step tuning loop, KPIs, and live-track milestones |
| [docs/HARDWARE_INTERFACE.md](docs/HARDWARE_INTERFACE.md) | WiFi UDP packet protocol, RTSP camera stream, and 4-module car calibration guide |

---

## Repository Structure

```text
.
├── README.md                  # Accessible project overview, 60s demo & quick start
├── ARCHITECTURE.md            # High-level architecture, pipeline & design rationale
├── requirements.txt           # Minimal Python dependencies
├── calibrate.py               # 4-module interactive car calibration CLI
├── run_sim.py                 # Realistic Sim-to-Real simulator CLI (pink/white/dark)
├── run_video.py               # Offline FPV video overlay & telemetry CSV exporter
├── manual_drive.py            # Standalone Hold-to-Drive manual controller
├── docs/
│   ├── SRS.md                 # Software Requirements Specification (v3.1)
│   ├── SIMULATION_REVIEW.md   # External simulator review & Realistic Sim-to-Real architecture
│   ├── TESTING_STRATEGY.md    # Verification pyramid, tuning loop & benchmarks
│   ├── HARDWARE_INTERFACE.md  # WiFi UDP protocol, RTSP stream & calibration guide
│   └── media/                 # Demo videos (.mp4), preview thumbnail & technical figures
├── src/
│   ├── vision_core.py         # Metric BEV vision, Blur Gate, 3-layer control & Wall-Hold
│   ├── realistic_sim.py       # Unified 3-polarity simulator, 200 ms FIFO, lighting & faults
│   ├── lap_counter.py         # Read-only HybridLapCounter (turn-telemetry gate + visual anchor)
│   ├── app.py                 # FastAPI + MJPEG Pit-Wall Web Server & run artifact exporter
│   ├── static/                # Pit-Wall dashboard frontend (index.html, styles.css, app.js)
│   └── hardware/              # car_config.py, calibration.py, car_control.py, video_stream.py
├── tests/
│   └── test_system.py         # 99 automated unit & FastAPI integration tests (0 skipped)
├── data/                      # Local recordings & reports (gitignored)
└── runs/                      # Generated raw.mp4, overlay.mp4, telemetry.csv (gitignored)
```
