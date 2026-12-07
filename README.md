# Real-time Autonomous Control of RC Cars (Ex4: The Amazing Race)

An end-to-end, real-time autonomous driving framework for a mini FPV RC car, built under the **KISS** (Keep It Simple, Stupid) principle using pure Python (`OpenCV`, `NumPy`, `FastAPI`, `Uvicorn`).

---

## 1. Problem Statement

Given a continuous First-Person View (FPV) video feed from a mini RC car, implement a **real-time, closed-loop autonomous control system** ("no human in the loop") that completes **as many laps as possible within 60 seconds** while staying inside the track boundaries.

---

## 2. Implemented System Modules

1. **Real-Time Vision & Control Core (`src/vision_core.py`)**
   * **Rolling Dynamic Polarity Detection:** Continuously adapts between `white_on_dark` (dark asphalt + white dashes) and `black_on_white` (white mat + black lines via Black Top-Hat + geometric border/dash separation) using a 15-frame hysteresis window so startup handling never locks the wrong polarity.
   * **IPM + Raycast Border Tracking + Bidirectional Dash Fusion:** Warps FPV frames to Bird's-Eye View (BEV), tracks continuous left/right road borders via direct wall raycasting (`black_on_white`, immune to flood-fill leaks) with 3-frame hysteresis and an anti-border-swap guard, gates chained centerline dashes strictly inside the detected road, cross-validates borders and dashes by confidence, and fits a smoothed 2nd-degree polynomial (`deg=1` fallback).
   * **Dual-Lookahead Pure Pursuit, Virtual Bumper, Anti-Chord-Cutting & Corner-Exit Boost:** Computes normalized **Wheel** (`0%–100%`, `50%` = straight) and **Speed** (`45%–95%`, `28%` recovery) using `max_steer_deg = 19.0°`, camera blind-spot offset (`0.14 m`), speed/curvature-adaptive near lookahead (`0.36–0.56`) for steering, subtle outward apex shift (`apex_outer_shift_ratio = 0.11`, capped at `8 px`) against inner-border chord-cutting, far lookahead (`0.80`) + steering safety floor for early braking with Corner-Exit Boost (`turn_ratio *= 0.55` on straight exits), a post-D-term exponential Virtual Bumper, turn-aligned near-bumper centering, temporal jump guard, and steering slew-rate limiting.
   * **Overlay Rendering:** Draws a translucent road-surface layer, continuous cyan road borders, magenta centerline dashes, yellow fitted centerline curve, orange steering lookahead point, green braking lookahead point with connecting trajectory line, and live `Wheel` / `Speed` HUD.
2. **FPV Kinematic Simulator (`src/simulator.py`)**
   * Ackermann kinematic bicycle model (`RCVehicle`) with first-order motor lag, Gaussian steering noise, EMA servo filtering, slew-rate limiting, and steering deadband.
   * Three C2-smoothed closed-loop tracks:
     * `LabTrackEnvironment` (`--track lab`): Dark asphalt lab mat with S-curves and 180° hairpins.
     * `TrackEnvironment` (`--track original`): Original dark asphalt loop with an inner S-bend.
     * `WhiteLabTrackEnvironment` (`--track white`): Track 3 — white mat with continuous black borders, dashed black centerline, and 9 turns (all $\le 100^\circ$).
   * Tracks lap count (`laps`), off-track foul events (`off_track_events`), and off-track frames (`off_track_frames`).
3. **KISS Web Application (`src/app.py`)**
   * Browser-based dashboard (desktop & smartphone friendly) with mode selection for the 3 simulator tracks and **Live WiFi FPV RC Car** modes (recorded `.mp4` videos in `data/` are processed via `run_video.py` or the `/api/mode` API):
     * `live:manual`: Low-latency WebSocket control (`/ws/manual`, `W/A/S/D` + arrows + touch pad, layout-independent, `350 ms` server watchdog), independent `Manual Speed` control (`10%–100%`, default `40%`, `1`–`0` presets, `+`/`-` `±10%`), and toggleable real-time Vision Overlay.
     * `live:auto`: Closed-loop autonomous driving with a live `Speed Cap` slider (`5%–40%`, default `16%`), two-stage corner throttle (`~70%` entry braking → `~85%` mid-corner), `0.35 s` `TRACK LOST` auto-stop, stale-frame protection (`> 150 ms` skip, `> 500 ms` stop), and `SPACE` Emergency Stop.
   * Includes SVG cockpit gauges (rotating steering wheel + speedometer with live motor `OUT` readout), F1 3-2-1-GO start lights & audio (`M` mute), 60s race progress bar, live telemetry (`Wheel`, `Speed`, `Laps`, `Off-Track`, `Time`), `Restart` (`R`), `Pause/Resume`, one-click `Snapshot` (`C`), context-aware hotkeys, optional hardware recording, and artifact downloads (`raw.mp4`, `overlay.mp4`, `telemetry.csv`, `snapshot.jpg`, and bundled `rc_run_artifacts.zip` via `/download/all.zip`).
4. **Physical WiFi FPV Car Hardware Layer (`src/hardware/`, `manual_drive.py`)**
   * Thread-safe 16-byte UDP controller (`40 Hz` heartbeat + instant dispatch + fail-safe stop) calibrated to `max_steer_deg = 19.0°` and `steering_raw_center = 0x74` (`116`), aligned across hardware, simulator, and vision core.
   * Ultra-low-latency FFmpeg RTSP video stream (`~0.18–0.22 s`, zero-queue latest-frame slot, auto-reconnect) + standalone `manual_drive.py` Hold-to-Drive utility. See [docs/HARDWARE_INTERFACE.md](docs/HARDWARE_INTERFACE.md).
5. **CLI Runners & Automated Tests**
   * `run_sim.py`: Closed-loop simulation runner (`--headless` stops at `--duration`; GUI mode marks the 60s milestone and continues with `SPACE` Pause, `N` Step Frame, `1/2/3` live track switch, `R` Reset, `Q/ESC` Quit) exporting `raw.mp4`, `overlay.mp4`, and `telemetry.csv`.
   * `run_video.py`: Batch or single-file processor for recorded FPV `.mp4` videos in `data/`.
   * `tests/test_system.py`: 13 automated unit and FastAPI integration tests.

---

## 3. Quick Start

```powershell
# Install dependencies
pip install -r requirements.txt

# 1. Launch the KISS Web Dashboard (http://localhost:8000)
python -m src.app

# 2. Run the live FPV simulator (track: lab | original | white)
python run_sim.py --track white

# 3. Process recorded FPV videos in data/
python run_video.py --video data\4.mp4

# 4. Run manual WiFi FPV car control (when connected to the car's WiFi)
python manual_drive.py

# 5. Run automated unit & integration tests
python -m unittest discover -s tests -v
```

---

## 4. Repository Structure

```text
.
├── README.md                   # Project overview, architecture, and quick start
├── requirements.txt            # Minimal Python dependencies
├── run_sim.py                  # Closed-loop FPV simulator CLI runner (GUI / headless)
├── run_video.py                # Recorded FPV video overlay & telemetry exporter
├── manual_drive.py             # Hold-to-Drive manual controller for the physical WiFi car
├── docs/
│   ├── SRS.md                  # Software Requirements Specification
│   ├── SIMULATION_REVIEW.md    # Technical review & simulator design
│   ├── TESTING_STRATEGY.md     # Testing pyramid & benchmark plan
│   └── HARDWARE_INTERFACE.md   # WiFi FPV car UDP protocol, RTSP stream & calibration
├── src/
│   ├── vision_core.py          # IPM, dynamic LAB polarity, edge fusion, Pure Pursuit
│   ├── simulator.py            # RCVehicle kinematics & 3 procedural track environments
│   ├── app.py                  # FastAPI + MJPEG KISS Web Dashboard
│   └── hardware/               # Physical WiFi FPV RC car interface
│       ├── car_config.py       # Network, UDP protocol & physical calibration
│       ├── car_control.py      # Thread-safe UDP CarController (40 Hz heartbeat)
│       └── video_stream.py     # Low-latency FFmpeg RTSP VideoStream (latest-frame)
├── tests/
│   └── test_system.py          # Automated unit & API integration tests
├── data/                       # Recorded FPV classroom videos (local, gitignored)
└── runs/                       # Generated raw.mp4, overlay.mp4, telemetry.csv (gitignored)
```
