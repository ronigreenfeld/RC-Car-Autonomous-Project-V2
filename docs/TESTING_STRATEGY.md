# Testing Strategy & Benchmark Plan

**Project:** Real-time Autonomous Control of RC Cars (Ex4: The Amazing Race)  
**Scope:** Automated verification, parameter tuning, and real-video regression across all supported tracks and surfaces.

---

## 1. Testing Pyramid

### Level 1 — Unit Tests (`tests/test_system.py`)
* **Vehicle Kinematics (`TestRCVehicle`):**
  * Verifies `wheel = 50%` yields $\delta = 0$ and straight motion.
  * Verifies `wheel < 50%` turns left ($\Delta \theta < 0$), `wheel > 50%` turns right ($\Delta \theta > 0$), and `[0, 100]` command clamping.
* **Vision & Control (`TestLaneController`):**
  * Centered dashed line outputs `wheel ≈ 50%` and high `speed`.
  * Left/right shifted dashes steer in the correct direction (`< 50%` / `> 50%`).
  * Steep diagonal dashes trigger strong turn steering (`wheel > 68%`).
  * Blank / covered-lens frame triggers `track_lost = True`, `confidence = 0.0`, and `speed = recovery_speed` (`28%`).
  * Dynamic polarity auto-detection locks `white_on_dark` on dark asphalt and `black_on_white` on `WhiteLabTrackEnvironment`.
* **Track & FPV Renderer (`TestTrackEnvironment`):**
  * Verifies `render_fpv()` returns `(360, 640, 3)` `uint8` BGR images and `spawn_pose()` starts on-track.
  * Verifies lap-arming hysteresis (jitter around start/finish does not falsely increment laps; full forward crossing increments `laps` to `1`).
  * Verifies `WhiteLabTrackEnvironment` rendering and `off_track_events` foul counting (1 event per `on_track -> off_track` transition).

### Level 2 — Web UI & API Integration Tests (`TestWebAPI`)
* Exercises FastAPI `TestClient` across `/`, `/api/status`, `/api/mode`, `/api/start`, `/api/pause`, `/api/stop`, `/api/options`, `/api/manual`, `/ws/manual`, `/api/snapshot`, and `/download/{telemetry.csv, overlay.mp4, raw.mp4, snapshot.jpg}`.
* Verifies Simulator, Recorded Video, and Live mode endpoints, pause frame-freezing, snapshot export, autonomous `Speed Cap` (`5%–40%`, default `16%`), and `manual_speed` (`10%–100%`, default `40%`) clamping.

### Level 3 — Closed-Loop Simulation Benchmark (`run_sim.py --headless`)
* **Pass Criteria:** Complete $\ge 1$ full lap in 60 seconds (`Laps >= 1`).
* **Optimization Metrics:** Maximize laps in 60 seconds while minimizing `off_track_events` (foul count) and `off_track_frames` across all 3 tracks (`--track lab`, `--track original`, `--track white`).
* **Tuning Mechanism:**
  * Closed-loop sweeps over Dual-Lookahead Pure Pursuit, Virtual Bumper, Anti-Chord-Cutting, and braking parameters in `VisionConfig` (`straight_lookahead_ratio`, `lookahead_from_bottom_ratio`, `sharp_turn_lookahead_ratio`, `far_lookahead_ratio`, `steer_gain`, `kd_cte`, `near_centering_gain`, `bumper_margin_pct`, `max_bumper_steer_pct`, `bumper_exponential_k`, `apex_outer_shift_ratio`, `far_offset_deadzone_px`, `far_offset_brake_gain`, `speed_curve_gamma`, `min_speed`, `max_speed`) under realistic `RCVehicle` servo dynamics and `1.2%` steering noise.
  * Exported `telemetry.csv` and `overlay.mp4` enable frame-by-frame analysis of steering smoothness and cornering behavior.

### Level 4 — Real FPV Video Regression (`run_video.py`)
* Evaluates `LaneController` on real classroom FPV videos in `data/`:
  * Dark-asphalt mat videos (`1920x1080`, ~25 FPS, auto-detected as `white_on_dark`).
  * White lab mat videos (`4.mp4`–`8.mp4`, `848x478`, ~25 FPS, auto-detected as `black_on_white`).
* **Real-Time Requirement:** Mean per-frame processing time must stay strictly below the `40 ms` budget at 25 FPS (`< 15 ms` target).
* **Output Integrity:** Every `telemetry.csv` must match the exact source frame count and `<time, frame, wheel, speed>` schema.

---

## 2. How to Run All Tests & Benchmarks

```powershell
# Run all 13 unit & integration tests
python -m unittest discover -s tests -v

# Run 60s headless benchmarks on all 3 simulator tracks
python run_sim.py --headless --track lab --out runs\bench_lab
python run_sim.py --headless --track original --out runs\bench_original
python run_sim.py --headless --track white --out runs\bench_white

# Run real FPV video regression
python run_video.py
```
