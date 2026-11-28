# Testing Strategy & Benchmark Plan

**Project:** Real-time Autonomous Control of RC Cars (Ex4: The Amazing Race)  
**Scope:** Covers To-Do #7 (Training/Tuning Mechanism & Benchmark) and To-Do #8 (Testing Strategy).

---

## 1. Testing Pyramid

### Level 1 — Unit Tests (`tests/test_system.py`)
* **Vehicle Kinematics (`RCVehicle`):**
  * Verify `wheel = 50%` produces zero steering angle ($\delta = 0$) and straight motion.
  * Verify `wheel < 50%` turns left ($\Delta \theta < 0$) and `wheel > 50%` turns right ($\Delta \theta > 0$).
  * Verify first-order speed lag ($\tau = 0.15\text{ s}$) and `[0, 100]` command clamping.
* **Vision & Control (`LaneController`):**
  * **Centered dashed line:** Outputs `wheel ≈ 50%` and high `speed`.
  * **Shifted dashed line:** Right-shifted dashes produce `wheel > 50%`; left-shifted dashes produce `wheel < 50%`.
  * **Track-lost / blank frame:** Triggers `track_lost = True`, hides false detections, and drops speed to `recovery_speed` (`25%`).
* **Track & FPV Renderer (`TrackEnvironment`):**
  * Verifies `render_fpv()` returns `(360, 640, 3)` `uint8` BGR images and `spawn_pose()` starts on-track.

### Level 2 — Web UI & API Integration Tests (`tests/test_system.py`)
* Exercises FastAPI `TestClient` across `/`, `/api/status`, `/api/mode`, `/api/start`, `/api/stop`, and `/download/{telemetry.csv, overlay.mp4, raw.mp4}`.
* Verifies real-time 1.0x pacing (Producer thread runs ~30 FPS without blocking ASGI).

### Level 3 — Closed-Loop Simulation Benchmark (`run_sim.py --headless`)
* **Pass Criteria:** Complete $\ge 1$ full lap in 60 seconds (`Laps >= 1`).
* **Optimization Metric:** Maximize laps in 60 seconds while minimizing `off_track_frames`.
* **Tuning / Training Mechanism:**
  * Closed-loop parameter sweeps over `(kp, kd, slope_ff_gain, lookahead_from_bottom_ratio, max_speed)` on the geometric track in `src/simulator.py` with `steer_noise_std_pct = 1.2%` Gaussian noise.
  * Recorded `telemetry.csv` and `overlay.mp4` provide frame-by-frame diagnostics for every run.

### Level 4 — Real FPV Video Regression (`run_video.py`)
* Runs `LaneController` across all 3 real classroom FPV videos in `data/` (`1920x1080`, ~25 FPS).
* **Real-Time Requirement:** Mean per-frame processing time must remain strictly below the `40 ms` frame budget (`< 20 ms` target).
* **Output Integrity:** Every `telemetry.csv` must match the exact source frame count and `<time, frame, wheel, speed>` schema.

---

## 2. How to Run All Tests

```powershell
python -m unittest discover -s tests -v
```

