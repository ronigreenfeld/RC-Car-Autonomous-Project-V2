# Research & Architecture Decisions: Overhead Autonomous Driving

**Feature**: `specs/002-overhead-autonomous-driving` (GitHub Issue `#3`)  
**Date**: 2026-12-20

## 1. Process Boundary & Zero Duplicate Camera Ownership

- **Decision**: Keep `OverheadVisionLayer` and the single `cv2.VideoCapture` USB handle inside the existing isolated referee worker process (`src/referee/worker.py`). Place `ControlAuthorityLock`, `OverheadPurePursuitController`, `OverheadDriveService`, and the independent fast safety watchdog in the **main FastAPI process** alongside `src/hardware/car_controller.py`.
- **Rationale**:
  - Windows DirectShow (`CAP_DSHOW`) enforces exclusive USB webcam ownership; opening a second capture would fail or stall.
  - `RefereeProcessManager.get_world_state()` already delivers non-blocking, JSON-serializable `OverheadWorldState` snapshots (timestamp, car poses, ordered centerline waypoints) over IPC without GIL contention.
  - Keeping `CarController` (40 Hz UDP) and `ControlAuthorityLock` in the main process guarantees a single arbitration point across `FPV_AUTO`, `FPV_MANUAL`, and `OVERHEAD_AUTO` and allows the independent watchdog timer to send `throttle=0, steer=50` within `<= 50 ms` even if the vision worker stalls completely.

## 2. Instant Stationary Heading Lock & Noise-Safe Backwards Guard

- **Decision**:
  - Extract the elongated car contour's principal axis `axis_angle_rad` in `[0, pi)` inside `OverheadCarTracker` using `cv2.minAreaRect` on the car's foreground blob whenever aspect ratio `>= 1.25`. **Normalize explicitly to the longer edge** (`if w < h: angle_deg += 90.0`, wrapped to `[0, pi)`) so OpenCV's width/height convention never causes a 90-degree flip.
  - At `t = 0` (stationary start), resolve the 180-degree front/rear ambiguity instantaneously by choosing the direction along `axis_angle_rad` with positive dot product against the local `CW` (default) or `CCW` centerline tangent `t_local`. If the blob is nearly circular (low aspect ratio), fall back directly to `t_local`.
  - Once moving (`speed >= 15 px/s`), smoothly fuse `atan2(vy, vx)` with the footprint axis using circular EMA (`alpha = 0.35`) **only on newly arriving distinct `frame_id`s** (never double-weighting the same cached frame across 50 Hz control ticks).
  - **Noise-safe backwards-placement guard**: record `launch_xy` when entering `DRIVING`. Ignore displacement below a `10 px` noise floor (well below half a car-length `~17 px` so camera jitter never false-triggers). Once `||pos - launch_xy|| >= 10 px` (within the first `1.5 s` of launch), compute the dot product of net displacement `(pos - launch_xy)` with `t_local`. If `dot < -0.35`, immediately latch `E_STOP` with `"Car facing opposite to selected direction — rotate car or flip CW/CCW"`.
- **Rationale**: Zero AI models, zero fragile headlight heuristics, zero blind `LAUNCH_ALIGN` drive, and zero false triggers from 1–2 px camera noise.

## 3. Pure-Pursuit with Latency Compensation & Tight-Hairpin Speed Modulation

- **Decision**:
  - **Canonical `CW`/`CCW` winding**: Never assume `centerline_waypoints` from `extract_ordered_centerline` is already clockwise. Canonicalize the closed polygon to screen-space **CW** using signed Shoelace area in image coordinates (Y downward: `sum((x_i * y_{i+1} - x_{i+1} * y_i)) > 0` is CW on screen; reverse if negative), then reverse only when `direction == "ccw"`. Precompute cumulative arc length and smoothed local curvature `kappa_i` over a `+/- 5` waypoint window.
  - **Kinematic latency compensation**: Predict car pose forward by `dt_comp = latency_comp_s + max(0.0, now - world_state.timestamp_s)` (incorporating actual frame age) using `(x + vx * dt_comp, y + vy * dt_comp)` and `theta + omega * dt_comp` so steering targets where the car *will be* when the UDP packet reaches the servo.
  - **Curvature-aware lookahead & verified steering sign**:
    - Dynamically shorten effective lookahead `L_eff` on tight hairpins (`L_eff = clamp(L_base / (1 + k_la * |kappa_ahead|), L_min, L_base)`) to prevent inner-border chord-cutting.
    - Compute steering curvature `gamma = 2 * sin(alpha) / L_eff` in image coordinates (Y downward, where positive `alpha` turns clockwise/right on screen), scale by user `steering_gain`, and map to `wheel_pct in [0..100]` (`50 = straight`, `> 50 = right`, `< 50 = left`, matching `CarController` & `RCVehicle` — explicitly verified by a dedicated steering-sign unit test).
    - Modulate speed smoothly using `kappa_ahead = max(|kappa| over next 1.5 * L_base)`: high curvature slows toward `corner_speed_floor`, straights accelerate up to `speed_cap`, strictly clamped `<= speed_cap`.
- **Rationale**: Matches the physical kinematics of the mini RC car (`L = 0.10 m`, `max_steer_deg = 19°`, `100–200 ms` total latency) and achieves `>= 4.0 LPM` with `0` off-track exits on tight-hairpin lab tracks.

## 4. Closed-Loop Tight-Hairpin Overhead Simulator (`ClosedLoopOverheadSim`)

- **Decision**: Reuse `RCVehicle`, `VehicleConfig`, and `TrackEnvironment` from `src/simulator.py` without modifying `src/simulator.py`.
- **How it works**:
  - `TrackEnvironment` already generates a winding `2000×2000` spline track with realistic tight hairpins / S-curves matching the physical lab mat.
  - `ClosedLoopOverheadSim` maps the `2000×2000` track mat into a `640×360` top-down canvas using **strictly isotropic 1:1 scaling** (centered/letterboxed with `>= 14%` outer padding — never stretching X vs. Y unevenly) so road curvature and car aspect ratio remain invariant at all headings, with optional 4-corner ArUco markers, perspective tilt, and room-lighting/shadow perturbations.
  - A FIFO latency buffer (`latency_ms`, default `150 ms`) delays `(wheel_pct, speed_pct)` commands before applying them to `RCVehicle.update(...)`.
  - Rendered overhead frames are fed directly through the **real `OverheadVisionLayer`** (background subtraction, track mask, centerline extraction, tracker) so tests validate the complete perception -> controller -> latency -> physics closed loop.

## 5. Two-Tier Safety Model & Scoped `SPACE` Hotkey

- **Decision**:
  - Run an independent `20 ms` watchdog loop inside `OverheadDriveService` (separate from the vision frame arrival callback).
  - **`SAFETY_PAUSE` (Auto-Hold / Auto-Resume)**: triggers whenever `pose.status == "LOST"` or `(now - last_world_state_ts) > watchdog_timeout_s` (`0.28 s` default, configurable `0.25–0.30 s`). Immediately sends `throttle=0, steer=50` (`<= 50 ms`) while **retaining `OVERHEAD_AUTO` lock** so FPV/Manual cannot hijack the car before auto-resume. Auto-resumes `DRIVING` only after `>= 4` newly arriving **distinct `frame_id`s** (`frame_id != last_processed_frame_id`) report `TRACKING` (`~200 ms` at 20–25 FPS).
  - **`E_STOP` (Hard Latched Stop)**: triggers on `SPACE` hotkey, `E-STOP` button, missing calibration/centerline, or backwards-placement guard. Sends `throttle=0, steer=50`, releases `ControlAuthorityLock`, and stays strictly latched until explicit user clear & re-acquire.
  - **Frontend `SPACE` safety**: listen on `keydown` only when `activeTab === 'overhead-drive'`, ignore when `document.activeElement` is `<input>`, `<textarea>`, or `<select>`, call `e.preventDefault()` to stop page scroll and prevent double-firing on focused `<button>` elements.

## 6. Optional Passive FPV Recording (`fpv_raw.mp4`)

- **Decision**: Implement `PassiveFpvRecorder` in `src/overhead_drive/fpv_recorder.py` on its own low-priority daemon thread using `cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)` and `cv2.VideoWriter(..., mp4v)` with zero `vision_core.py` imports or calls.
- **Behavior**:
  - Default OFF (`record_fpv_video = False`).
  - If enabled and RTSP is unavailable or drops mid-run, log a non-fatal status note and keep overhead driving running uninterrupted.
  - When running alongside an active Overhead Smart Referee race, the referee exposes its active export directory (`active_export_dir` in status) on race start so `PassiveFpvRecorder` writes directly to `runs/referee/<race_id>/fpv_raw.mp4`. `PassiveFpvRecorder` is explicitly flushed and closed when the referee race finishes (and guarded before ZIP assembly in `GET /api/referee/exports/{race_id}/download`) so `fpv_raw.mp4` is always a valid, playable MP4 inside the ZIP. When running standalone, write under gitignored `runs/overhead_drive/<run_id>/fpv_raw.mp4`.
