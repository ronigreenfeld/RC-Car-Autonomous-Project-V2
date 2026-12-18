# Software Requirements Specification (SRS) — v3.0

**Project:** Real-Time Autonomous Control of RC Cars (Ex4: The Amazing Race)  
**Baseline:** `HEAD = 75b7424` | **Automated Suite:** `63/63` unit & integration tests (`tests/test_system.py`)  
**Scope:** Real-time FPV vision & Pure Pursuit controller (`src/vision_core.py`), Wall-Hold & fail-safe stopping, WiFi UDP/RTSP hardware interface (`src/hardware/`), legacy & realistic Sim-to-Real simulators (`src/simulator.py`, `src/realistic_sim.py`, `run_sim.py`), and FastAPI Web Dashboard (`src/app.py`).

---

## 1. System Overview & Pipeline Architecture

| Module | Responsibility |
|---|---|
| `src/vision_core.py` | 6-stage metric BEV vision pipeline, adaptive CIELAB polarity/segmentation, border/dash fusion, LapVar Blur Gate, 3-layer steering controller, Wall-Hold state machine, and speed planner. |
| `src/app.py` | FastAPI + MJPEG 3-tab Web Dashboard (`Live Drive`, `Simulator`, `Recorded Video`), non-blocking E-STOP, live `Speed Cap` control, and run artifact exporter. |
| `src/hardware/` | Thread-safe 16-byte UDP `CarController` (`40 Hz` heartbeat, NaN/Inf & consecutive `OSError` fail-safe), FFmpeg `yuv420p` RTSP `VideoStream`, and clamped JSON `CalibrationProfile` loader. |
| `src/realistic_sim.py` / `run_sim.py` | 25 FPS Sim-to-Real environment (`pink_realistic`, `white_realistic`, `200 ms` 5-frame FIFO latency, asymmetric kinematics, calibrated `dim`/`uneven` lighting + AE lag, deterministic vision fault injection). |
| `calibrate.py` | Interactive 4-module hardware calibration CLI (servo trim, slow kinematic radii + slip check, stall floor, A4 IPM visual verification) writing gitignored `car_calibration.json`. |

```mermaid
flowchart LR
    A["Raw FPV 640x360"] --> B["IPM Warp -> BEV 400x251"]
    B --> C["Adaptive Polarity & CIELAB/Blackhat Masks"]
    C --> D["LapVar Blur Gate + Edges & Dash Chaining"]
    D --> E["Single-Frame Priority & Geometry Guards"]
    E --> F["EMA Target + Pure Pursuit + Damped D-term"]
    F --> G["Wall-Hold / Virtual Bumper / Speed Planner"]
    G --> H["UDP Actuator Command (Wheel%, Speed%)"]
```

---

## 2. Functional Requirements & Exact Algorithms (`src/vision_core.py`)

### 2.1 Calibrated Metric BEV & Illumination-Adaptive Polarity
* **Live BEV Geometry (`VisionConfig.for_live_camera()`):**
  * Input `640×360` -> BEV `400×251` (`bev_fov_scale = 1.25`, `ipm_top_y_ratio = 0.60`, `ipm_bot_y_ratio = 0.96`, `bev_side_margin_px = 25`, `bev_px_to_meters = 1/880 m/px`, `3.91×` A4 perspective ratio).
  * Rear-axle offset: `wheelbase_m = 0.040 m`, `camera_blind_spot_m = 0.0755 m` (`0.1155 m` total to BEV bottom).
  * `valid_bev_mask`: eroded warped FOV mask excluding out-of-FOV black triangles from all segmentation, raycasts, and dash checks.
* **Adaptive CIELAB & Blackhat Formulas (`_resolve_polarity()` & `_lab_masks()`):**
  * Reference luminance: `l_ref = p75(L[valid])` (or `roi_l` in `_resolve_polarity()`), `scale = clip((l_ref - 55.0) / 75.0, 0.0, 1.0)`.
  * `black_on_pink` thresholds: `a_min = round(133 + 3·scale)` (`133..136`), `ab_min = round(10 + 3·scale)` (`10..13`), `l_min = round(38 + 17·scale)` (`38..55`), `glare_l_min = round(95 + 40·scale)` (`95..135`), `bh_thresh = max(12, round(18 · (0.65 + 0.35·scale)))` (`12..18`).
  * Polarity safety locks: once locked onto `black_on_pink` or `black_on_white` (`lock_white_polarity=True`), flipping to `white_on_dark` is forbidden so off-mat wood/gray floor immediately triggers `TRACK LOST`.

### 2.2 Single-Frame Detection Priority Table
| Priority | Condition | Centerline / Target Construction |
|---:|---|---|
| **1** | `dash_count >= 2` | Fits polynomial to up to `5` nearest dashes (`deg=2` if `>= 4` and `y_span >= 35 px`, else `deg=1`; raw dashes `6+` kept for far braking). If `edge_conf >= 0.75` and `dash_conf < 0.55` and `len(edge_center_pts) >= 3`, fuses dashes with `edge_center_pts`. Near-horizontal hairpins (`y_span < 14 px`, `<= 3` dashes with `y_span < 24 px`, or `has_arch_fold`) with `|dx| >= 12 px` project along the geometric unit tangent. |
| **2** | `dash_count == 1` & `len(edge_center_pts) >= 2` | Fits `edge_center_pts` and blends `raw_target_x = 0.55 * poly_x + 0.45 * dash_x`. Enters/stays in Wall-Hold if single border (`L ^ R`) or angled `>= 38.0°` into active Hold. |
| **3** | `dash_count == 0` & `len(edge_center_pts) >= 2` | **Dual borders (`L/R=1/1`, `edge_conf >= 0.72`):** midpoint `0.5*(xl + xr)` for rows with `min_half_w <= half_w <= 115 px`. **Single border (`1/0` or `0/1`):** `xl + _lane_half_width_ema` or `xr - _lane_half_width_ema` (`y >= 0.45·bh`); enters Wall-Hold when coming from a sharp turn (`|lastW - 50| >= 25%`). |
| **4** | `len(edge_center_pts) < 2`, `dash_count < 2` | `_asphalt_mass_center()` geometric X-center in bottom half of BEV (`>= 220 px`, median width `<= 281.6 px`); enters Wall-Hold if sharp turn (`|lastW - 50| >= 25%`). |
| **5** | Off-surface (`pink_core < 400`, `asphalt_center_x is None`) or Hold expired | Immediate **`TRACK LOST`** (`speed = 0.0%`). |

### 2.3 Active Safety & Geometry Guards
| Guard | Exact Threshold / Formula | Purpose |
|---|---|---|
| **Glare-Crack Closing** | `7×7` `MORPH_ELLIPSE` on classification mask only | Bridges fluorescent glare breaks in borders without distorting dash centroids or edge scan coordinates. |
| **Calibrated Width Floor (`min_half_w`)** | `max(32.0, 0.62 * default_lane_half_width_px)` (`47.12 px` live / `42.16 px` sim) | Rejects narrow empty pink islands (`half_w = 34.8–45.1 px`) in `_build_edge_curves_and_centers()`. |
| **Per-Frame `L ↔ R` Swap Lock** | `_is_border_swap()` (`edge_swap_guard_px = 32.0 px`) on **every frame** | Drops any candidate Left/Right border landing on the opposite border's previous polynomial. |
| **Single-Border Dash Bounds** | `2.45 * _lane_half_width_ema` (`_get_road_x_bounds()`) | Excludes clipped opposite-border stubs while preserving curved centerline dashes. |
| **2D Icon/Sign Rejection** | `3-clique` within `r <= 36.0 px`, `min_chain_step_px = 18.0 px` | Rejects decorative signs/icons while preserving `~48 px` 1D lane dashes. |
| **Forward Chaining & Wall Barrier** | Step 1 `cy <= curr_y + 2.0 px` (`+10.0` after); `_segment_crosses_wall()` | Prevents backward dash chaining and blocks chains from jumping across solid road borders. |
| **Arch-Closing Guard** | `arch_min_gap = max(35.0, 0.60 * _lane_half_width_ema)` | Downgrades `edge_conf <= 0.30` when left/right borders converge into a blocking U-turn arch. |
| **Adaptive `LapVar` Blur Gate** | Slow baseline `_sharpness_ema` (`alpha = 0.04` when `lap_var >= 0.65·ema`); `blur_ratio = lap_var / ema`; `d_scale = clip((blur_ratio - 0.55) / 0.20, 0, 1)`; `is_blurry = blur_ratio < 0.72` | Scales `D-term` by `d_scale` on motion-blurred frames (keeping sharp frames `100%` unchanged) and blocks `d == 0` border-only Wall-Hold release while `is_blurry`. |

### 2.4 Steering Control, Speed Scheduling & Wall-Hold State Machine
* **3-Layer Steering Controller (`process_frame()`):**
  1. **Asymmetric Rear-Axle Pure Pursuit:** `kappa = 2·x_v / L_d²`, `r_min = 0.125 m` (right) / `0.180 m` (left), `steer_gain = 1.25`, $C^1$-smooth quadratic boost `alpha = 3.0` above `|steer_norm| = 0.50`, asymmetric lookahead EMA (`0.80` fast-attack down / `0.22` slow-release up across `sharp = 0.25`, `normal = 0.38`, `straight = 0.60`).
  2. **Blur-Damped Derivative Term:** `d_term = clip(6.5 * d_cte, -14.0, 14.0) * d_scale`.
  3. **Lowest-Observed-Row Virtual Bumper:** `y ∈ [0.85·bh, 0.96·bh]`, `margin = 0.62 * half_w`, exponential repulsion `k = 2.2`, max `±18.0%`, active when `edge_conf >= 0.45`, suppressed (`0.0%`) during Wall-Hold.
* **Horizon-Guarded Speed Planner (`_compute_speed()`):**
  * Requires confirmed straight horizon (`far_dy >= 35 px` or `d >= 4 & chain_y_span >= 85 px`) before accelerating above `min_speed = 45.0`; asymmetric slew (immediate braking, smooth acceleration).
  * Live throttle maps `[45.0, 95.0]` onto `[live_corner_floor, LIVE_SPEED_CAP]` (default `14.5%–16.0%`).

```mermaid
stateDiagram-v2
    [*] --> Tracking
    Tracking --> WallHold: "|lastW-50|>=25% & (fallback or d<=1 single-border)"
    WallHold --> WallHold: "d<=1 & angled>=38deg (h<=19) OR d==2 opp (H6) OR is_blurry(d==0)"
    WallHold --> Tracking: "d>=3 OR (d>=2 same-side) OR (L/R=1/1 & <38deg & sharp) [reset EMA if h>=4]"
    WallHold --> TrackLost: "h >= max_hold (40f w/ wall, 20f after 3f walls<800)"
    Tracking --> TrackLost: "Off-surface (pink_core<400 or asphalt None)"
    TrackLost --> Tracking: "Valid surface & lock reacquired"
```

---

## 3. Interfaces, Calibration Schema & Simulator CLI

### 3.1 FastAPI Web Dashboard Endpoints (`src/app.py`)
| Method & Path | Purpose |
|---|---|
| `GET /`, `GET /video_feed` | 3-tab HTML dashboard & zero-poll MJPEG stream. |
| `GET /api/status` | Live telemetry (`mode`, `running`, `paused`, `wheel`, `speed`, `laps`, `off_track`, `fps`, `speed_cap`). |
| `POST /api/mode`, `/api/options`, `/api/upload_video` | Switch mode (`live:manual`, `live:auto`, `sim:*`, `video`), update options (`speed_cap`, `direction`, `playback_speed`), upload `.mp4` (`<= 500 MB`, offloaded via `asyncio.to_thread`). |
| `POST /api/start`, `/api/stop`, `/api/pause`, `/api/snapshot` | Session lifecycle (`503` guard if worker thread fails to join in `6.0 s`). |
| `POST /api/emergency_stop`, `POST /api/manual`, `WS /ws/manual` | Non-blocking E-STOP (`0.0%` throttle, `50.0%` steer) and NaN-guarded manual control. |
| `GET /download/all.zip`, `GET /download/{filename}` | Download `raw.mp4`, `overlay.mp4`, `telemetry.csv`, `snapshot.jpg`, or bundled `rc_run_artifacts.zip`. |

### 3.2 Calibration Profile Schema (`src/hardware/calibration.py` -> `car_calibration.json`)
| Field | Default | Clamped Bounds | Module |
|---|---:|---|---|
| `steering_trim_raw` | `-2` | `[-20, 20]` | Module 1 (straight trim) |
| `min_turn_radius_right_m` / `_left_m` | `0.125` / `0.180` | `[0.08, 0.50]` m | Module 2 (slow kinematic circles) |
| `live_corner_floor` | `14.5` | `[9.0, 15.0]` % | Module 3 (full-lock stall floor) |
| `wheelbase_m` / `camera_blind_spot_m` | `0.040` / `0.088` | `[0.02, 0.30]` m | Geometry |
| `use_custom_ipm`, `ipm_top/bot_cx_ratio`, `ipm_top/bot_half_w_ratio`, `bev_px_to_meters` | `False` (default A4) | Clamped per physical bounds | Module 4 (A4 IPM alignment) |

### 3.3 Realistic Simulator CLI Flags (`run_sim.py`)
* `--realistic --track {pink_realistic,white_realistic} --direction {cw,ccw} --latency-ms 200 --speed-cap 16.0 --duration 60 --headless --no-video`
* **Lighting Profiles (`--lighting`):** `normal` (default), `dim` (`L~85, A~141, A-B~17`), `uneven` (world spatial gradient, dim U-turn shadow, glare patch, far-BEV chroma fade `A_top~138`, `0.40s` AE lag).
* **Deterministic Vision Faults (`--faults` / `--fault-profile standard --seed 42`):** `5–8f` focus blur bursts, `1f` border contrast flickers, `1–2f` top-edge 2-blob noise, and `±1.0°` AR(1) optical pitch micro-jitter.

---

## 4. Verification Matrix

| Layer | Suite / Benchmark | Verified Status |
|---|---|---|
| **Automated Unit & API Tests** | `python -m unittest tests/test_system.py -v` | **`63/63` PASS** (~9 s, isolated from `car_calibration.json`) |
| **Hardware & Thread Safety** | NaN/Inf clamping (`H1`), UDP heartbeat reset (`H2`), `503` stop guard (`H4`), non-blocking E-STOP (`H5`), `VideoStream` lock (`M1`) | Verified in `tests/test_system.py` |
| **Realistic Sim-to-Real Stress** | `pink_realistic` & `white_realistic` (`CW`/`CCW`, `200 ms` latency, `dim`, `uneven`, `--faults`, `combined_stress`) | `0` off-track & `0.00% TRACK LOST` on `pink_realistic` `baseline`, `dim`, `uneven`, `faults`, `combined_stress` (`CW`/`CCW`) |
| **Live Track Milestones** | Golden Regression Suite (`data/runs/`, 10 archived runs) | `~8` consecutive autonomous laps (`run_45`), `0.00% TRACK LOST` in dim room (`run_49`), clean `CAP 16%` live laps on `75b7424` |
