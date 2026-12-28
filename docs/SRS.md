# Software Requirements Specification (SRS) — v3.1

**Project:** Real-Time Autonomous Control of RC Cars (Ex4: The Amazing Race)  
**Automated Suite:** `99/99` unit & integration tests (`0 skipped`, `tests/test_system.py`)  
**Scope:** Real-time FPV vision & Pure Pursuit controller (`src/vision_core.py`), Wall-Hold & fail-safe stopping, read-only `HybridLapCounter` (`src/lap_counter.py`), WiFi UDP/RTSP hardware interface (`src/hardware/`), unified realistic Sim-to-Real simulator (`src/realistic_sim.py`, `run_sim.py`), and FastAPI Pit-Wall Web Dashboard (`src/app.py` + `src/static/{index.html,styles.css,app.js}`).

---

## 1. System Overview & Pipeline Architecture

| Module | Responsibility |
|---|---|
| `src/vision_core.py` | 6-stage metric BEV vision pipeline, adaptive CIELAB polarity/segmentation with pink/white locks, `V3` dash anchor, border/dash fusion, LapVar Blur Gate, 3-layer steering controller (center-softening, Bend Guard, Return-Aware Bumper), Wall-Hold state machine, and horizon-guarded speed planner. |
| `src/lap_counter.py` | Standalone read-only `HybridLapCounter` (`~0.10 ms/frame`): moving 3-frame start-line visual anchor gallery + turn-telemetry arming gate + `TM_CCOEFF_NORMED` peak lock with `10.5 s` cooldown, invoked strictly after `car.drive()` inside `try/except`. |
| `src/app.py` + `src/static/` | FastAPI + MJPEG Pit-Wall Web Dashboard (`index.html`, `styles.css`, `app.js` with `Live Car`, `Simulator`, `Video` modes, unified `Overlay`/`Record` toggles, collapsible `Hardware & Tuning` drawer in Live mode, unified `Download Run (.zip)` split button with stale-artifact cleanup), ephemeral session-only MP4 uploads, `0.5x/1x/2x` playback speed, paused `←`/`→` frame stepping (`POST /api/step`), non-blocking atomic E-STOP, live `Ctrl Hz \| Cam Hz` diagnostics, live `Speed Cap` & `Corner Floor % (PWM hex)` sliders, and tracked async artifact exporter. |
| `src/hardware/` | Thread-safe 16-byte UDP `CarController` (`40 Hz` heartbeat, atomic `_estop_latched`, `0.5 s` command-age watchdog + `touch_watchdog()`, NaN/Inf & consecutive `OSError` fail-safe), FFmpeg `yuv420p` RTSP `VideoStream`, and clamped JSON `CalibrationProfile` loader. |
| `src/realistic_sim.py` / `run_sim.py` | 25 FPS Sim-to-Real environment (`pink_realistic`, `white_realistic`, `dark_realistic`, `200 ms` 5-frame FIFO latency, asymmetric kinematics, calibrated `dim`/`uneven` lighting + AE lag, deterministic vision fault injection). |
| `calibrate.py` | Interactive 4-module hardware calibration CLI (servo trim, slow kinematic radii + slip check, stall floor, A4 IPM visual verification) writing gitignored `car_calibration.json`. |

```mermaid
flowchart LR
    A["Raw FPV 640x360"] --> B["IPM Warp -> BEV 400x251"]
    B --> C["Adaptive Polarity (Pink/White Locks) & CIELAB Masks"]
    C --> D["LapVar Blur Gate + Edges, V3 Anchor & Dash Chaining"]
    D --> E["Single-Frame Priority & Geometry Guards"]
    E --> F["Pure Pursuit (c=0.70, Bend Guard) + Damped D-term"]
    F --> G["Wall-Hold / Return-Aware Bumper / Speed Planner"]
    G --> H["UDP Actuator Command (Wheel%, Speed%)"]
```

---

## 2. Functional Requirements & Exact Algorithms (`src/vision_core.py`)

### 2.1 Calibrated Metric BEV & Illumination-Adaptive Polarity
* **Live BEV Geometry (`VisionConfig.for_live_camera()`):**
  * Input `640×360` -> BEV `400×251` (`bev_fov_scale = 1.25`, `ipm_top_y_ratio = 0.60`, `ipm_bot_y_ratio = 0.96`, `bev_side_margin_px = 25`, `bev_px_to_meters = 1/880 m/px`, `3.91×` A4 reference ratio at `y = 0.90` extended projectively to `4.49×` at `y = 0.96`).
  * Rear-axle offset: `wheelbase_m = 0.040 m`, `camera_blind_spot_m = 0.0755 m` (`0.1155 m` total to BEV bottom).
  * `valid_bev_mask`: eroded warped FOV mask excluding out-of-FOV black triangles from all segmentation, raycasts, and dash checks.
* **Adaptive CIELAB & Blackhat Formulas (`_resolve_polarity()` & `_lab_masks()`):**
  * Reference luminance: `l_ref = p75(L[valid])` (or `roi_l` in `_resolve_polarity()`), `scale = clip((l_ref - 55.0) / 75.0, 0.0, 1.0)`.
  * `black_on_pink` thresholds: `a_min = round(133 + 3·scale)` (`133..136`), `ab_min = round(10 + 3·scale)` (`10..13`), `l_min = round(38 + 17·scale)` (`38..55`), `glare_l_min = round(95 + 40·scale)` (`95..135`), `bh_thresh = max(12, round(18 · (0.65 + 0.35·scale)))` (`12..18`).
  * **Dual Polarity Locks (`lock_pink_polarity=True`, `lock_white_polarity=True` in live mode):** Once `black_on_pink` is confirmed (`>= 3` frames), polarity remains locked for the entire run so exiting onto bright gray lab floor never flips to `black_on_white` and immediately triggers `TRACK LOST` (`speed = 0.0%`). `reset()` clears the lock for subsequent runs.

### 2.2 Single-Frame Detection Priority Table
| Priority | Condition | Centerline / Target Construction |
|---:|---|---|
| **1** | `dash_count >= 2` | Fits polynomial to up to `5` nearest dashes (`deg=2` if `>= 4` and `y_span >= 35 px`, else `deg=1`; raw dashes `6+` kept for far braking). Fuses with `edge_center_pts` if `edge_conf >= 0.75` and `dash_conf < 0.55`. Near-horizontal hairpins (`y_span < 14 px`, `<= 3` dashes with `y_span < 24 px`, or `has_arch_fold`) with `|dx| >= 12 px` project along the geometric unit tangent. |
| **2** | `dash_count == 1` & `len(edge_center_pts) >= 2` | Fits `edge_center_pts` and blends `raw_target_x = 0.55 * poly_x + 0.45 * dash_x`. Enters/stays in Wall-Hold if `not has_dual_border_lock` (`edge_conf < 0.72`) or angled `>= 38.0°` into active Hold. |
| **3** | `dash_count == 0` & `len(edge_center_pts) >= 2` | **`V3` Dash Anchor:** Dual-edge `L+R` with `d == 0` is rejected on cold entry and cannot break Wall-Hold; on an actively dash-anchored lane, tolerates at most `2` consecutive `d == 0` blink frames and rejects on the `3rd`. Single border (`1/0` or `0/1`) uses `xl ± _lane_half_width_ema` and enters Wall-Hold when `|lastW - 50| >= 25%`. |
| **4** | `len(edge_center_pts) < 2`, `dash_count < 2` | `_asphalt_mass_center()` geometric X-center in bottom half of BEV (`>= 220 px`, median width `<= 281.6 px`); enters Wall-Hold if sharp turn (`|lastW - 50| >= 25%`). |
| **5** | Off-surface (`pink_core < 400`, `asphalt_center_x is None`) or Hold expired | Immediate **`TRACK LOST`** (`speed = 0.0%`). |

### 2.3 Active Safety & Geometry Guards
| Guard | Exact Threshold / Formula | Purpose |
|---|---|---|
| **Glare-Crack Closing** | `7×7` `MORPH_ELLIPSE` on classification mask only | Bridges fluorescent glare breaks in borders without distorting dash centroids or edge scan coordinates. |
| **Calibrated Width Bounds** | `min_half_w = max(32.0, 0.62 * default_hw)` (`47.12 px` live); outlier reject `> 1.25 * default_hw` (`95 px`); EMA clamp `[0.75, 1.15] * default_hw` (`[57.0, 87.4] px`) | Rejects narrow empty pink islands and prevents adjacent-lane borders from inflating `_lane_half_width_ema` (`90–104 px`). |
| **Per-Frame `L ↔ R` Swap Lock** | `_is_border_swap()` (`edge_swap_guard_px = 32.0 px`) on every frame | Drops any candidate Left/Right border landing on the opposite border's previous polynomial. |
| **`V3` Dual-Edge `d == 0` Anchor** | Reject on cold entry / Wall-Hold break; allow `<= 2` consecutive `d == 0` blinks on active lane | Prevents empty pink islands from forming false `CONF 75%` live lanes or breaking Wall-Hold. |
| **Single-Border Dash Bounds** | `2.45 * _lane_half_width_ema` (`_get_road_x_bounds()`) | Excludes clipped opposite-border stubs while preserving curved centerline dashes. |
| **2D Icon/Sign Rejection** | `3-clique` within `r <= 36.0 px`, `min_chain_step_px = 18.0 px`, `pink_halo >= 0.70` | Rejects decorative signs/icons and non-pink clutter while preserving `~48 px` 1D lane dashes. |
| **Forward Chaining & Wall Barrier** | Step 1 `cy <= curr_y + 2.0 px` (`+10.0` after); `_segment_crosses_wall()` | Prevents backward dash chaining and blocks chains from jumping across solid road borders. |
| **Arch-Closing Guard** | `arch_min_gap = max(35.0, 0.60 * _lane_half_width_ema)` | Downgrades `edge_conf <= 0.30` when left/right borders converge into a blocking U-turn arch. |
| **Adaptive `LapVar` Blur Gate** | `_sharpness_ema` (`alpha = 0.04` when `lap_var >= 0.65·ema`); `d_scale = clip((blur_ratio - 0.55) / 0.20, 0, 1)`; `is_blurry = blur_ratio < 0.72` | Scales `D-term` by `d_scale` on blurred frames (keeping sharp frames `100%` unchanged) and blocks `d == 0` Wall-Hold release while blurred. |

### 2.4 Steering Control, Speed Scheduling & Wall-Hold State Machine
* **3-Layer Steering Controller (`process_frame()`):**
  1. **Asymmetric Rear-Axle Pure Pursuit:** `kappa = 2·x_v / L_d²`, `r_min = 0.125 m` (right) / `0.180 m` (left), `steer_gain = 1.25`, $C^1$ quadratic boost `alpha = 3.0` above `|steer_norm| = 0.50`, localized $C^1$ smoothstep center-softening `pp_center_soft_gain = 0.70` for `|u| < 0.35` (exact `1.0×` for `|u| >= 0.35`).
  2. **Cliff-Free Adaptive Lookahead (`_compute_lookahead_ratio()`):** Smoothly ramps straightaway `la` (`0.60 -> 0.45` over `far_dx ∈ [14, 35] px`, then smoothly into `corner_ratio` over `[35, 70] px`, blended continuously by `curvature_a`), with asymmetric EMA (`alpha_down = 0.80`, `alpha_up = 0.30`).
  3. **Continuous $C^0$ Heading-Invariant Bend Guard (`PP`, `d >= 3`):** Clamps `y_far >= min_obs_y` and `x_far ∈ [-40, bw + 40]`. Ramps `guard_alpha ∈ [0.0, 1.0]` smoothly over `|bend_dx| ∈ [30.0, 52.0] px` (or cross-center `|far_err| ∈ [10.0, 32.0] px`), blending `eff_tx`/`eff_y` toward the clamped bend target, attenuating opposing `d_term` and `bumper_offset` by `(1.0 - guard_alpha)`, and locking speed to corner floor once `guard_alpha >= 0.5`.
  4. **Blur-Damped Derivative Term:** `d_term = clip(6.5 * d_cte, -14.0, 14.0) * d_scale`.
  5. **Return-Aware Virtual Bumper:** Lowest-observed-row repulsion (`y ∈ [0.85·bh, 0.96·bh]`, `margin = 0.62 * half_w`, `k = 2.2`, max `±18.0%`, `edge_conf >= 0.45`), smoothly suppressed over `|d_cte| ∈ [0.15, 0.55]` when `bumper_offset * d_cte < 0` (already returning toward center), and suppressed (`0.0%`) during Wall-Hold.
* **4-Frame Same-Side Sharp-Turn Memory & State Hygiene:** Sustaining `|W - 50| >= 30%` for `>= 2` consecutive `PP` frames stores `_recent_sharp_turn_wheel` for up to `4` frames on the same side (cleared on `45..55%` straight deadband, side flip, `Wall-Hold` exit, or `reset()`), allowing `Wall-Hold` to arm cleanly across 1–3 weak `d=2` dip frames before `d <= 1`. Exiting `Wall-Hold` (`prev_hold > 0 -> PP`) or `TRACK LOST` (`-> PP`) across all branches (including `d >= 2`) resets `_smooth_poly = None`, `_smooth_target_x = None`, `_has_prev_cte = False`, and `_smooth_d_cte = 0.0`.
* **Horizon-Guarded Speed Planner (`_compute_speed()`):**
  * Evaluates bend/offset across a guaranteed `>= 40 px` vertical span (`y_spd_ref = min(bh - 1, max(la_y, y_far + 40))`) and requires forward reach `max(y_far, y_far_min) <= 0.42 * bh`, relaxing to **`0.48 * bh`** (and `d >= 3, chain_y_span >= 70 px`) ONLY when all 4 straightness gates pass (`|W - 50| <= 15%`, `spd_far_dx < 12 px`, `|a| < 0.0015`, `not is_bend_guard`).
  * Locks `min_speed` (`45.0` -> live corner floor) when `|wheel - 50.0| > 15.0` (`crooked_speed_floor_wheel_pct = 15.0`) or when `guard_alpha >= 0.5`; asymmetric slew (immediate braking, `0.22` acceleration).
  * Live throttle maps `[45.0, 95.0]` onto `[corner_floor, LIVE_SPEED_CAP]` (defaults `14.8% (0x93)–17.0%`, adjustable live via dashboard sliders; `PreCornerCoastBrake` is wired in `src/app.py` with default `0` frames / disabled).

```mermaid
stateDiagram-v2
    [*] --> Tracking
    Tracking --> WallHold: "|lastW-50|>=25% & (fallback or d<=1 w/ edge_conf<0.72)"
    WallHold --> WallHold: "d<=1 & angled>=38deg (h<=19) OR d==2 opp (H6) OR is_blurry/V3(d==0)"
    WallHold --> Tracking: "d>=3 OR (d>=2 same-side) OR (d==1 L/R=1/1 <38deg sharp) [full EMA/d_cte reset]"
    WallHold --> TrackLost: "h >= max_hold (40f w/ wall, 20f after 3f walls<800)"
    Tracking --> TrackLost: "Off-surface (pink_core<400 or asphalt None)"
    TrackLost --> Tracking: "Valid surface & lock reacquired [full EMA/d_cte reset]"
```

---

## 3. Interfaces, Calibration Schema & Simulator CLI

### 3.1 FastAPI Web Dashboard Endpoints (`src/app.py`)
| Method & Path | Purpose |
|---|---|
| `GET /`, `/static/*`, `GET /video_feed` | Pit-Wall Web Dashboard (`src/static/{index.html,styles.css,app.js}`, `Cache-Control: no-cache`) & zero-poll MJPEG stream. |
| `GET /api/status` | Live telemetry (`mode` [default `live:auto`], `running`, `paused`, `wheel`, `speed`, `laps`, `lap_count`, `current_lap_s`, `last_lap_s`, `best_lap_s`, `lap_times`, `off_track`, `fps`, `ctrl_fps`, `stream_fps`, `dt_ms`, `rtsp_status`, `speed_cap`, `corner_floor`, `corner_floor_raw_hex`, `calibration`, `available_videos`, `artifacts`). |
| `POST /api/mode`, `/api/options`, `/api/upload_video` | Switch mode (`live:auto` [default], `live:manual`, `simulator`, `simulator:*`, `video:<filename>`), update finite-checked options (`show_overlay`, `record_live`, `speed_cap`, `corner_floor`, `manual_speed`, `sim_direction`, `sim_speed_mult` in `{0.5, 1.0, 2.0}`), upload `.mp4` (`<= 500 MB`) into an ephemeral session-only temp directory (auto-cleaned on shutdown). |
| `POST /api/start`, `/api/stop`, `/api/pause`, `/api/step`, `/api/snapshot` | Session lifecycle (`503` guard if worker thread fails to join in `6.0 s`; joins `_raw_copy_thread`, resets `HybridLapCounter`, and clears stale run artifacts before starting), plus paused `←`/`→` frame stepping (`delta: -1 | 1`) via a 75-frame display ring buffer in Simulator & Video modes. |
| `POST /api/emergency_stop`, `POST /api/manual`, `WS /ws/manual` | Immediate atomic E-STOP (`0.0%` throttle, `50.0%` steer), NaN-guarded manual control (`503` on UDP `OSError`), and `touch_watchdog()` keepalive. |
| `GET /download/all.zip`, `GET /download/{filename}` | Joins `_raw_copy_thread`, then downloads `raw.mp4`, `overlay.mp4`, `telemetry.csv` (8 columns: `time, frame, wheel, speed, lap_count, current_lap_s, last_lap_s, best_lap_s`; trailing 4 populated in Live/Video), `snapshot.jpg` (`409` guard on active run except `snapshot.jpg`), or bundled `rc_run_artifacts.zip` (`404` when no run artifacts exist; stale artifacts cleared on startup and run start). |

### 3.2 Calibration Profile Schema (`src/hardware/calibration.py` -> `car_calibration.json`)
| Field | Default | Clamped Bounds | Module |
|---|---:|---|---|
| `steering_trim_raw` | `-2` | `[-20, 20]` | Module 1 (straight trim) |
| `min_turn_radius_right_m` / `_left_m` | `0.125` / `0.180` | `[0.08, 0.50]` m | Module 2 (slow kinematic circles) |
| `live_corner_floor` | `14.8` | `[9.0, 15.0]` % (`[14.0, 16.0]` UI slider) | Module 3 (full-lock stall floor) |
| `wheelbase_m` / `camera_blind_spot_m` | `0.040` / `0.088` | `[0.02, 0.30]` m | Geometry |
| `use_custom_ipm`, `ipm_top/bot_cx_ratio`, `ipm_top/bot_half_w_ratio`, `bev_px_to_meters` | `False` (default A4) | Clamped per physical bounds | Module 4 (A4 IPM alignment) |

### 3.3 Realistic Simulator CLI Flags (`run_sim.py`)
* `--track {pink_realistic,white_realistic,dark_realistic} --direction {cw,ccw} --latency-ms 200 --speed-cap 16.0 --duration 60 --headless --no-video`
* **Lighting Profiles (`--lighting`):** `normal` (default), `dim` (`L~85, A~141, A-B~17`), `uneven` (world spatial gradient, dim U-turn shadow, glare patch, far-BEV chroma fade `A_top~138`, `0.40s` AE lag).
* **Deterministic Vision Faults (`--faults` / `--fault-profile standard --seed 42`):** `5–8f` focus blur bursts, `1f` border contrast flickers, `1–2f` top-edge 2-blob noise, and `±1.0°` AR(1) optical pitch micro-jitter.

---

## 4. Verification Matrix

| Layer | Suite / Benchmark | Verified Status |
|---|---|---|
| **Automated Unit & API Tests** | `python -m unittest tests/test_system.py -v` | **`99/99` PASS (`0 skipped`)** (~11 s, isolated from `car_calibration.json`) |
| **Hardware & Thread Safety** | Atomic `_estop_latched`, `0.5 s` command-age watchdog + `touch_watchdog()`, NaN/Inf clamping (`H1`), UDP heartbeat reset (`H2`), `503` stop/manual guards (`H4`), `VideoStream` validation & stats | Verified in `tests/test_system.py` |
| **Realistic Sim-to-Real Matrix** | `pink_realistic` (`CW` clean & `combined_stress`), `white_realistic` (`CW`), `dark_realistic` (`CW` & `CCW`) (`seed=42`, `60 s`, `200 ms` FIFO) | `2–3` laps each, **`0` off-track (`0f`)**, **`0.00% TRACK LOST`** |
| **Live Track Milestones** | Golden Regression Suite (`data/runs/` + `docs/media/`) | **`5` laps/min `0.00% LOST` on white track**, `~3.8` laps/min `0.00% LOST` on pink track (`run_flr148`), `~8` consecutive laps (`run_45`), `60.7 s` 3 laps `0.00% LOST` (`run61`), gray-floor stop verified (`run68`/`run69`) |
