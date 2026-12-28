# System Architecture — Real-Time Autonomous RC Car

This document describes the end-to-end architecture of the autonomous micro-RC driving system, covering real-time video ingestion, the 6-stage computer vision & Pure Pursuit control pipeline, the Wall-Hold safety state machine, hardware calibration, and the Sim-to-Real validation suite.

---

## 1. High-Level System Overview

```mermaid
flowchart LR
    subgraph Hardware ["Physical WiFi FPV RC Car"]
        CAM["Onboard FPV Camera<br/>640×360 @ 25 FPS (RTSP/H.264)"]
        UDP["WiFi RC Chassis<br/>16-Byte UDP Control (40 Hz Heartbeat)"]
    end

    subgraph PC ["Host PC — FastAPI + OpenCV"]
        VS["VideoStream<br/>FFmpeg yuv420p (nobuffer)"]
        VC["LaneController<br/>6-Stage Vision & Control (~4–7 ms)"]
        CAL["Calibration Loader<br/>car_calibration.json (clamped)"]
        APP["FastAPI Server (src/app.py + src/static/)<br/>MJPEG Stream + Pit-Wall Dashboard + HybridLapCounter"]
        CC["CarController<br/>Thread-Safe UDP + Watchdog"]
    end

    subgraph Sim ["Offline & Sim-to-Real Validation"]
        RSIM["Realistic Sim-to-Real<br/>[1] Pink [2] White [3] Dark (200 ms FIFO)"]
        VID["Offline Replay<br/>run_video.py / Session Temp Upload"]
    end

    CAM -->|RTSP UDP (default)| VS
    VS --> VC
    CAL -.->|live profile + trim| VC
    CAL -.->|servo trim| CC
    VC -->|wheel%, speed%, overlay| APP
    APP -->|UDP drive cmd| CC
    CC -->|16-byte UDP| UDP

    RSIM --> VC
    VID --> VC
```

### Key Runtime Characteristics
- **Processing budget:** `~4–7 ms/frame` on CPU (`> 140 FPS` capacity vs. `25 FPS` camera rate).
- **End-to-end live latency:** `~200 ms` (`~5` frames at `25 FPS`) dominated by camera H.264 encoding, RTSP transport, and servo actuation.
- **Deterministic test isolation:** `tests/test_system.py`, `run_video.py`, and `run_sim.py` bypass local `car_calibration.json` files by default (`run_sim.py` supports explicit opt-in via `--use-calibration`).

---

## 2. Six-Stage Vision & Control Pipeline (`src/vision_core.py`)

```mermaid
flowchart TD
    S1["1. Input & Expanded IPM BEV<br/>640×360 FPV → 400×251 BEV (k=1.25, y_bot=0.96)<br/>+ eroded valid_bev_mask (excludes out-of-FOV triangles)"]
    S2["2. Surface Polarity & CIELAB Masking<br/>white_on_dark | locked black_on_white | locked black_on_pink<br/>(adaptive A/A-B/L) + 7×7 elliptical glare-crack closing"]
    S3["3. Border Raycast, V3 Anchor & Dash Chaining<br/>Per-frame L↔R swap lock + V3 d==0 anchor + bottom-seed chaining<br/>(step-1 forward-only cy≤curr_y+2, _segment_crosses_wall)"]
    S4["4. Trajectory Fitting, Blur Gate & Bend Guard<br/>5-dash steering polynomial (raw 6+ for far braking)<br/>+ LapVar Blur Gate + Directional Bend Guard (d≥3)"]
    S5["5. Clean 3-Layer Steering Controller<br/>Layer 1: Asymmetric Pure Pursuit + C¹ boost (α=3.0) + c=0.70 soft center<br/>Layer 2: Blur-damped CTE D-term (kd=6.5, ±14%)<br/>Layer 3: Return-Aware Virtual Bumper (0.85–0.96 bh, ±18%)"]
    S6["6. Speed Planner & Wall-Hold Safety Machine<br/>40px-span horizon + crooked-car gate (|W-50|>15%)<br/>+ Unified Wall-Hold (40f/20f caps) & Frame-1 TRACK LOST"]

    S1 --> S2 --> S3 --> S4 --> S5 --> S6
```

![Six-Stage Vision & Control Pipeline](docs/media/pipeline_stages.png)
*Real onboard FPV frame (`640×360`) transformed into the calibrated `400×251` metric Bird's-Eye View (road corridor, walls, dashes, and fitted trajectory) and projected back as the final Pure Pursuit control HUD.*

### Stage-by-Stage Summary
1. **Expanded Metric BEV (`process_frame()` IPM warp):**
   - Projects `640×360` FPV frames onto a calibrated `400×251` Bird's-Eye View (`k = 1.25` horizontal FOV expansion, `y_bot = 0.96` bottom extension, isotropic `1/880 m/px`) preserving the A4-calibrated `3.91×` perspective ratio.
   - Warps an eroded `valid_bev_mask` (`7×7` kernel) and fills out-of-FOV triangles with median surface luminance before `MORPH_BLACKHAT(15, 15)` so black warp borders never create false dashes or walls.
2. **Surface Polarity & Glare-Immune Classification (`_resolve_polarity`, `_lab_masks`):**
   - Supports three track surfaces: `white_on_dark` (asphalt), `black_on_white` (white Bristol paper, locked via `lock_white_polarity=True`), and `black_on_pink` (pink vinyl mat, illumination-adaptive CIELAB `a_min = 133..136`, `ab_min = 10..13`, `l_min = 38..55`, locked via `lock_pink_polarity=True`).
   - Uses a `7×7` elliptical morphological closing (`cv2.MORPH_ELLIPSE`) **strictly for connected-component border vs. dash classification**, bridging fluorescent glare cracks in borders without altering un-closed pixel geometry for dash centroids or border edges.
3. **Border Raycast & Forward-Only Dash Chaining (`_extract_corridor_edges`, `_scan_continuous_edges`, `_chain_bev_dashes`):**
   - Dual-border raycasting scans outward from the lane seed on `walls_mask` with an arch-closing guard (`xr - xl < 35 px`) to prevent fake center points through horizontal U-turn walls.
   - Dash chaining prioritizes bottom-most/closest seeds (`y - 0.15 * |x - bw/2|`), enforces forward-only step-1 progression (`cy <= curr_y + 2.0`), and rejects any hop crossing a black border (`_segment_crosses_wall`).
4. **Steering Fit & Horizontal Tangent Guard:**
   - Fits `poly_coeffs` to at most the **5 nearest dashes** (`max_poly_fit_dashes = 5`) so an upcoming opposite S/U bend does not flatten current-turn steering, while retaining raw dashes `6+` for early far-lookahead braking.
   - When dashes lie nearly horizontal in tight hairpins (`y_span < 14 px`, or `<= 3` dashes with `y_span < 24 px`, or `has_arch_fold`), replaces ill-conditioned `x(y)` fitting with **geometric unit tangent projection** (guarded by `|dx| >= 12 px`).
5. **Strict 3-Layer Steering Controller:**
   - **Layer 1 — Asymmetric Physical Pure Pursuit:** Computes curvature from the true rear axle (`y_v = wheelbase_m + camera_blind_spot_m + dy_bev_m = 0.040 + 0.0755 + dy_bev_m`), maps curvature asymmetrically (`R_right = 0.125 m` vs. `R_left = 0.180 m`, `steer_gain = 1.25`), applies a $C^1$-smooth quadratic boost (`alpha = 3.0`) above `|s| = 0.50`, localized $C^1$ center-softening (`c = 0.70` for `|u| < 0.35`), a cliff-free straightaway lookahead ramp (`la >= 0.45`, asymmetric EMA `alpha_down = 0.80`, `alpha_up = 0.30`), and a continuous $C^0$ Bend Guard (`guard_alpha` over `|bend_dx| ∈ [30, 52] px`, `d >= 3`).
   - **Layer 2 — Blur-Damped Derivative Damping (`kd_cte = 6.5`):** Clamped to `±14%` and scaled by the adaptive `LapVar` Blur Gate (`d_scale`).
   - **Layer 3 — Return-Aware Lowest-Observed-Row Virtual Bumper:** Evaluates border proximity strictly on observed BEV rows (`y in [0.85·bh, 0.96·bh]`, zero downward extrapolation), applying up to `±18%` corrective nudge when encroaching past `bumper_margin_pct = 0.62`, smoothly suppressed when `d_cte` indicates return toward center (`|d_cte| ∈ [0.15, 0.55]`) and suppressed during Wall-Hold.
6. **Speed Planner (`_compute_speed`):**
   - Evaluates forward offset across a `>= 40 px` vertical span (`max(y_far, y_far_min) <= 0.42 * bh`, relaxing to `0.48 * bh` when all 4 straightness gates pass), locks `min_speed` when crooked (`|wheel - 50| > 15%`) or in Bend Guard (`guard_alpha >= 0.5`), and modulates speed from curvature and steering angle.
   - In live mode (`src/app.py`), maps normalized speed onto `[corner_floor, LIVE_SPEED_CAP]` (default `14.8% (0x93)–17.0%`, adjustable live via dashboard sliders), except `TRACK LOST` which unconditionally outputs `0.0%`. Includes a `4-frame Same-Side Sharp-Turn Memory` for Wall-Hold arming and an optional `PreCornerCoastBrake` (disabled by default, `0` frames).

### Key Design Decisions & Empirical Trade-Offs
- **Classic CV (IPM + CIELAB + Pure Pursuit) vs. End-to-End Deep Learning:** Runs in `~4–7 ms/frame` on CPU only (`>140 FPS` capacity), requires zero per-track dataset labeling or retraining, provides deterministic frame-level debuggability via overlay HUD/telemetry, and generalizes automatically across all 3 track polarities (`black_on_pink`, `black_on_white`, `white_on_dark`).
- **EMA Smoothing vs. 2D Kalman Filter (A/B Verified):** Controlled offline A/B replay across 4 real FPV recordings showed that replacing lightweight EMA with a 2D Kalman filter increased straight-line steering jitter (`Str |ΔW|`) by `12%–20%` (`4/4` videos); it was therefore rejected in favor of simple asymmetric EMA (KISS).
- **Glare-Immune Morphology & Blur Gate:** `7×7` elliptical closing is strictly isolated to connected-component border-vs-dash classification so un-closed dash centroids and border edges remain geometrically sharp, while the adaptive `LapVar` Blur Gate scales down `D-term` derivative noise only on blurred frames (leaving sharp frames `100%` unchanged).

---

## 3. Unified Wall-Hold & `TRACK LOST` Safety State Machine

```mermaid
stateDiagram-v2
    [*] --> TrackLock: Valid dashes (d≥2) or dual borders

    TrackLock --> WallHold: Sharp turn (|lastW-50|≥25%) AND<br/>(fallback OR weak single-feature d≤1 & L^R)
    TrackLock --> TrackLost: Off-surface (pink_core<400 or<br/>white l_p75<110)

    WallHold --> TrackLock: Confirmed re-acquisition<br/>(d≥2 OR dual borders L&R conf≥0.72)
    WallHold --> WallHold: Hold lastW (suppress Bumper)<br/>count ≤ 40f (wall≥800px / ≥2 edges)<br/>OR count ≤ 20f (no clear wall)
    WallHold --> TrackLost: Off-surface (Frame 1)<br/>OR Hold cap expired

    TrackLost --> TrackLock: Surface & valid lock restored
    TrackLost --> TrackLost: Hard motor stop (speed = 0.0%)
```

---

## 4. Live Configuration Parameters (`VisionConfig.for_live_camera()`)

| Parameter | Live Default (`for_live_camera()`) | Base `VisionConfig()` (internal fallback) | Purpose |
| :--- | :---: | :---: | :--- |
| `bev_width × bev_height` | `400 × 251` | `320 × 240` | Expanded metric BEV (`k = 1.25`, `y_bot = 0.96`) |
| `ipm_top_y / bot_y` | `0.60 / 0.96` | `0.58 / 0.90` | Live camera horizon vs. base fallback horizon |
| `ipm_top_cx / bot_cx` | `0.5137 / 0.4755` | `0.50 / 0.50` | A4-calibrated camera yaw alignment |
| `bev_px_to_meters` | `1 / 880` | `1 / 320` | Isotropic metric BEV scale |
| `wheelbase_m` | `0.040 m` | `0.100 m` | Rear-to-front axle distance |
| `camera_blind_spot_m` | `0.0755 m` | `0.140 m` | Front axle to BEV bottom (`y = 0.96` live) |
| `min_turn_radius_right / left` | `0.125 / 0.180 m` | `0.0 / 0.0` (symmetric) | Physical `25 cm` R vs. `36 cm` L turning diameters |
| `steer_gain / progressive_alpha` | `1.25 / 3.0` | `1.28 / 0.0` | Live Pure Pursuit gain + $C^1$ hairpin authority |
| `lookahead (str / def / sharp)` | `0.60 / 0.38 / 0.25` | `0.56 / 0.45 / 0.34` | Adaptive BEV lookahead ratios |
| `la_ema_alpha_down / up` | `0.80 / 0.30` | `0.80 / 0.30` | Fast corner attack / responsive straight release |
| `bumper_margin / max_steer` | `0.62 / 18.0%` | `0.56 / 26.0%` | Return-aware lowest-observed-row Virtual Bumper |
| `wall_hold_max / border_max` | `20 / 40 frames` | `20 / 40 frames` | Blind turn-hold caps (`0.80 s` / `1.60 s`) |
| `live_corner_floor / cap` | `14.8% (0x93) / 17.0%` | N/A | Live motor stall floor & straight ceiling |

---

## 5. Hardware Calibration & Profile Architecture

Per-car physical calibration is managed by `calibrate.py` and loaded centrally by `src/hardware/calibration.py` (`load_calibration()`):

- **4 interactive modules:**
  1. **Module 1:** Straight-line servo trim (`steering_trim_raw`, clamped `[-20, 20]`).
  2. **Module 2:** Slow kinematic turning radii (`min_turn_radius_right_m`, `min_turn_radius_left_m`, clamped `[0.08, 0.50] m`) + optional fast-speed lateral slip diagnostic (`slip_*_pct`, metadata only).
  3. **Module 3:** Full-right and full-left stall-threshold sweep (`live_corner_floor`, clamped `[9.0, 15.0]%`).
  4. **Module 4:** A4 sheet IPM measurement at `y = 0.60` / `0.90` with perspective ratio sanity check (`2.5×–5.0×`) and visual BEV confirmation.
- **Safety & isolation:** `car_calibration.json` and `car_profiles/` are `.gitignore`d so physical per-car values stay local. Startup logs in `src/app.py` print the active profile summary (`trim`, `R_right/R_left`, `floor`, `custom IPM`).

---

## 6. Sim-to-Real Validation Architecture

| Simulator | Tracks | Vehicle Model | Latency | Vision Profile |
| :--- | :--- | :--- | :---: | :--- |
| **Realistic Sim-to-Real** (`src/realistic_sim.py`) | `[1] pink_realistic`, `[2] white_realistic`, `[3] dark_realistic` (`CW` / `CCW`) | Asymmetric `RealisticVehicle` (`25/36 cm`, servo slew `0.20 s`, inertia) | `200 ms` (`5`-frame FIFO @ 25 FPS) | `VisionConfig.for_live_camera()` |

All three realistic tracks share an identical C-shaped physical track layout with tight 180° U-turns and closely spaced parallel return lanes so `black_on_pink`, `black_on_white`, and `white_on_dark` vision behavior can be compared cleanly in controlled A/B tests, backed by a Virtual A4 perspective verification test (`< 5%` scale error, `< 3%` parallelism error).
