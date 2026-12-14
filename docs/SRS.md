# Software Requirements Specification (SRS) — v2.0

**Project:** Real-Time Autonomous Control of RC Cars (Ex4: The Amazing Race)  
**Scope:** Real-time FPV vision & Pure Pursuit controller, Wall-Hold safety system, physical WiFi car interface & calibration, Legacy & Realistic Sim-to-Real simulators, and KISS Web Dashboard.

---

## 1. Functional Requirements

### 1.1 Computer Vision & Trajectory Perception (`src/vision_core.py`)
| ID | Requirement | Current Implementation |
| :--- | :--- | :--- |
| **FR-V1** | **Multi-Surface Polarity** | Detects `white_on_dark` (asphalt), `black_on_white` (white Bristol mat, locked once acquired in live mode via `lock_white_polarity=True`), and `black_on_pink` (pink vinyl mat, CIELAB `A >= 142`, `A - B >= 16`, `L >= 55`). |
| **FR-V2** | **Calibrated Metric BEV** | Live profile warps `640×360` FPV to `400×251` BEV (`k = 1.25`, `y_bot = 0.96`, `1/880 m/px`, `3.91×` A4 perspective ratio). Eroded `valid_bev_mask` excludes out-of-FOV black triangles from all masks and raycasts. |
| **FR-V3** | **Glare-Immune Separation** | `7×7` `MORPH_ELLIPSE` closing bridges fluorescent glare cracks **strictly for connected-component border vs. dash classification**, preserving un-closed pixel geometry for dash centroids and border scans. |
| **FR-V4** | **Forward Chaining & Fitting** | Dual-border raycast with arch-closing guard (`xr - xl < 35 px`); bottom-seed dash chaining with forward-only step 1 (`cy <= curr_y + 2.0`) and `_segment_crosses_wall`; steering polynomial capped to `5` nearest dashes (raw dashes `6+` retained for far braking). |
| **FR-V5** | **Hairpin Tangent Guard** | When dashes are near-horizontal (`y_span < 14 px`, `<= 3` dashes with `y_span < 24 px`, or `has_arch_fold`) and horizontal progression is real (`|dx| >= 12 px`), projects the Pure Pursuit target along the geometric unit tangent. |

### 1.2 Steering, Speed & Safety Control (`src/vision_core.py`, `src/app.py`)
| ID | Requirement | Current Implementation |
| :--- | :--- | :--- |
| **FR-C1** | **Strict 3-Layer Steering** | (1) Asymmetric rear-axle Pure Pursuit (`wheelbase = 0.040 m`, `blind_spot = 0.0755 m`, `R_right = 0.125 m`, `R_left = 0.180 m`, `steer_gain = 1.25`) + $C^1$ quadratic boost (`alpha = 3.0` above `|s| = 0.50`) + asymmetric lookahead EMA (`0.80` down / `0.22` up); (2) CTE D-term (`kd_cte = 6.5`, `±14%`); (3) lowest-observed-row Virtual Bumper (`y in [0.85·bh, 0.96·bh]`, `±18%`, suppressed in Wall-Hold). |
| **FR-C2** | **Adaptive Speed Planner** | Normalized speed (`0.0–1.0`) from curvature, far-dx, and sharp steering angle (`|wheel - 50| >= 30%` -> `min_speed`). Live mode maps onto `[live_corner_floor, LIVE_SPEED_CAP]` (default `14.0%–16.0%`). |
| **FR-C3** | **Unified Wall-Hold & Stop** | Sharp-turn (`|lastW - 50| >= 25%`) degradation to fallback or weak single-feature (`d <= 1 & L^R`) enters Wall-Hold (`40` frames with clear wall `walls_px >= 800` or `>= 2` edges; `20` frames otherwise). Hold expiration or off-surface loss (`pink_core < 400` / `l_white_p75 < 110`) immediately commands **`TRACK LOST` (`speed = 0.0%`)**. |
| **FR-C4** | **Overlay Telemetry** | Renders road surface mask, cyan borders, magenta dashes, yellow fitted centerline, orange near / green far lookahead dots, active state banner, and `Wheel%` / `Speed%` HUD. |

### 1.3 Physical Hardware & Calibration (`src/hardware/`, `calibrate.py`)
| ID | Requirement | Current Implementation |
| :--- | :--- | :--- |
| **FR-H1** | **Low-Latency Video & Control** | FFmpeg `yuv420p` RTSP stream (`nobuffer+discardcorrupt`, `-reorder_queue_size 0`, latest-frame slot) + thread-safe 16-byte UDP `CarController` (`40 Hz` heartbeat, fail-safe neutral stop, consecutive `OSError` guard). |
| **FR-H2** | **Unified Car Calibration** | `calibrate.py` provides 4 interactive modules (trim, slow radii + fast slip check, both-lock stall floor, A4 IPM visual BEV confirmation) saved to gitignored `car_calibration.json` via `src/hardware/calibration.py` with physical clamping. |
| **FR-H3** | **Deterministic Isolation** | Unit tests (`tests/test_system.py`), simulators (`run_sim.py`), and offline replay (`run_video.py`) ignore local `car_calibration.json` files on disk. |

### 1.4 Simulation & Web Dashboard (`src/simulator.py`, `src/realistic_sim.py`, `src/app.py`)
| ID | Requirement | Current Implementation |
| :--- | :--- | :--- |
| **FR-S1** | **Legacy & Realistic Sims** | 3 legacy tracks (`[1] lab`, `[2] original`, `[3] white`, `0 ms` latency) + 2 realistic Sim-to-Real tracks (`[4] pink_realistic`, `[5] white_realistic`, unified C-track geometry, `200 ms` 5-frame FIFO latency @ `25 FPS`, `[D]` CW/CCW, `[X]` `1x/2x`). |
| **FR-W1** | **3-Tab Web Dashboard** | FastAPI + MJPEG dashboard with **Live Drive** (`live:manual` WebSocket + `live:auto`, `SPACE` E-Stop), **Simulator** (`[1]–[5]`, `CW/CCW`, `1x/2x`), and **Recorded Video** (local `data/` + `/api/upload_video`), plus artifact downloads (`rc_run_artifacts.zip`). |

---

## 2. Non-Functional Requirements

| ID | Metric | Target | Verified Status |
| :--- | :--- | :--- | :--- |
| **NFR-1** | **Per-Frame CPU Latency** | `< 15 ms/frame` (`> 65 FPS`) | `~4–7 ms/frame` on CPU |
| **NFR-2** | **Sim-to-Real Reliability** | `0` off-track over `60 s` on all 7 track configs | `0` off-track (`3` legacy + `4` realistic CW/CCW) |
| **NFR-3** | **Fail-Safe Stopping** | `0.0%` throttle on Frame-1 off-surface, Hold expiry, or E-Stop | Verified in unit tests & live runs |
| **NFR-4** | **Automated Regression** | Deterministic unit & FastAPI integration suite | `42/42` `unittest` checks passing |
| **NFR-5** | **Code Hygiene** | Pure Python + OpenCV/NumPy/FastAPI; local calibrations & videos gitignored | Enforced via `.gitignore` |
