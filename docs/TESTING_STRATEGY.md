# Testing Strategy & Verification Benchmarks

Our verification strategy combines fast deterministic unit/API tests with a 5-scenario closed-loop realistic simulator benchmark matrix (covering all 3 track polarities + combined optical stress) and real-video regression checks.

---

## 1. Testing Pyramid

```mermaid
flowchart TD
    L3["Tier 3: Real-Video & Live-Track Regression<br/>data/milestone_run28, pink/white FPV logs + overhead sync"]
    L2["Tier 2: 5-Scenario 60s Realistic Simulator Matrix<br/>pink / white / dark (200 ms FIFO, CW/CCW + combined_stress)"]
    L1["Tier 1: 99 Automated Unit & FastAPI Integration Tests<br/>python -m unittest tests/test_system.py -v (~11s, 0 skipped, 100% deterministic)"]

    L1 --> L2 --> L3
```

---

## 2. Tier 1 — Automated Unit & Integration Suite (`tests/test_system.py`)

Run with:
```powershell
python -m unittest tests/test_system.py -v
```

Currently **99 automated tests** (`0 skipped`) covering:
- **Vision & Polarity:** `white_on_dark`, `black_on_white` (locked via `lock_white_polarity=True`), and `black_on_pink` (adaptive CIELAB/blackhat thresholds, locked via `lock_pink_polarity=True` so bright gray floor immediately triggers `TRACK LOST` with `speed = 0.0`).
- **Expanded BEV & Geometry:** Virtual A4 scale/parallelism invariance under `400×251` (`k = 1.25`, `y_bot = 0.96`), `valid_bev_mask`, rear-axle `y_v = wheelbase_m + camera_blind_spot_m + dy_bev_m`, calibrated `min_half_w` island rejection, `_lane_half_width_ema` outlier rejection & `[0.75, 1.15]` clamp, per-frame `L ↔ R` swap lock, and `V3` dual-edge `d == 0` dash anchor.
- **Glare, Blur & Chaining:** `7×7` elliptical glare-crack closing, `3-clique` + `pink_halo` sign filters, forward-only wall-bounded dash chaining, geometric tangent projection, and adaptive `LapVar` Blur Gate (`D-term` damping + `d == 0` Hold blur guard).
- **3-Layer Control & Safety:** $C^1$ progressive steering boost (`alpha = 3.0`), localized $C^1$ center-softening (`c = 0.70`), cliff-free straightaway `la_ratio` (`alpha_up = 0.30`), directional Heading-Invariant Bend Guard (`d >= 3`), Return-Aware Virtual Bumper, full `HOLD`/`LOST -> PP` state resets, `40 px`-span speed horizon + crooked-car gate (`|W - 50| > 15%`), and unified Wall-Hold (`40f`/`20f` caps with 3-frame low-walls debounce, `38.0°` slope guard, `H6 @ 25%`).
- **Hardware Safety & Calibration:** Atomic `_estop_latched`, `0.5 s` command-age watchdog + `touch_watchdog()`, `VideoStream` validation & live FPS decay, central JSON clamping, and strict test isolation from `car_calibration.json`.
- **Simulators, Lap Counter & Web API:** Realistic track switching (`pink_realistic`, `white_realistic`, `dark_realistic`, `CW`/`CCW`), calibrated `dim`/`uneven` lighting + deterministic `--faults`, `white_on_dark` curb `walls_mask` exclusion of interior dashes, standalone read-only `HybridLapCounter` (stationary launch skip, turn+time arming, peak lock + cooldown, `reset()`, exception isolation), FastAPI endpoints (`/api/mode`, `/api/status`, ephemeral session-only `/api/upload_video`, `0.5x/1x/2x` playback speed, paused `POST /api/step` display-buffer stepping, stale-artifact cleanup on startup & unrecorded runs, mid-run `409` download guard), and defensive input guards.

---

## 3. Tier 2 — 5-Scenario 60s Realistic Simulator Matrix (`seed=42`)

Every vision or control change must keep **all 5 realistic configurations at `0` off-track and `0.00% TRACK LOST`**:

| # | Track | Polarity | Direction | Profile | Command |
| :---: | :--- | :--- | :---: | :--- | :--- |
| 1 | `pink_realistic` | `black_on_pink` | CW | clean (`200 ms`) | `python run_sim.py --track pink_realistic --direction cw --headless --no-video --duration 60 --seed 42` |
| 2 | `pink_realistic` | `black_on_pink` | CW | `combined_stress` (`uneven` + `--faults`) | `python run_sim.py --track pink_realistic --direction cw --lighting uneven --faults --headless --no-video --duration 60 --seed 42` |
| 3 | `white_realistic` | `black_on_white` | CW | clean (`200 ms`) | `python run_sim.py --track white_realistic --direction cw --headless --no-video --duration 60 --seed 42` |
| 4 | `dark_realistic` | `white_on_dark` | CW | clean (`200 ms`) | `python run_sim.py --track dark_realistic --direction cw --headless --no-video --duration 60 --seed 42` |
| 5 | `dark_realistic` | `white_on_dark` | CCW | clean (`200 ms`) | `python run_sim.py --track dark_realistic --direction ccw --headless --no-video --duration 60 --seed 42` |

---

## 4. Closed-Loop Tuning & Benchmark Methodology

Rather than ad-hoc parameter tweaking on the floor, every perception or control change follows a disciplined **5-step closed-loop iteration cycle** with strict rollback on any regression:

1. **Physical Calibration (`calibrate.py` -> `car_calibration.json`):** Measure per-car servo trim, slow kinematic turning radii (`R_right`, `R_left`), full-lock stall floor (`live_corner_floor`), and A4 IPM geometry before tuning control logic.
2. **Tier 1 — Fast Deterministic Unit & API Gate (`tests/test_system.py`):** Verify all `99/99` unit/integration tests pass (`~11 s`, `0 skipped`, isolated from local `car_calibration.json`).
3. **Tier 2 — 60s Realistic Simulator Matrix (`run_sim.py`, `seed=42`):** Run headless `60 s` benchmarks across all 3 polarities + `combined_stress` (`200 ms` FIFO); require `0` off-track frames and `0.00% TRACK LOST`.
4. **Tier 3 — Offline A/B Golden-Video Replay:** Replay candidate changes against archived real FPV recordings (`raw.mp4` + `telemetry.csv`) to verify straight-line smoothness (`Str |ΔW|`), mode stability, and zero regressions before touching hardware.
5. **Live Floor Verification & Rollback Discipline:** Run on the physical track with `telemetry.csv` + synchronized overhead video; if live closed-loop behavior regresses (e.g., `PreCornerCoastBrake` stiction stalls or reduced `kd_cte` oscillation), immediately revert to the last golden checkpoint.

---

## 5. Quantitative Benchmark KPIs & Verified Results

### Target KPIs
- **Tier 2 Simulator Safety:** `0` off-track frames and `0.00% TRACK LOST` across all 5 `60 s` realistic scenarios (`seed=42`, `200 ms` FIFO).
- **Real-Time CPU Budget:** `< 10 ms/frame` average vision/control time (`> 100 FPS` headroom for a `25 Hz` RTSP stream).
- **Steering Smoothness & Polarity Safety:** Low straightaway jitter (`Str |ΔW| < 1.5%` in sim), zero false polarity flips on off-mat frames (`wood` / `gray floor`).

### Verified 5-Scenario 60s Realistic Simulator Results (`seed=42`, `run_sim.py` defaults `CAP 16.0% / FLR 14.5%`)

| Track | Direction | Profile | Detected Polarity | Laps | Off-Track (ev / f) | `TRACK LOST %` (f) | `Str \|ΔW\|` | Status |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `pink_realistic` | `CW` | clean | `black_on_pink` | `3` | `0 (0f)` | `0.00% (0f)` | `0.92` | **PASS** |
| `pink_realistic` | `CW` | `combined_stress` (`uneven` + `--faults`) | `black_on_pink` | `2` | `0 (0f)` | `0.00% (0f)` | `1.16` | **PASS** |
| `white_realistic` | `CW` | clean | `black_on_white` | `2` | `0 (0f)` | `0.00% (0f)` | `0.87` | **PASS** |
| `dark_realistic` | `CW` | clean | `white_on_dark` | `3` | `0 (0f)` | `0.00% (0f)` | `0.88` | **PASS** |
| `dark_realistic` | `CCW` | clean | `white_on_dark` | `3` | `0 (0f)` | `0.00% (0f)` | `1.14` | **PASS** |

### Offline A/B Ablation Highlights (Real FPV Recordings)
- **EMA vs. 2D Kalman Filter:** Keeping lightweight EMA reduced straight-line steering jitter (`Str |ΔW|`) by `12%–20%` across `4/4` real recordings compared to a 2D Kalman filter.
- **Adaptive `LapVar` Blur Gate:** Reduced blur-induced steering spikes by `~11.7%` on motion-blurred frames while keeping sharp frames `100%` unchanged.
- **Per-Frame `L ↔ R` Border Swap Lock:** Reduced left/right border identity swaps by `63%–80%` across tight turns and parallel-lane transitions.

### Reverted Experiments (Empirical Rollback Evidence)

| Experiment Tested | Observed Empirical Regression | Engineering Outcome |
| :--- | :--- | :--- |
| **2D Linear Kalman Filter on `target_x`** (`tau_lead = 0.08 s`) | Offline A/B across 4 real FPV runs increased straight-line jitter (`Str \|ΔW\|`) by `12%–20%` (`4/4` runs), gave negligible corner lead (`0.0` to `-0.5f`), and increased `TRACK LOST` (`6.19% -> 7.90%`). | Reverted in favor of lightweight asymmetric EMA (KISS). |
| **`PreCornerCoastBrake` (`3f` / `120 ms` `0%` PWM pulse, default on)** | Cutting throttle to `0%` for `120 ms` halted the high-friction plastic RC gearbox, causing `~0.4–0.5 s` stiction pauses at the end of every straightaway on the live floor. | Disabled by default (`0` frames; kept opt-in only). |
| **Quartered Derivative Gain (`kd_cte: 6.5 -> 1.625`)** | Removed required closed-loop phase lead under `200 ms` RTSP latency, causing heavy straightaway overshoot in live testing. | Reverted to `kd_cte = 6.5`. |
| **Progressive `Wall-Hold` Tightening (with un-gated `0.48 * bh`)** | Live floor runs showed `HOLD` rising (`17.5% -> 24.5%–31.6%`) and `TRACK LOST` regressing (`0.00% -> 6.85%–10.26%`). | Reverted tightening; later re-introduced `0.48 * bh` alone strictly behind 4 straightness gates. |

### Tier 3 — Verified Live Physical Track Milestones (Golden Regression Suite)

| Milestone Run | Settings | Verified Result |
| :--- | :--- | :--- |
| **`run_45`** (`8`-lap endurance) | `CAP 16%`, `FLR 14.5%` | `~8` consecutive autonomous laps (`~3.0 laps/min`), synchronized overhead + FPV |
| **`run61`** (`60.7 s` benchmark) | `CAP 16%`, `FLR 14.5%` | `3` clean laps in `60.7 s`, **`0.00% TRACK LOST`** |
| **`white_5laps_60s_0lost`** (`black_on_white` track) | `CAP 17%`, `FLR 14.8% (0x93)` | **`5` laps in `60 s`** (`~12.0 s/lap`), **`0.00% TRACK LOST`**, verified with synchronized overhead + FPV |
| **`run_flr148_3p8laps_0lost`** (`black_on_pink` track) | `CAP 18%`, `FLR 14.8% (0x93)` | `~3.8` laps/min, **`0.00% TRACK LOST`**, verified with overhead video |
| **`ref29`** (baseline reference) | `CAP 16%`, `FLR 14.5%` | Smooth closed-loop tracking, **`0.00% TRACK LOST`** |
| **`run68` / `run69`** (off-mat safety) | Live pink polarity lock | Immediate **`TRACK LOST` (`0.0%` throttle)** verified upon exiting onto bright gray lab floor |

---

## 6. Tier 3 — Offline Recorded-Video Regression

Validate any live-profile change against recorded FPV runs before putting the physical car on the floor:

```powershell
python run_video.py --video data\original.mp4
```

*(Note: `data/original.mp4` and `data/milestone_run28/` are local gitignored recordings kept off GitHub for repository size; compressed GitHub-tracked 60 s demo clips live under `docs/media/`.)*

Key checks on real recordings:
- Zero false polarity flips on off-surface frames (`wood` / `gray floor`).
- Zero glare-induced fake border dashes or backward-chaining steering reversals.
- Clean straight-line smoothness (`mean |dw|`) without Virtual Bumper chatter.
