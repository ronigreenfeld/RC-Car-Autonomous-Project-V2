# Testing Strategy & Verification Benchmarks

Our verification strategy combines fast deterministic unit/API tests with a 5-scenario closed-loop realistic simulator benchmark matrix (covering all 3 track polarities + combined optical stress) and real-video regression checks.

---

## 1. Testing Pyramid

```mermaid
flowchart TD
    L3["Tier 3: Real-Video & Live-Track Regression<br/>data/milestone_run28, pink/white FPV logs + overhead sync"]
    L2["Tier 2: 5-Scenario 60s Realistic Simulator Matrix<br/>pink / white / dark (200 ms FIFO, CW/CCW + combined_stress)"]
    L1["Tier 1: 94 Automated Unit & FastAPI Integration Tests<br/>python -m unittest tests/test_system.py -v (~12s, 100% deterministic)"]

    L1 --> L2 --> L3
```

---

## 2. Tier 1 — Automated Unit & Integration Suite (`tests/test_system.py`)

Run with:
```powershell
python -m unittest tests/test_system.py -v
```

Currently **94 automated tests** covering:
- **Vision & Polarity:** `white_on_dark`, `black_on_white` (locked via `lock_white_polarity=True`), and `black_on_pink` (adaptive CIELAB/blackhat thresholds, locked via `lock_pink_polarity=True` so bright gray floor immediately triggers `TRACK LOST` with `speed = 0.0`).
- **Expanded BEV & Geometry:** Virtual A4 scale/parallelism invariance under `400×251` (`k = 1.25`, `y_bot = 0.96`), `valid_bev_mask`, rear-axle `y_v = wheelbase_m + camera_blind_spot_m + dy_bev_m`, calibrated `min_half_w` island rejection, `_lane_half_width_ema` outlier rejection & `[0.75, 1.15]` clamp, per-frame `L ↔ R` swap lock, and `V3` dual-edge `d == 0` dash anchor.
- **Glare, Blur & Chaining:** `7×7` elliptical glare-crack closing, `3-clique` + `pink_halo` sign filters, forward-only wall-bounded dash chaining, geometric tangent projection, and adaptive `LapVar` Blur Gate (`D-term` damping + `d == 0` Hold blur guard).
- **3-Layer Control & Safety:** $C^1$ progressive steering boost (`alpha = 3.0`), localized $C^1$ center-softening (`c = 0.70`), cliff-free straightaway `la_ratio` (`alpha_up = 0.30`), directional Heading-Invariant Bend Guard (`d >= 3`), Return-Aware Virtual Bumper, full `HOLD`/`LOST -> PP` state resets, `40 px`-span speed horizon + crooked-car gate (`|W - 50| > 15%`), and unified Wall-Hold (`40f`/`20f` caps with 3-frame low-walls debounce, `38.0°` slope guard, `H6 @ 25%`).
- **Hardware Safety & Calibration:** Atomic `_estop_latched`, `0.5 s` command-age watchdog + `touch_watchdog()`, `VideoStream` validation & live FPS decay, central JSON clamping, and strict test isolation from `car_calibration.json`.
- **Simulators & Web API:** Realistic track switching (`pink_realistic`, `white_realistic`, `dark_realistic`, `CW`/`CCW`), calibrated `dim`/`uneven` lighting + deterministic `--faults`, `white_on_dark` curb `walls_mask` exclusion of interior dashes, FastAPI endpoints (`/api/mode`, `/api/status`, `/api/upload_video`, mid-run `409` download guard), and defensive input guards.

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

## 4. Tier 3 — Offline Recorded-Video Regression

Validate any live-profile change against recorded FPV runs before putting the physical car on the floor:

```powershell
python run_video.py --video data\original.mp4
```

Key checks on real recordings (e.g., `data/milestone_run28/`):
- Zero false polarity flips on off-surface frames (`wood` / `gray floor`).
- Zero glare-induced fake border dashes or backward-chaining steering reversals.
- Clean straight-line smoothness (`mean |dw|`) without Virtual Bumper chatter.
