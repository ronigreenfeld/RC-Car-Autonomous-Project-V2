# Testing Strategy & Verification Benchmarks

Our verification strategy combines fast deterministic unit/API tests with a 7-configuration closed-loop simulator benchmark matrix and real-video regression checks.

---

## 1. Testing Pyramid

```mermaid
flowchart TD
    L3["Tier 3: Real-Video & Live-Track Regression<br/>data/milestone_run28, pink/white FPV logs + overhead sync"]
    L2["Tier 2: 7-Config 60s Headless Simulator Matrix<br/>3 Legacy (0 ms) + 4 Realistic Sim-to-Real (200 ms FIFO, CW/CCW)"]
    L1["Tier 1: 42 Automated Unit & FastAPI Integration Tests<br/>python -m unittest tests/test_system.py -v (~3s, 100% deterministic)"]

    L1 --> L2 --> L3
```

---

## 2. Tier 1 — Automated Unit & Integration Suite (`tests/test_system.py`)

Run with:
```powershell
python -m unittest tests/test_system.py -v
```

Currently **42 automated tests** covering:
- **Vision & Polarity:** `white_on_dark`, `black_on_white` (including live polarity lock refusing `white_on_dark` flip on gray floor), and `black_on_pink` (including immediate Frame-1 `TRACK LOST` on wood table).
- **Expanded BEV & Geometry:** Virtual A4 scale/parallelism invariance under `400×251` (`k = 1.25`, `y_bot = 0.96`), `valid_bev_mask` rejection of out-of-FOV black triangles, rear-axle `y_v = wheelbase_m + camera_blind_spot_m + dy_bev_m`.
- **Glare & Chaining:** `7×7` elliptical glare-crack border classification (`5 px` white gap stays border, real dashes stay dashes), forward-only step-1 dash chaining (no backward flip on horizontal pairs), geometric tangent projection (`|dx| >= 12 px`), and `_target_jump_strikes` S-bend bypass.
- **3-Layer Control & Safety:** $C^1$-smooth progressive steering boost (`alpha = 3.0`), asymmetric `_smooth_la_ratio` EMA (`0.80` down / `0.22` up), lowest-observed-row Virtual Bumper, unified Wall-Hold hysteresis (`40f` wall / `20f` no-wall caps, weak-frame non-reset, bumper suppression, immediate Frame-1 off-surface stop, `speed = 0.0` on all `TRACK LOST` paths).
- **Calibration & Isolation:** Central JSON loading, clamping out-of-range/non-finite (`NaN`/`Inf`) values, slow-radius protection against fast slip diameters, and strict isolation of tests/simulators from local `car_calibration.json`.
- **Simulators & Web API:** Legacy/Realistic mode switching without state leakage, directional lap counting (`>= 75%` progress), FastAPI endpoints (`/api/mode`, `/api/status`, `/api/upload_video`), and defensive input guards (`None`/empty frames, zero/negative geometry validation).

---

## 3. Tier 2 — 7-Track 60s Headless Simulator Matrix

Every vision or control change must keep **all 7 configurations at `0` off-track**:

| # | Track | Mode | Direction | Latency | Command |
| :---: | :--- | :--- | :---: | :---: | :--- |
| 1 | `lab` | Legacy | CW | `0 ms` | `python run_sim.py --track lab --headless --duration 60` |
| 2 | `original` | Legacy | CW | `0 ms` | `python run_sim.py --track original --headless --duration 60` |
| 3 | `white` | Legacy | CW | `0 ms` | `python run_sim.py --track white --headless --duration 60` |
| 4 | `pink_realistic` | Realistic | CW | `200 ms` | `python run_sim.py --track pink_realistic --realistic --direction cw --headless --duration 60` |
| 5 | `pink_realistic` | Realistic | CCW | `200 ms` | `python run_sim.py --track pink_realistic --realistic --direction ccw --headless --duration 60` |
| 6 | `white_realistic` | Realistic | CW | `200 ms` | `python run_sim.py --track white_realistic --realistic --direction cw --headless --duration 60` |
| 7 | `white_realistic` | Realistic | CCW | `200 ms` | `python run_sim.py --track white_realistic --realistic --direction ccw --headless --duration 60` |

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
