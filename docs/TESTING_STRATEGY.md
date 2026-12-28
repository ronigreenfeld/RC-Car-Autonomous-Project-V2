# Testing & Verification Strategy — V2 Expansion

> **Baseline Reference:** V1 unit & vision regression tests (`tests/test_system.py`, `99` tests) are inherited intact from the [V1 / Assignment 4 Repository](https://github.com/ronigreenfeld/Real-time-Autonomous-Control-of-RC-cars). V2 adds **`111` new automated tests** across 6 dedicated test suites — totaling **`210 / 210` passing tests**.

---

## 1. Automated Test Suite Breakdown (`210` Tests)

| Test Suite | Scope | Key Verification Gates |
| :--- | :--- | :--- |
| `tests/test_system.py` | **Inherited (V1)** | BEV lane following, Pure Pursuit, UDP heartbeat & command-age watchdog, `HybridLapCounter`, realistic FPV sim, and Web API. |
| `tests/test_referee.py` (`R1–R26`) | **Smart Referee (V2)** | ArUco `Auto 4C`, `Auto Mask`, Solo `FG-Only` distance-transform stroke-thickness filter (`R26`), H2H pursuit lap arming, off-track debouncing, multiprocessing shutdown, and ZIP exports. |
| `tests/test_overhead_drive.py` (`D1–D42`) | **Overhead Drive `D`/`R` (V2)** | `ControlAuthorityLock`, `CW`/`CCW` canonicalization, closed-loop Forward `D` and Reverse `R` laps, 20 ms watchdog (`<= 50 ms` E-STOP), non-flooding UDP, passive FPV recorder, and UI contracts. |
| `tests/test_sim_scenarios.py` (`S1–S12`) | **Unified Simulator (V2)** | Clean no-op guarantee, Frenet `(s, d)` handedness across `CW`/`CCW`, homography ground-width projection, `0.33 ms/frame` CPU budget (`S7`), and stopped-only scenario switching. |
| `tests/test_pedestrian_aeb.py` (`P1–P12`) | **Pedestrian AEB (V2)** | Real `yolo11n-seg-480.onnx` inference, BEV feet-in-corridor gating, `YIELD_STOP` (`0%`) + `Speed: 0% (AEB)` HUD override, `0` collisions on `pedestrian_crossing`, and `0` phantom stops across all 4 surfaces. |
| `tests/test_obstacle_overtake.py` (`O1–O12`) | **Hybrid Overtake (V2)** | 2-layer detector (`< 2.5 ms/frame`), strict `person` exclusion, 1D multi-obstacle gap selection (left/right/internal gap `>= 0.40`/blocked), `CW`/`CCW` overhead offset sign, E2E `0` collisions, live guards, and live Overhead FPV wiring (`O12`). |
| `tests/test_lead_vehicle_acc.py` (`A1–A10`) | **Lead-Vehicle ACC (V2)** | Hybrid lead detector (`~1.1 ms/frame`, `100%` recall), strict separation from pedestrians/obstacles + grace exclusion, continuous PI gap control + instant braking + fast recovery, `0` phantom ACC triggers, and E2E `FPV Drive` `0` rear-end collisions. |

---

## 2. Continuous Verification Gates

Every V2 change is gated by four mandatory checks:
1. **Zero-Diff V1 Core Guard:**
   ```bash
   git diff origin/main -- src/vision_core.py src/hardware src/realistic_sim.py src/static/styles.css
   ```
   Must be strictly empty (`0` diff).
2. **Frontend JavaScript Syntax Gate:**
   ```bash
   node --check src/static/app.js && node --check src/static/v2_tabs.js
   ```
3. **Full Python Regression Suite:**
   ```bash
   python -m unittest discover -s tests -v
   ```
   All `210 / 210` tests must pass with zero errors.
4. **Offline Live-Run Golden Replay:**
   Recorded physical runs (`raw.mp4` + `overlay.mp4` + `telemetry.csv`) are replayed offline through `PedestrianAebGate`, `HybridObstacleDetector`, `LeadVehicleDetector`, `AdaptiveOvertakePlanner`, and `AccPlanner` before any live parameter change to confirm reduced false positives and preserved detection recall.

---

## 3. Verified Real-Time CPU Performance Budgets

| Subsystem | Budget | Measured (CPU) |
| :--- | :---: | :---: |
| Unified Scenario Step + FPV Render (`S7`) | `< 2.0 ms/frame` | **`0.33 ms/frame`** |
| `LeadVehicleDetector` (`A1`) | `< 2.5 ms/frame` | **`1.13 ms/frame`** |
| `HybridObstacleDetector` (`O1`) | `< 3.0 ms/frame` | **`< 2.5 ms/frame`** |
| `OverheadDrive` E-STOP Dispatch | `<= 50 ms` | **`< 1.0 ms`** |
