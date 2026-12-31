# Quickstart Validation Guide: Obstacle Detection & Adaptive Overtaking

**Feature**: `specs/005-obstacle-detection-overtaking/spec.md` (Issue `#8`, under master Issue `#6`)  
**Branch**: `v2-platform`

---

## 1. Automated Verification Commands

Run the dedicated obstacle-overtaking test suite:
```powershell
python -m unittest tests.test_obstacle_overtake -v
```

Run the full regression suite + JS syntax + protected-file `0` diff gate (against V1 upstream `v1/main`):
```powershell
node --check src/static/v2_tabs.js; node --check src/static/app.js
git diff v1/main -- src/vision_core.py src/hardware src/realistic_sim.py src/static/styles.css
python -m unittest discover -s tests -v
```

**Expected Automated Outcomes:**
- `O1–O10` in `tests/test_obstacle_overtake.py` pass `100%`:
  - `static_obstacles` passes in `FPV Drive` (`pink`, `white`, `dark`) with `0` collisions, `0` off-track exits, and `0` false Pedestrian AEB stops.
  - `static_obstacles` passes in `Overhead Drive` (`gear="D"`) with `0` collisions, `0` off-track exits, and `0` false Pedestrian AEB stops.
  - Right-side obstacles trigger `PASS LEFT`; left-side obstacles trigger `PASS RIGHT`; full-width obstructions trigger `BLOCKED` (`speed == 0.0`).
  - `clean` produces `0` phantom overtake activations across all 3 `FPV Drive` themes and `Overhead Drive`.
  - Pedestrian preemption during active overtake immediately halts the car (`YIELD_STOP`).
  - `Overhead Drive` in `gear="R"` reports `BYPASSED_R` with `0.0` lateral offset.
  - `HybridObstacleDetector.detect()` averages `< 3.0 ms/frame` CPU on `640×360`.
- All `186` existing tests pass `100%`, and protected files have `0` diff.

---

## 2. Live Browser Verification (`python -m src.app`)

1. **`FPV Drive` (`SIM · FPV ONLY`):**
   - Select `Simulator (Pink / White / Dark)` → Scenario `Static Obstacles`.
   - Confirm `Obstacle Overtake` toggle is ON and pill shows `OVT: CLEAR`.
   - Press `Start`: observe alternating right-side and left-side cones/blocks labeled `OBS R` / `OBS L`, badge switching `PASS LEFT` / `PASS RIGHT` / `RETURN`, `0` collisions, and `0` off-track exits.
   - Switch to `Clean Track`: confirm `OVT: CLEAR` throughout an entire lap (`0` phantom swerves).
2. **`Overhead Drive` (`SIM · OH+FPV`):**
   - Connect `Simulator`, `gear = D`, Scenario `Static Obstacles`, press `Start`.
   - Confirm smooth in-lane left/right passing with `0` collisions and `0` off-track exits.
   - Stop and shift to `R`: confirm `OVT: BYPASSED (R)` pill and zero lateral offset.
3. **Layout Check:** Confirm `100vh` zero vertical scrollbar and zero header/overlay overlap on both tabs.
