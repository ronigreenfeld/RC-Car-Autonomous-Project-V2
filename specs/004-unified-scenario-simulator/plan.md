# Implementation Plan: Incremental Unified Scenario Simulator (FPV-Only & Overhead+FPV)

**Branch**: `v2-platform` (Spec Directory: `specs/004-unified-scenario-simulator`) | **Date**: 2026-12-26 | **Spec**: [spec.md](file:///c:/Users/ronig/Desktop/RC-Car-Platform-V2/specs/004-unified-scenario-simulator/spec.md)  
**GitHub Issue**: `#6`  
**Input**: Feature specification from `specs/004-unified-scenario-simulator/spec.md`

---

## Summary

Build a decoupled, track-agnostic **Unified Scenario Simulator** (`src/sim_scenarios/`) that powers **both** simulation pipelines in `RC-Car-Platform-V2` without modifying any protected `main` baseline files:
1. **`SIM · FPV ONLY`** (`FPV Drive` -> `Simulator`): Externally wraps `src/realistic_sim.py` (`0` diff) to project real-photo Playmobil pedestrians, orange cones, obstacle blocks, a moving lead RC car, and roadside parking bay markings into the `640×360` FPV stream (plus downscaled minimap) with accurate per-frame FPV bounding-box ground truth.
2. **`SIM · OVERHEAD + FPV`** (`Overhead Drive` -> `Simulator`): Integrates cleanly with `ClosedLoopOverheadSim` (`sim_env.py`) to render the exact same synchronized scenario world onto both the nose-mounted FPV PiP and the overhead diagnostic overlay (with `inject_overhead_raw=False` by default to keep Solo FG-only ego tracking undisturbed until multi-object tracking arrives in Issues `#8`/`#9`).

All entities are defined in normalized **Frenet track coordinates `(s, d)`** (`+d` right of travel, `-d` left of travel), projected into FPV via single-view horizon metrology (`h_px = (h_obj / H_cam) * (v_feet - y_hor)`), and evaluated for deterministic distances, debounced typed collisions, parking-bay alignment, and `<= 2 px` FPV bbox ground truth.

---

## Technical Context

**Language/Version**: Python 3.12 (Windows 10/11) + vanilla HTML5/CSS3/ES6 JS  
**Primary Dependencies**: Existing standard project dependencies only (`opencv-python`, `numpy`, `fastapi`, `pydantic`). Zero new runtime dependencies (`%TEMP%\yolo_probe_venv\` is used strictly for an offline one-shot sprite sanity check).  
**Storage**: Lightweight transparent PNG sprites (`< 250 KB` total) committed under `src/sim_scenarios/assets/`; runtime exports under gitignored `runs/` only.  
**Testing**: `unittest` (`tests/test_sim_scenarios.py` + full `162`-test regression gate via `python -m unittest discover -s tests -v`).  
**Target Platform**: Standard CPU-only laptop (`Intel Core i7` / equivalent), `1280×720+` desktop browser.  
**Performance Goals**: `< 3.0 ms/frame` added CPU overhead for scenario stepping + FPV compositing + overhead overlay at `640×360`, keeping both simulators `>= 22–25 FPS`.  
**Constraints**: Strictly `0` diff vs `origin/main` in `src/vision_core.py`, `src/hardware/*`, `src/realistic_sim.py`, and `src/static/styles.css`; minimal `# [V2 HOOK]` integration points in `src/app.py` and `src/static/index.html`; `100vh` zero-scroll Pit-Wall UI; scenario controls visible strictly in `Simulator` mode.  
**Scale/Scope**: 1 decoupled package (`src/sim_scenarios/`), 6 presets (`clean` default + 5 scenario presets), 4 entity types, 2 track adapters, 1 new test module (`tests/test_sim_scenarios.py`).

---

## Constitution Check

*GATE: Evaluated before Phase 0 and re-verified after Phase 1 design.*

| Principle | Status | Verification |
| :--- | :---: | :--- |
| **I. Strict Separation from Main FPV Baseline** | PASS | All scenario logic, adapters, assets, and renderers reside in `src/sim_scenarios/`. `src/vision_core.py`, `src/hardware/*`, `src/realistic_sim.py`, and `src/static/styles.css` remain at **`0` diff**. `src/app.py` and `src/static/index.html` receive only minimal `# [V2 HOOK]` lines. |
| **II. Single Control Authority & Fail-Safe Priority** | PASS | Scenario engine is purely a world-simulation + ground-truth + rendering layer; it never commands `CarController` or bypasses `ControlAuthorityLock` / `E-STOP`. |
| **III. CPU-Only Real-Time Isolation** | PASS | Pure NumPy/OpenCV alpha-blending (`< 3 ms/frame`); zero GPU/PyTorch/YOLO runtime dependencies added to the project environment. |
| **IV. Simulation-First Verification & Regression Gates** | PASS | Default `scenario="clean"` is a strict no-op preserving 100% of all `162` existing tests (`main` `97` + Referee `23` + Overhead Drive `42`). New unit & integration tests cover every scenario mechanic and API contract. |
| **V. Simplicity, Modularity & Documentation Hygiene** | PASS | Zero new dependencies; concise English code and docs; assets kept `< 250 KB` total with procedural vector fallbacks. |

---

## Project Structure

### Documentation (this feature)

```text
specs/004-unified-scenario-simulator/
├── spec.md                              # Feature specification (approved)
├── plan.md                              # This file
├── research.md                          # Projection math, adapter parity, sprite extraction & raw-vs-overlay decisions
├── data-model.md                        # Core dataclasses, Frenet frame, entity FSMs, metrics & CSV/JSON schemas
├── quickstart.md                        # End-to-end validation & test commands
├── contracts/
│   └── scenario-sim-contract.md         # Python wrapper APIs, HTTP endpoints, export schemas & UI contracts
└── checklists/
    └── requirements.md                  # Spec quality checklist
```

### Source Code (repository root)

```text
src/
├── sim_scenarios/                       # NEW decoupled scenario simulator package
│   ├── __init__.py                      # Public exports (ScenarioEngine, adapters, presets, types)
│   ├── types.py                         # ScenarioId, SimPipeline, EntityKind, ScenarioEntity, FpvProjectionTruth, ScenarioTickMetrics
│   ├── adapters.py                      # TrackAdapter protocol, RealisticSimAdapter (external wrapper), OverheadSimAdapter
│   ├── presets.py                       # 6 deterministic presets: clean, pedestrian_crossing, static_obstacles, lead_vehicle, parking_bay, mixed_traffic
│   ├── engine.py                        # ScenarioEngine: Frenet stepping, proximity triggers, lead-car profiles, debounced collisions, parking-bay check
│   ├── renderer.py                      # FPV horizon-metrology compositor (Z-buffer, contact shadows, bbox truth) + overhead/minimap renderer
│   └── assets/                          # Lightweight transparent PNG sprites (< 250 KB total) + vector fallback
│       ├── playmobil_adult.png
│       ├── playmobil_child.png
│       ├── orange_cone.png
│       ├── obstacle_block.png
│       └── rc_lead_car.png
├── overhead_drive/
│   ├── closed_loop_sim.py               # Hook ScenarioEngine into OverheadSimAdapter (FPV PiP + overhead overlay; inject_overhead_raw=False default)
│   ├── service.py                       # Expose scenario config/status, guard IDLE/E_STOP switching, append scenario fields to summary/telemetry
│   ├── router.py                        # Accept scenario in config/status responses
│   └── types.py                         # Add scenario_id: str = "clean" to OverheadDriveConfig
├── app.py                               # Minimal # [V2 HOOK] lines in simulator loop & /options + /status for SIM · FPV ONLY scenario wrapper
└── static/
    ├── index.html                       # Minimal # [V2 HOOK] Scenario selector + compact GT pill inside #panelSim and #tab-overhead-drive
    ├── v2_tabs.css                      # Styling for compact Scenario row, GT pill, and pipeline badge (100vh zero-scroll)
    └── v2_tabs.js                       # Scenario selector sync, SIM · FPV ONLY / SIM · OVERHEAD + FPV badges, simulator-only visibility

tests/
└── test_sim_scenarios.py                # NEW comprehensive suite (S1–S12: Frenet, projection, Z-order, collisions, parking, dual-view, API, UI)
```

**Protected Files (Strictly `0` Diff vs `origin/main`)**:
- `src/vision_core.py`
- `src/hardware/*`
- `src/realistic_sim.py`
- `src/static/styles.css`

---

## Execution Wave Strategy

### Wave 1 — Core Scenario Engine, Real-Photo Sprite Assets & Unit Benchmarks (`S1–S7`)
1. **Asset Extraction & One-Shot YOLO Sanity Check:**
   - Extract clean anti-aliased transparent PNGs (`playmobil_adult.png`, `playmobil_child.png`, `orange_cone.png`, `obstacle_block.png`, `rc_lead_car.png`, total `< 250 KB`) from `%USERPROFILE%\Desktop\playmobil_test\` (zero table/white halo) into `src/sim_scenarios/assets/`.
   - Run a one-shot offline verification script in `%TEMP%\yolo_probe_venv\` confirming that pretrained `yolo11n-seg` detects the FPV-projected Playmobil figure in `pedestrian_crossing` as `person` and triggers `0` false-positive `person` detections on the projected orange cone in `static_obstacles`.
2. **Core Package (`src/sim_scenarios/`):**
   - Implement `types.py`, `adapters.py` (`RealisticSimAdapter` + `OverheadSimAdapter`), `presets.py`, `engine.py`, and `renderer.py`.
3. **Core Tests (`S1–S7` in `tests/test_sim_scenarios.py`):**
   - `S1`: `clean` preset strict no-op (bit-identical frames & zero overhead).
   - `S2`: Frenet `(s, d)` conversion & `CW`/`CCW` handedness parity across both adapters.
   - `S3`: FPV horizon-metrology projection (`1/z` scaling, near-plane clipping, `<= 2 px` bbox truth accuracy) + back-to-front Z-buffer occlusion sorting.
   - `S4`: Pedestrian proximity-triggered crossing FSM & lead-vehicle speed profiles (`steady_slow`, `periodic_slowdown`, `stop_and_go`).
   - `S5`: Debounced typed collision detection (`pedestrian`, `obstacle`, `lead_vehicle`).
   - `S6`: Parking-bay geometry, containment (`in_parking_bay`), and `parking_heading_err_deg`.
   - `S7`: Procedural vector fallback when PNG assets are absent + CPU frame-time budget (`< 3.0 ms/frame`).

### Wave 2 — Dual-Simulator Integration, Pit-Wall UI, Exports & Full Regression Gate (`S8–S12`)
1. **`SIM · FPV ONLY` Integration (`src/app.py` minimal `# [V2 HOOK]`):**
   - Externally compose `ScenarioEngine` + `RealisticSimAdapter` around `env.render_fpv()` and `env.render_global_map()`, expose `sim_pipeline="fpv_only"` + `scenario_id` + scenario metrics in `/status`, accept `scenario` in `/options` (only when stopped or clean reset), and append scenario summary fields backward-compatibly.
2. **`SIM · OVERHEAD + FPV` Integration (`src/overhead_drive/`):**
   - Wire `ScenarioEngine` + `OverheadSimAdapter` inside `ClosedLoopOverheadSim` (synchronized FPV PiP + overhead diagnostic overlay; `inject_overhead_raw=False` default), expose `sim_pipeline="overhead_fpv"` + scenario metrics in `/api/overhead_drive/status`, enforce `IDLE`/`E_STOP`-only scenario changes, and append scenario fields at the end of `summary.json`, `summary.csv`, and `telemetry.csv`.
3. **Pit-Wall UI (`index.html`, `v2_tabs.css`, `v2_tabs.js`):**
   - Add compact Scenario selector + Ground-Truth pill strictly inside Simulator mode in both `FPV Drive` and `Overhead Drive`, label active pipelines clearly (`SIM · FPV ONLY` / `SIM · OVERHEAD + FPV`) with zero header overlap and strict `100vh` zero vertical scrolling.
4. **Integration Tests & Full Regression Gate (`S8–S12` + 162 existing tests):**
   - `S8`: Dual-view world synchronization in `ClosedLoopOverheadSim` (overhead overlay + FPV PiP zero frame skew, solo tracking intact).
   - `S9`: `FPV Drive` API contract (`/options` scenario switching, `/status` ground truth, `clean` parity).
   - `S10`: `Overhead Drive` API contract (scenario switching rejected while `DRIVING`, allowed in `IDLE`/`E_STOP`, backward-compatible CSV/JSON export columns).
   - `S11`: UI contract check (DOM IDs, simulator-only visibility hooks, JS syntax `node --check`, zero missing handlers).
   - `S12`: Full `python -m unittest discover -s tests -v` (`100%` green across all `162` existing tests + `S1–S11`) and strictly empty `git diff origin/main -- src/vision_core.py src/hardware src/realistic_sim.py src/static/styles.css`.
