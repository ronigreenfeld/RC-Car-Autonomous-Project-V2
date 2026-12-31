# Implementation Plan: Incremental Unified Scenario Simulator (FPV-Only & Overhead+FPV)

**Branch**: `v2-platform` (Spec Directory: `specs/004-unified-scenario-simulator`) | **Date**: 2026-12-26 | **Spec**: [spec.md](spec.md)  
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

### Wave 2 — Dual-Simulator Integration, Pit-Wall UI, Exports & Full Regression Gate (`S8–S12`) *(Completed — Checkpoint `e486dfb`)*
1. **`SIM · FPV ONLY` Integration (`src/app.py` minimal `# [V2 HOOK]`):** Completed (`0` diff in `src/realistic_sim.py`).
2. **`SIM · OVERHEAD + FPV` Integration (`src/overhead_drive/`):** Completed (`inject_overhead_raw=False` default, `1.35×` visual scale in `OverheadSimAdapter`).
3. **Pit-Wall UI (`index.html`, `v2_tabs.css`, `v2_tabs.js`):** Completed (`100vh` zero scroll, simulator-only visibility, `parking_bay` scoped to `Overhead Drive`).
4. **Integration Tests & Full Regression Gate (`S8–S12` + 162 existing tests):** Completed (`173 / 173` green).

---

### Wave 3 — Playmobil Pedestrian Detection & Yield-to-Pedestrian AEB (`P1–P8`)
- **Architecture (`src/perception/` — Zero Ground-Truth Cheating, Zero PyTorch Runtime):**
  - `src/perception/types.py`: Extensible `DetectedObject(kind: "pedestrian" | "obstacle" | "lead_vehicle", bbox, mask_bottom_xy, confidence, in_corridor)` + `AebState` (`CLEAR | SLOWING | YIELD_STOP | BYPASSED_R`) + `AebConfig`.
  - `src/perception/yolo_seg_onnx.py`: Pure **`onnxruntime` (CPU) + OpenCV/NumPy** wrapper for `models/yolo11n-seg-480.onnx` (letterbox `480×480` preprocess, NMS + prototype mask decoding for COCO class `0=person`, graceful `available=False` fallback if `.onnx` or `onnxruntime` is absent).
  - `src/perception/worker.py`: Non-blocking latest-frame-wins background inference thread (`queue_size=1`, clean `stop()` join) so the `< 5 ms` FPV driving loop and `22–50 Hz` overhead control loop are never blocked.
  - `src/perception/aeb_gate.py`: **Feet-in-Corridor ROI** (checks whether bottom-most opaque mask pixels fall inside the forward road trapezoid, rejecting off-road room clutter) + `PedestrianAebGate` FSM (`CLEAR -> SLOWING -> YIELD_STOP -> auto-resume after 1.0 s continuous clear`), plus `render_pedestrian_overlay()` drawing mask/bbox, `PED` confidence, corridor trapezoid, and `YIELD: PEDESTRIAN` alert.
  - `scripts/export_yolo11n_seg_onnx.py` (or `src/perception/export_model.py`): Tiny helper to export/copy `models/yolo11n-seg-480.onnx` under gitignored `models/` (adding `models/` to `.gitignore`).
- **Dual-Pipeline Wiring (Minimal `# [V2 HOOK]` Only):**
  - `FPV Drive` (`src/app.py`): Submit each raw FPV frame non-blockingly to `PerceptionWorker`, apply `PedestrianAebGate` externally **after** `vision_core.process_frame()` and **before** `car.drive()` / simulator `car.update()`, render AEB overlay on display frame, expose `aeb_enabled` & `aeb_state` in `/api/options` & `/api/status`.
  - `Overhead Drive` (`src/overhead_drive/service.py`): Submit nose FPV PiP frames in `gear == "D"` (automatically bypassed in `gear == "R"` with `AEB: BYPASSED (R)`), cut throttle cleanly to `0` on `YIELD_STOP` without latching `E_STOP`, and auto-resume once clear for `1.0 s`.
- **Pit-Wall UI (`index.html`, `v2_tabs.css`, `v2_tabs.js`):** Compact AEB toggle + live status pill (`AEB: CLEAR` / `SLOW` / `YIELD` / `BYPASSED (R)`) in both `FPV Drive` and `Overhead Drive` (`100vh` zero scroll).
- **Wave 3 Pass Gate (`tests/test_pedestrian_aeb.py`, `P1–P12` — Completed & Sim-Verified):** Passes `pedestrian_crossing` (adult + child) in BOTH `FPV Drive` and `Overhead Drive` with **`0` pedestrian collisions**, realistic close-mid stopping distance (`~161 px` in Overhead), clean auto-resume, **`0` phantom AEB stops** across all `clean` themes (`pink`, `white`, `dark`, `Overhead`), and **`0` false AEB stops** on `static_obstacles` (`185 / 185` full suite green).

---

## Standalone Follow-Up Specs (Out of Scope for `004`)

To keep every spec clean and focused (**1 SPEC = 1 capability**), upcoming autonomous scenario algorithms are implemented in dedicated standalone specs while **Issue `#5`** (pending live hardware validation) and **Issue `#6`** (master simulator testbed) remain open:
- **`005` (Issue `#8`):** Non-Pedestrian Obstacle Detection & Adaptive Overtaking (`static_obstacles`) — **Implemented**
- **`006` (Issue `#9`):** Lead-Vehicle Following / Adaptive Cruise Control (`lead_vehicle`, `FPV Drive` only) — **Implemented**
- **`007` (Issue `#7`):** Autonomous Reverse Parking — **Deferred / `not planned` for V2** (`parking_bay` remains a static simulator geometry preset only)
