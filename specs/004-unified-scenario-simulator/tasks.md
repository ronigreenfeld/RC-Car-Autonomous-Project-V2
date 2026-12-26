# Tasks: Incremental Unified Scenario Simulator (FPV-Only & Overhead+FPV)

**Feature Directory**: `specs/004-unified-scenario-simulator` | **GitHub Issue**: `#6` | **Branch**: `v2-platform`  
**Input**: [plan.md](file:///c:/Users/ronig/Desktop/RC-Car-Platform-V2/specs/004-unified-scenario-simulator/plan.md), [spec.md](file:///c:/Users/ronig/Desktop/RC-Car-Platform-V2/specs/004-unified-scenario-simulator/spec.md), [research.md](file:///c:/Users/ronig/Desktop/RC-Car-Platform-V2/specs/004-unified-scenario-simulator/research.md), [data-model.md](file:///c:/Users/ronig/Desktop/RC-Car-Platform-V2/specs/004-unified-scenario-simulator/data-model.md), [contracts/scenario-sim-contract.md](file:///c:/Users/ronig/Desktop/RC-Car-Platform-V2/specs/004-unified-scenario-simulator/contracts/scenario-sim-contract.md)

**Strict Invariants**:
- Strictly **`0` diff** vs `origin/main` in `src/vision_core.py`, `src/hardware/*`, `src/realistic_sim.py`, and `src/static/styles.css`.
- Default scenario is `"clean"` (zero entities, zero frame mutation, 100% regression-free across all 162 existing tests).
- Minimal `# [V2 HOOK]` edits only in `src/app.py` and `src/static/index.html`.
- Scenario controls appear **strictly in Simulator mode** (completely hidden in `Live` and `Video` modes) and preserve `100vh` zero-scroll Pit-Wall layout with zero header overlap.

---

## Wave 1 — Sprite Extraction + YOLO Sanity Check, `src/sim_scenarios/` Core Engine & Unit Benchmarks (`S1–S7`)

**Goal**: Deliver the complete, self-contained, track-agnostic `src/sim_scenarios/` package with clean real-photo PNG sprites, verified by unit/performance benchmarks `S1–S7` and an offline one-shot `yolo11n-seg` sanity check — before touching `app.py`, `overhead_drive`, or UI files.

### Phase 1A: Sprite Asset Extraction & Core Types

- [x] T001 [P] Extract clean, anti-aliased transparent RGBA PNG sprites (`playmobil_adult.png`, `playmobil_child.png`, `orange_cone.png`, `obstacle_block.png`, plus rear-view `rc_lead_car.png`; total `< 250 KB`, halo-free alpha edges) from `%USERPROFILE%\Desktop\playmobil_test\` into `src/sim_scenarios/assets/` using an offline disposable script under `%TEMP%\yolo_playmobil_probe\` (zero repo dependency).
- [x] T002 [P] Create core enumerations, physical scale defaults, and dataclasses (`SimPipeline`, `ScenarioId`, `EntityKind`, `EntitySubtype`, `LeadProfile`, `ScenarioEntity`, `FpvProjectionTruth`, `ScenarioTickMetrics`) in `src/sim_scenarios/types.py`, citing canonical field definitions and constraints from `data-model.md` (`ScenarioEntity.s`, `ScenarioEntity.d`, `ScenarioEntity.phase`, `ScenarioEntity.lead_profile`, `FpvProjectionTruth.fpv_bbox`, `ScenarioTickMetrics.sim_pipeline`, `ScenarioTickMetrics.scenario_id`, `ScenarioTickMetrics.collisions_by_kind`, `ScenarioTickMetrics.parking_heading_err_deg`).

### Phase 1B: Track Adapters, Presets, Scenario Engine & Compositor

- [x] T003 [US1] Implement `TrackAdapter` protocol, `RealisticSimAdapter` (strictly external read-only wrapper around `src/realistic_sim.py` with `0` diff), and `OverheadSimAdapter` (interfacing with `ClosedLoopOverheadSim` / `sim_env.py` plus `world_to_overhead_td()`) in `src/sim_scenarios/adapters.py`, enforcing consistent Frenet handedness (`+d` right of travel, `-d` left of travel) across both `CW` and `CCW`.
- [x] T004 [P] [US2] Implement the 6 deterministic presets (`clean` default, `pedestrian_crossing`, `static_obstacles`, `lead_vehicle`, `parking_bay`, `mixed_traffic`) in `src/sim_scenarios/presets.py`, ensuring `static_obstacles` leaves realistic left-side passing clearance and `parking_bay` aligns parallel to a straight segment.
- [x] T005 [US2] Implement `ScenarioEngine` in `src/sim_scenarios/engine.py` (depends on T002, T003, T004): fast-path no-op for `"clean"`, Frenet stepping, proximity-triggered pedestrian crossing FSM (`idle -> entering -> pausing -> exiting -> done`), lead-vehicle speed profiles (`steady_slow`, `periodic_slowdown`, `stop_and_go`), debounced typed collision detection (`pedestrian`, `obstacle`, `lead_vehicle`), and parking-bay containment (`in_parking_bay`) + bay-axis heading error (`parking_heading_err_deg` wrapped cleanly modulo `180°` around bay axis so reverse-in parking in `R` reports `0°` when aligned parallel to the stall).
- [x] T006 [US2] Implement FPV horizon-metrology compositor (`feet_xy` via native ground-to-FPV homography, `h_px = (h_obj / H_cam) * (v_feet - y_hor)` with `H_cam = 0.065 m`, soft elliptical ground-contact shadow, near-plane clipping `z_cam <= 0.08 m`, back-to-front Z-buffer sorting, exact `fpv_visible` ground-truth bboxes `<= 2 px` vs rendered pixels, procedural vector fallbacks) plus synchronized overhead overlay and minimap renderers in `src/sim_scenarios/renderer.py`, and export public API in `src/sim_scenarios/__init__.py`.

### Phase 1C: Wave 1 Verification (`S1–S7` + One-Shot YOLO Sanity Check)

- [x] T007 [US2] Run a one-shot offline sanity script in `%TEMP%\yolo_probe_venv\` (`%TEMP%\yolo_playmobil_probe\verify_sim_sprites.py`, zero repo dependency) rendering simulated FPV frames from `RealisticSimAdapter` on `pedestrian_crossing` and `static_obstacles` and confirming pretrained `yolo11n-seg` detects `person` on the projected Playmobil sprite and triggers `0` false-positive `person` detections on the projected orange cone.
- [x] T008 [US1] Create `tests/test_sim_scenarios.py` with Wave 1 unit & performance benchmarks `S1–S7`:
  - `S1`: `clean` preset strict no-op (bit-identical frames, zero entities).
  - `S2`: Frenet `(s, d)` conversion & `CW`/`CCW` handedness parity across `RealisticSimAdapter` and `OverheadSimAdapter`.
  - `S3`: FPV horizon-metrology projection (`1/z` scaling, near-plane clipping, `<= 2 px` bbox truth accuracy) and back-to-front Z-buffer occlusion order.
  - `S4`: Pedestrian proximity-triggered crossing FSM & lead-vehicle speed profiles (`steady_slow`, `periodic_slowdown`, `stop_and_go`).
  - `S5`: Debounced typed collision detection (`pedestrian`, `obstacle`, `lead_vehicle`).
  - `S6`: Parking-bay containment (`in_parking_bay`) and modulo-axis `parking_heading_err_deg` (verifying `0°` when aligned in reverse `R`).
  - `S7`: Procedural vector fallback when PNG assets are absent + CPU frame-time budget (`< 3.0 ms/frame` average at `640×360`).
- [x] T009 Verify Wave 1 gate: `python -m unittest tests.test_sim_scenarios -v` passes 100% (`S1–S7` green) and `git diff origin/main -- src/vision_core.py src/hardware src/realistic_sim.py src/static/styles.css` is strictly empty. **STOP for review before Wave 2.**

---

## Wave 2 — `SIM · FPV ONLY` Wrapper, `SIM · OVERHEAD + FPV` Integration, Pit-Wall UI, Exports & Full Regression Gate (`S8–S12`)

**Goal**: Wire `ScenarioEngine` cleanly into both simulation pipelines, add cohesive simulator-only Pit-Wall UI controls and backward-compatible exports, and pass the full regression gate across all existing 162 tests + `S1–S12`.

### Phase 2A: `SIM · FPV ONLY` Integration (`src/app.py`)

- [x] T010 [US1] Add minimal `# [V2 HOOK]` integration in `src/app.py` (keeping `src/realistic_sim.py` at `0` diff):
  - Store `scenario_id` (`"clean"` default) and `scenario_metrics` in `_state`; expose `sim_pipeline: "fpv_only"`, `scenario_id`, and `scenario_metrics` in `GET /status`.
  - Accept optional `scenario` in `POST /options`, enforcing **stopped-only switching** (allowed only when `running == False`; returns clean rejection `{"ok": false, "rejected": true, "message": "Stop simulator before changing scenario"}` while running).
  - Inside the simulator loop, apply `ScenarioEngine.step()` and `ScenarioEngine.render_fpv()` immediately **after** `env.render_fpv()` and **before** `vision_core.process_frame()` / recording / streaming (strict no-op when `scenario == "clean"`), and draw synchronized entity markers onto `env.render_global_map()`.

### Phase 2B: `SIM · OVERHEAD + FPV` Integration (`src/overhead_drive/`)

- [x] T011 [P] [US3] Add `scenario_id: str = "clean"` to `OverheadDriveConfig` in `src/overhead_drive/types.py` and integrate `ScenarioEngine` + `OverheadSimAdapter` into `src/overhead_drive/closed_loop_sim.py` (`inject_overhead_raw: bool = False` default), rendering synchronized entities into both `render_fpv()` (nose-mounted FPV PiP) and the overhead diagnostic overlay without disturbing Solo FG-only ego tracking.
- [x] T012 [US3] Update `src/overhead_drive/service.py` and `src/overhead_drive/router.py` (depends on T011):
  - Expose `sim_pipeline: "overhead_fpv"` (in `sim` mode), `scenario_id`, and `scenario_metrics` in `get_status()`.
  - Enforce **stopped-only scenario switching** in `update_config()` (allowed only in `IDLE`/`E_STOP`; rejected cleanly with user-facing message during `DRIVING`/`SAFETY_PAUSE`, and resets sim cleanly on valid change).
  - Render synchronized scenario footprints onto `render_sim_drive_overlay()`.
  - Append scenario fields backward-compatibly at the end of `TELEMETRY_CSV_HEADER`, `summary.csv`, and `summary.json` per `data-model.md` (preserving all existing column indices).

### Phase 2C: Pit-Wall UI Controls (`src/static/`)

- [x] T013 [P] [US5] Add minimal `# [V2 HOOK]` Scenario selector (`#fpvScenarioSel`, `#fpvScenarioGtPill` inside `#panelSim`; `#odSimScenarioBox`, `#odScenarioSel`, `#odScenarioGtPill` inside `#tab-overhead-drive`) in `src/static/index.html` and compact Pit-Wall styling in `src/static/v2_tabs.css` (zero edits to `src/static/styles.css`, strictly `100vh` zero vertical scroll, zero top-header overlap).
- [x] T014 [US5] Wire Scenario selectors, Ground-Truth pills, stopped-only `<select>` disable states while driving, simulator-only visibility (completely hidden in `Live` and `Video` modes), and concise pipeline badges (`SIM · FPV ONLY` in `FPV Drive` Simulator; `SIM · OH+FPV` in `Overhead Drive` Simulator) in `src/static/v2_tabs.js` (and minimal `# [V2 HOOK]` call in `src/static/app.js` if needed to sync `#fpvScenarioSel` on `/status` and `updateViewportPill`).

### Phase 2D: Wave 2 Integration Tests (`S8–S12`) & Final Verification Gate

- [x] T015 [US4] Extend `tests/test_sim_scenarios.py` with integration & contract tests `S8–S11`:
  - `S8`: Dual-view world synchronization in `ClosedLoopOverheadSim` (overhead overlay + FPV PiP zero frame skew, solo ego tracking intact with `inject_overhead_raw=False`).
  - `S9`: `FPV Drive` API contract (`POST /options` stopped-only scenario switching + rejection while running, `GET /status` `sim_pipeline="fpv_only"` and `scenario_metrics`, `clean` parity).
  - `S10`: `Overhead Drive` API & export contract (stopped-only scenario switching + rejection while `DRIVING`, `GET /api/overhead_drive/status` `sim_pipeline="overhead_fpv"`, backward-compatible CSV/JSON export columns).
  - `S11`: Pit-Wall UI contract test (DOM IDs `#fpvScenarioSel`, `#fpvScenarioGtPill`, `#odScenarioSel`, `#odScenarioGtPill`, `SIM · FPV ONLY` / `SIM · OH+FPV` labels, `node --check` JS syntax, zero missing HTML handlers).
- [x] T016 (`S12` Final Verification Gate): Run `node --check src/static/v2_tabs.js`, `node --check src/static/app.js`, full `python -m unittest discover -s tests -v` (`100%` green across all `162` existing tests + `S1–S11`), and confirm `git diff origin/main -- src/vision_core.py src/hardware src/realistic_sim.py src/static/styles.css` is strictly empty (`0` diff). Do NOT commit or push without explicit user approval.

---

## Dependencies & Execution Order

- **Wave 1**: `T001` & `T002` (parallel) → `T003` & `T004` (parallel) → `T005` → `T006` → `T007` (YOLO sanity check) & `T008` (`S1–S7`) → `T009` (Wave 1 gate & STOP).
- **Wave 2**: `T010` (`FPV Drive`) & `T011` (`ClosedLoopOverheadSim`) in parallel → `T012` (`OverheadDriveService`/`Router`) → `T013` (`index.html`/`v2_tabs.css`) → `T014` (`v2_tabs.js`/`app.js`) → `T015` (`S8–S11`) → `T016` (`S12` full regression gate).
