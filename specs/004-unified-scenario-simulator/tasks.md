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
- [x] T016 (`S12` Final Verification Gate): Run `node --check src/static/v2_tabs.js`, `node --check src/static/app.js`, full `python -m unittest discover -s tests -v` (`100%` green across all `162` existing tests + `S1–S11`), and confirm `git diff origin/main -- src/vision_core.py src/hardware src/realistic_sim.py src/static/styles.css` is strictly empty (`0` diff). *(Completed — Checkpoint `e486dfb`, 173/173 green.)*

---

## Wave 3 — Playmobil Pedestrian Detection & Yield-to-Pedestrian AEB (`T017–T026`)

**Goal**: Deliver real CPU-only `yolo11n-seg` ONNX pedestrian perception + Feet-in-Corridor ROI + `PedestrianAebGate` FSM (`src/perception/`) wired to BOTH `FPV Drive` and `Overhead Drive` (zero ground-truth cheating, zero PyTorch/Ultralytics at runtime), passing `pedestrian_crossing` with **`0` collisions** and clean auto-resume AND **`0` false AEB stops on `static_obstacles`**.

### Phase 3A: Model Setup, `.gitignore` & Core Perception Package (`src/perception/`)

- [x] T017 [P] Add `models/` to `.gitignore` and install lightweight `onnxruntime` (CPU-only, no PyTorch/Ultralytics) in the active Python environment (plus add `onnxruntime` to `requirements.txt` if appropriate or keep optional with graceful fallback); copy/export `models/yolo11n-seg-480.onnx` locally from `%TEMP%\yolo_playmobil_probe\yolo11n-seg_480.onnx` and provide a clean helper `src/perception/export_model.py`.
- [x] T018 [P] Create `src/perception/types.py` defining extensible `DetectedObject` (`kind: "pedestrian" | "obstacle" | "lead_vehicle"`, `bbox`, `mask_polygon` / `mask_bottom_xy`, `confidence`, `in_corridor`, `corridor_depth_norm`), `AebState` (`"CLEAR" | "SLOWING" | "YIELD_STOP" | "BYPASSED_R"`), `AebConfig`, and `AebDecision`.
- [x] T019 Implement pure `onnxruntime` + OpenCV/NumPy `YoloSegOnnxDetector` in `src/perception/yolo_seg_onnx.py` (depends on T018): `480×480` letterbox preprocessing, COCO class `0=person` score filtering (`conf >= 0.35`), NMS, prototype mask decoding (`(1, 32, 120, 120)` -> frame mask), exact bottom-edge `mask_bottom_xy` extraction, and graceful `available=False` no-op degradation if `models/yolo11n-seg-480.onnx` or `onnxruntime` is missing.
- [x] T020 Implement `PerceptionWorker` in `src/perception/worker.py` (depends on T018, T019): non-blocking latest-frame-wins background thread (`queue_size=1`, clean `start()`/`stop()` join, stale-result expiry) so neither the `< 5 ms` FPV loop nor `22–50 Hz` overhead loop ever stalls.
- [x] T021 Implement `PedestrianAebGate` + `render_pedestrian_overlay()` in `src/perception/aeb_gate.py` (depends on T018):
  - Forward road trapezoid **Feet-in-Corridor ROI** (rejects off-road room clutter & side-of-frame people; evaluates `mask_bottom_xy` depth for `SLOWING` vs `YIELD_STOP`).
  - Debounced FSM: `CLEAR -> SLOWING` (scale throttle smoothly) `-> YIELD_STOP` (`throttle = 0`, never latches `E_STOP`) `-> CLEAR` (automatic resume after `1.0 s` continuous clear).
  - Reverse-gear bypass: when `gear == "R"`, returns `BYPASSED_R` (no throttle cut).
  - Clean diagnostic overlay drawing segmentation mask/bbox, `PED 0.xx` label, forward corridor trapezoid, and prominent `YIELD: PEDESTRIAN` banner; export public API in `src/perception/__init__.py`.

### Phase 3B: Dual-Pipeline Integration & Pit-Wall UI

- [x] T022 Wire `PerceptionWorker` + `PedestrianAebGate` into **`FPV Drive`** (`src/app.py` minimal `# [V2 HOOK]` only, `0` diff in `src/vision_core.py` & `src/realistic_sim.py`):
  - Submit raw FPV frames non-blockingly in Simulator AND Live Auto modes.
  - Apply `PedestrianAebGate` externally **after** `vision_core.process_frame()` and **before** `car.drive()` / simulator `car.update()`.
  - Render `render_pedestrian_overlay()` onto the display frame when overlay is ON, expose `aeb_enabled` (default `True`) and `aeb_state` in `/api/options` and `/api/status`, and cleanly shut down `PerceptionWorker` on stop/lifespan exit.
- [x] T023 Wire `PerceptionWorker` + `PedestrianAebGate` into **`Overhead Drive`** (`src/overhead_drive/service.py`, `types.py`, `router.py`):
  - Submit nose FPV PiP frames (sim or live passive FPV) in `gear == "D"`; automatically bypass in `gear == "R"` (`AEB: BYPASSED (R)`).
  - Apply `PedestrianAebGate` before actuation/sim step (halting cleanly on `YIELD_STOP` and auto-resuming after `1.0 s` clear without triggering `SAFETY_PAUSE` or `E_STOP`), render AEB overlay on FPV PiP, and expose `aeb_enabled` + `aeb_state` in config/status.
- [x] T024 Add compact Pit-Wall **AEB Toggle + Live Status Pill** (`AEB: CLEAR` / `SLOW` / `YIELD` / `BYPASSED (R)`) to both `FPV Drive` and `Overhead Drive` in `src/static/index.html`, `src/static/v2_tabs.css`, and `src/static/v2_tabs.js` (minimal `# [V2 HOOK]` in `app.js`, strictly `100vh` zero vertical scroll, `0` diff in `src/static/styles.css`).

### Phase 3C: Wave 3 Automated Pass Gate (`P1–P12`) & Full Regression Gate

- [x] T025 Create `tests/test_pedestrian_aeb.py` (`P1–P12`):
  - `P1`: `YoloSegOnnxDetector` graceful fallback when weights missing + real ONNX inference accuracy (`person` on projected Playmobil, `0` FP on cone).
  - `P2`: Feet-in-Corridor ROI rejects off-road room clutter (`x > 570`) while triggering on in-lane Playmobil feet.
  - `P3`: `PedestrianAebGate` FSM transitions (`CLEAR -> SLOWING -> YIELD_STOP -> 1.0 s auto-resume`), 2-tick entry confirmation, flat road-dash rejection, and `gear == "R"` bypass (`BYPASSED_R`).
  - `P4`: `PerceptionWorker` non-blocking latest-frame-wins throughput & clean thread shutdown.
  - `P5`: **End-to-End `SIM · FPV ONLY` (`RealisticTrackEnvironment`) `pedestrian_crossing` Pass Gate** — real `yolo11n-seg-480.onnx` + `PedestrianAebGate` achieves **`0` pedestrian collisions**, halts before the crossing Playmobil, and auto-resumes cleanly after clear.
  - `P6`: **End-to-End `SIM · OVERHEAD + FPV` (`ClosedLoopOverheadSim`) `pedestrian_crossing` Pass Gate** — achieves **`0` pedestrian collisions** in `D` and bypasses cleanly in `R`.
  - `P7`: **Negative Test (`static_obstacles`)** — **`0` false AEB stops** on orange cones and obstacle blocks in BOTH simulators.
  - `P8`: API & Pit-Wall UI contract (`aeb_enabled` toggle, `aeb_state` status, zero missing handlers).
  - `P9`: Live `src/app.py` simulator AEB loop (`speed == 0.0`, `algo_speed == 0.0` on `YIELD_STOP`, `0` collisions) + static Playmobil IoU (`0.952`, `center_dx = 0.0 px`).
  - `P10`: Both crossing pedestrians (`ped_adult_1` & `ped_child_2`) cross and clear without deadlock + awareness (`SIDE`/`FAR`) rendering + post-AEB HUD override card.
  - `P11`: **Zero Phantom AEB Stops** on `scenario="clean"` across `pink`, `white`, `dark` (`FPV Drive`) AND `Overhead Drive`.
  - `P12`: **Overhead Close-Mid Stop Distance (`<= 190 px`)**, clearing & auto-resume, plus high-contrast `ped_child_2` recall (`conf >= 0.50` at `~135 px`).
- [x] T026 Verify Wave 3 gate: `node --check` on JS files, full `python -m unittest discover -s tests -v` (`185 / 185` green), and `git diff origin/main -- src/vision_core.py src/hardware src/realistic_sim.py src/static/styles.css` strictly empty (`0` diff).

---

## Standalone Follow-Up Specs (1 SPEC = 1 Capability)

All Wave 1–3 tasks under `004` are complete (`185 / 185` green). **Issue `#5`** remains open pending live physical RC car & mat validation, and **Issue `#6`** remains open until all scenario capabilities pass end-to-end in their own standalone specs:
- **`005` (Issue `#8`):** Non-Pedestrian Obstacle Detection & Left-Side Overtaking (`static_obstacles`)
- **`006` (Issue `#9`):** Lead-Vehicle Following / Adaptive Cruise Control (`lead_vehicle`)
- **`007` (Issue `#7`):** Autonomous Reverse Parking & Mixed Traffic (`parking_bay`, `mixed_traffic`)
