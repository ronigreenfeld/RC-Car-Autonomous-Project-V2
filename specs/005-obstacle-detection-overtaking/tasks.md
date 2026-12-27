---
description: "Wave-ordered implementation tasks for Non-Pedestrian Obstacle Detection & Adaptive Obstacle Overtaking (Issue #8)"
---

# Tasks: Non-Pedestrian Obstacle Detection & Adaptive Obstacle Overtaking

**Input**: Design documents from `specs/005-obstacle-detection-overtaking/`  
**Prerequisites**: `spec.md`, `plan.md`, `research.md`, `data-model.md`, `contracts/obstacle-overtake-contract.md`, `quickstart.md`  
**Branch**: `v2-platform` (GitHub Issue `#8`, sim-verified under master Issue `#6`; strictly **`0` diff** in `src/vision_core.py`, `src/hardware/*`, `src/realistic_sim.py`, and `src/static/styles.css`)

---

## Wave 1 — 2-Layer Hybrid Obstacle Detector, Adaptive Planner, Overhead Seam & Unit/Benchmark Tests (`O1–O6`)

**Goal**: Build and verify the core zero-ground-truth-cheating perception and planning modules (`src/perception/obstacle_detector.py`, `src/planning/overtake_planner.py`), the `OverheadPurePursuitController` lateral-offset seam, and the alternating `static_obstacles` preset before touching `src/app.py` or UI files.

- [x] T001 [P] Update `static_obstacles` preset in `src/sim_scenarios/presets.py` to alternate 2 right-side + 2 left-side obstacles (`cone_1` at `d=+0.26`, `block_1` at `d=-0.24`, `cone_2` at `d=+0.24`, `block_2` at `d=-0.22`) so BOTH `PASS LEFT` and `PASS RIGHT` are demonstrated on every lap in both simulators.
- [x] T002 [P] Extend `DetectedObject` in `src/perception/types.py` with backward-compatible defaults per `data-model.md` (`DetectedObject.source`, `DetectedObject.lateral_zone`, `DetectedObject.left_clearance_frac`, `DetectedObject.right_clearance_frac`) so existing `P1–P12` callers remain 100% unchanged.
- [x] T003 [US1] Extend `YoloSegOnnxDetector` in `src/perception/yolo_seg_onnx.py` and `PerceptionWorker` in `src/perception/worker.py` (depends on T002) with zero-cost optional multi-class extraction (`include_obstacles=True`) from the single ONNX forward pass (`0 ms` extra ONNX cost), retaining non-person, non-vehicle COCO obstacle classes (`source="yolo_obj"`) while strictly excluding `person` (`class 0`, owned by `PedestrianAebGate`) and vehicle classes (`car=2, motorcycle=3, bus=5, truck=7`, reserved for Issue `#9`).
- [x] T004 [US1] Implement `ObstacleDetectorConfig` and `HybridObstacleDetector` in `src/perception/obstacle_detector.py` and export in `src/perception/__init__.py` (depends on T002, T003) per `data-model.md` (`ObstacleDetectorConfig.*`) and `contracts/obstacle-overtake-contract.md`:
  - Layer 1: consume non-person YOLO obstacle detections (`source="yolo_obj"`).
  - Layer 2: color-agnostic `CIE Lab` per-frame road-surface median sampling + chroma/lightness anomaly extraction inside the calibrated road corridor trapezoid (`< 3.0 ms/frame` CPU), strictly masking out padded active YOLO `person` masks/bboxes and suppressing achromatic lane dashes & outer curbs across `pink`, `white`, `dark`, and `Overhead` mats.
  - IoU deduplication + dual-side clearance calculation (`left_clearance_frac`, `right_clearance_frac`, `lateral_zone`).
- [x] T005 [US1] [US2] [US3] Implement `OvertakeConfig`, `OvertakeDecision`, `AdaptiveOvertakePlanner`, and `render_obstacle_overtake_overlay()` in `src/planning/overtake_planner.py` and export in `src/planning/__init__.py` (depends on T002, T004) per `data-model.md` (`OvertakeConfig.*`, `OvertakeDecision.*`) and `contracts/obstacle-overtake-contract.md`:
  - Deterministic sim-time-aware FSM (`LANE_KEEP -> SHIFT_OUT -> PASS_HOLD -> RETURN_CENTER`, plus `BLOCKED` and `BYPASSED_R`) with `>= 2`-tick entry confirmation, `LEFT`/`RIGHT` wider-clearance selection with `LEFT` tie-breaker + hysteresis lock, blind-spot `PASS_HOLD`, and `BLOCKED` stop (`speed_cap_scale=0.0`).
  - Diagnostic overlay drawing amber/cyan `OBS R` / `OBS L` / `OBS C` boxes, compact `PASS LEFT` / `PASS RIGHT` / `RETURN` / `BLOCKED` badge (non-overlapping with AEB banner), AND opaque bottom-center HUD override card (`Speed: 0% (OBS)`) when `state == "BLOCKED"` and `override_hud_cmd` is provided.
- [x] T006 [P] [US2] Add backward-compatible `lateral_offset_px: float = 0.0` parameter to `OverheadPurePursuitController.step()` in `src/overhead_drive/controller.py` per `contracts/obstacle-overtake-contract.md`, shifting `lookahead_pt` along the image-space right-hand normal `(-ty, tx)` (`< 0` shifts LEFT, `> 0` shifts RIGHT relative to travel direction in BOTH `CW` and `CCW`) only when `gear == "D"` and `lateral_offset_px != 0.0`.
- [x] T007 [US1] [US2] [US3] Create Wave 1 unit & benchmark tests (`O1–O6`) in `tests/test_obstacle_overtake.py` (depends on T001–T006):
  - `O1`: `HybridObstacleDetector` detects cones & blocks across all 4 surfaces (`pink`, `white`, `dark`, `Overhead`), runs in `< 3.0 ms/frame` CPU average, and accurately measures `left_clearance_frac` vs `right_clearance_frac` (`OBS R` vs `OBS L`).
  - `O2`: Strict pedestrian exclusion — active YOLO `person` mask/bbox (including orange `#1` shirt `ped_child_2`) produces `0` false obstacle detections.
  - `O3`: `AdaptiveOvertakePlanner` FSM — `2`-tick entry confirmation (rejects 1-frame flicker), selects `PASS LEFT` for right-side obstacles, `PASS RIGHT` for left-side obstacles, `LEFT` tie-breaker on centered obstacles, `BLOCKED` (`speed_cap_scale=0.0`) when both sides are narrow, and `BYPASSED_R` in `gear="R"`.
  - `O4`: Zero phantom obstacle detections / swerves on `scenario="clean"` across `pink`, `white`, `dark` (`FPV Drive`) AND `Overhead Drive`.
  - `O5`: Explicit `OverheadPurePursuitController` lateral-offset sign convention check — verifies `lateral_offset_px < 0` shifts target LEFT (`wheel_pct < 50`) and `lateral_offset_px > 0` shifts target RIGHT (`wheel_pct > 50`) relative to travel direction in BOTH `CW` and `CCW` (and bit-identical output when `lateral_offset_px == 0.0`).
  - `O6`: Overlay rendering smoke test verifying `OBS R`/`OBS L` boxes, `PASS LEFT`/`PASS RIGHT` badges, and opaque bottom-center HUD override card (`Speed: 0% (OBS)`) in `BLOCKED`.
- [x] T008 Verify Wave 1 gate: `python -m unittest tests.test_obstacle_overtake tests.test_pedestrian_aeb tests.test_sim_scenarios tests.test_overhead_drive -v` passes 100%, and `git diff origin/main -- src/vision_core.py src/hardware src/realistic_sim.py src/static/styles.css` is strictly empty (`0` diff). **STOP for review before Wave 2.**

---

## Wave 2 — Dual-Pipeline Integration (`FPV Drive` & `Overhead Drive`), Pit-Wall UI & Full E2E Pass Gate (`O7–O10`)

**Goal**: Wire `HybridObstacleDetector` + `AdaptiveOvertakePlanner` into both driving loops under the strict safety hierarchy, add compact `100vh` Pit-Wall controls, and verify full closed-loop `0`-collision passing across both simulators and all `186 + 10` tests.

- [x] T009 [US1] [US3] Wire `HybridObstacleDetector` + `AdaptiveOvertakePlanner` into `FPV Drive` (`SIM · FPV ONLY` and Live Auto) in `src/app.py` (minimal `# [V2 HOOK]` only, `0` diff in `src/vision_core.py` & `src/realistic_sim.py`, depends on T008):
  - Run after `vision_core.process_frame()` and strictly **before** `PedestrianAebGate` so `PedestrianAebGate` always preempts overtaking.
  - When `ovt_dec.state == "BLOCKED"`, enforce BOTH `cmd_speed = 0.0` and `algo_spd = 0.0` (and pass `override_hud_cmd=(cmd_wheel, algo_spd)` to `render_obstacle_overtake_overlay()` whenever AEB is `CLEAR` so the bottom-center HUD never contradicts the `0%` speedometer).
  - Expose `overtake_enabled` (default `True`), `overtake_state`, and `overtake_side` in `POST /api/options` and `GET /api/status` per `contracts/obstacle-overtake-contract.md`.
- [x] T010 [US2] [US3] Wire `HybridObstacleDetector` + `AdaptiveOvertakePlanner` into `Overhead Drive` (`SIM · OH+FPV` and Live Overhead, `gear == "D"` only) in `src/overhead_drive/types.py` and `src/overhead_drive/service.py` (depends on T008):
  - Feed rate-limited `ovt_dec.overhead_lateral_offset_px` into `self._ctrl.step(ws, now_s=..., lateral_offset_px=...)` in `gear == "D"`; bypass cleanly (`BYPASSED_R`, `0.0` offset) in `gear == "R"` and reset while `IDLE` / `E_STOP`.
  - Enforce strict priority: `E-STOP` > `SAFETY_PAUSE` > `PedestrianAebGate` > `AdaptiveOvertakePlanner` (`BLOCKED` zeroes throttle cleanly without latching `E-STOP`) > Pure Pursuit.
  - Render `render_obstacle_overtake_overlay()` on the FPV PiP frame and expose `overtake_enabled`, `overtake_state`, and `overtake_side` in config/status per `contracts/obstacle-overtake-contract.md`.
- [x] T011 [P] [US4] Add compact Pit-Wall `Obstacle Overtake` toggle (`chkFpvOvt` / `odChkOvt`, default ON) and live status pill (`fpvOvtPill` / `odOvtPill`: `OVT: CLEAR / LEFT / RIGHT / RETURN / BLOCKED / BYPASSED (R) / OFF`) in `src/static/index.html`, `src/static/v2_tabs.css`, and `src/static/v2_tabs.js` (minimal `# [V2 HOOK]` in `src/static/app.js` if needed, `0` diff in `src/static/styles.css`, strictly `100vh` zero vertical scroll and zero top-header overlap).
- [x] T012 [US1] Add `O7` E2E test in `tests/test_obstacle_overtake.py` (depends on T009): `FPV Drive` (`SIM · FPV ONLY`) passes `static_obstacles` across `pink_realistic`, `white_realistic`, and `dark_realistic` with **`0` obstacle collisions**, **`0` off-track exits**, **`0` false Pedestrian AEB stops**, and verified BOTH `PASS LEFT` and `PASS RIGHT` activations.
- [x] T013 [US2] Add `O8` E2E test in `tests/test_obstacle_overtake.py` (depends on T010): `Overhead Drive` (`SIM · OH+FPV`, `gear="D"`) passes `static_obstacles` with **`0` obstacle collisions**, **`0` off-track exits**, **`0` false Pedestrian AEB stops**, verified BOTH `PASS LEFT` and `PASS RIGHT`, and clean `BYPASSED_R` in `gear="R"`.
- [x] T014 [US3] [US4] Add `O9` (pedestrian preemption during active `SHIFT_OUT`/`PASS_HOLD` immediately halts car with `YIELD_STOP` and `0` pedestrian collisions) and `O10` (API & Pit-Wall UI contract for `chkFpvOvt`, `fpvOvtPill`, `odChkOvt`, `odOvtPill`, toggle off/on, and `BLOCKED` `speed == algo_speed == 0.0` parity) in `tests/test_obstacle_overtake.py` (depends on T009–T011).
- [x] T015 Final Wave 2 verification gate: run `node --check src/static/v2_tabs.js`, `node --check src/static/app.js`, full `python -m unittest discover -s tests -v` (`100%` green across all `186` existing tests + `O1–O10`), and confirm `git diff origin/main -- src/vision_core.py src/hardware src/realistic_sim.py src/static/styles.css` is strictly empty (`0` diff). **STOP before committing/pushing for browser review.**

---

## Dependencies & Execution Order

- **Wave 1 (`T001–T008`)**: `T001`, `T002`, and `T006` can run in parallel → `T003` → `T004` → `T005` → `T007` → `T008` (STOP for review).
- **Wave 2 (`T009–T015`)**: `T009`, `T010`, and `T011` can run in parallel after Wave 1 approval → `T012`, `T013`, `T014` → `T015` (STOP for browser review).
- **Issue Policy**: Keep Issue `#8` OPEN until live physical RC car + mat validation, and keep Issue `#6` OPEN until all scenario specs pass end-to-end.
