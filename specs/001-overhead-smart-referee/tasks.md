---

description: "Executable task list for Overhead Smart Referee Completion (GitHub Issue #2)"
---

# Tasks: Overhead Smart Referee Completion

**Input**: Design documents from `/specs/001-overhead-smart-referee/`  
**Prerequisites**: `plan.md`, `spec.md`, `research.md`, `data-model.md`, `contracts/world-state-and-api.md`, `quickstart.md`  
**Branch**: `v2-platform` (GitHub Issue `#2`; `src/vision_core.py` MUST remain untouched)

**Tests**: Automated tests (`R9–R14` in `tests/test_referee.py` plus full regression pass across `tests/test_system.py` and `tests/test_referee.py`) are explicitly required by Constitution Principle IV and Issue `#2`.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies on incomplete tasks)
- **[Story]**: Maps task to User Story (`[US1]`, `[US2]`, `[US3]`, `[US4]`)
- All paths are relative to repository root (`c:\Users\ronig\Desktop\RC-Car-Platform-V2`).

---

## Phase 1: Setup (Baseline Verification)

**Purpose**: Confirm clean starting state and zero-regression baseline before modifying `src/referee/`.

- [x] T001 Verify current branch is `v2-platform`, confirm `python -m unittest discover -s tests -v` passes all 75 existing tests, and verify `src/vision_core.py` is clean (`git diff src/vision_core.py`)
- [x] T002 [P] Create `tools/` directory and scaffold `tools/generate_aruco_corners.py` CLI entry point for printable A4 corner markers (`DICT_4X4_50`, IDs `0=TL, 1=TR, 2=BR, 3=BL`)

---

## Phase 2: Foundational (Shared Overhead Vision & Map Layer)

**Purpose**: Establish the two-layer architecture (`OverheadWorldState` contract + `OverheadVisionLayer` + non-blocking Windows DirectShow camera discovery) that all user stories and future overhead driving (`#3`, `#4`) depend on.

**⚠️ CRITICAL**: Complete Phase 2 before starting User Stories 1–4.

- [x] T003 Extend data contracts in `src/referee/types.py` with `CarPose` (citing `data-model.md`: `CarPose.heading_rad`, `CarPose.heading_valid`, `CarPose.confidence`, `CarPose.status`, `CarPose.off_track_pct`), `TrackGeometry` (`TrackGeometry.centerline_waypoints`, `TrackGeometry.has_homography`, `TrackGeometry.has_mask`), frozen JSON-serializable `OverheadWorldState` (`OverheadWorldState.cars`, `OverheadWorldState.track`), `FoulEvent` (`FoulEvent.foul_type`, `FoulEvent.penalty_s`), and new fields on `RefereeConfig` (`RefereeConfig.participant_mode`, `RefereeConfig.record_race`), `TrackProfile` (`TrackProfile.centerline_waypoints`, `TrackProfile.aruco_calibrated`), `CarRaceTelemetry` (`CarRaceTelemetry.lpm`, `CarRaceTelemetry.final_lpm`, `CarRaceTelemetry.foul_events`), and `RefereeSnapshot` (`has_centerline`, `aruco_calibrated`, `recording_active`, `last_export_dir`, `dropped_rec_frames`)
- [x] T004 [P] Implement non-blocking Windows DirectShow camera discovery in `src/referee/camera_discovery.py` using `imageio-ffmpeg` (`ffmpeg -list_devices true -f dshow -i dummy`, `2.0s` timeout, fallback to `USB Webcam 0/1/2`) aligned 1-to-1 with `cv2.CAP_DSHOW` indices
- [x] T005 Update `OverheadCarTracker` in `src/referee/detector_tracker.py` to support explicit `participant_mode` (`solo` tracks Car A via FG-only without roof stickers; `head_to_head` tracks Car A & Car B via circular HSV roof stickers), emit `heading_rad: Optional[float]` (`None` until valid motion) + `heading_valid: bool`, and compute decaying `confidence` (`1.0` detected, linear decay during coasting, `0.0` lost) per `data-model.md` (`CarPose.heading_rad`, `CarPose.heading_valid`, `CarPose.confidence`)
- [x] T006 Create Shared Overhead Vision & Map Layer coordinator `OverheadVisionLayer` in `src/referee/vision_layer.py` wrapping perspective alignment, empty-track background, track mask, derived centerline geometry, and `OverheadCarTracker` to emit immutable `OverheadWorldState` snapshots per frame
- [x] T007 Refactor `src/referee/worker.py` to wire `OverheadVisionLayer -> RaceEngine`, verify `cv2.CAP_DSHOW` 1-to-1 index alignment with `camera_discovery.py` (preserving manual index fallback), and expose serialized `OverheadWorldState` on the non-blocking worker state output channel (`RefereeProcessManager.get_world_state()`)
- [x] T008 Update `src/referee/router.py` to add `GET /api/referee/cameras` and expose extended readiness/world-state fields in `GET /api/referee/status`

**Checkpoint**: Foundation ready — `OverheadWorldState` is emitted cleanly by the Shared Overhead Vision & Map Layer, existing `R1–R8b` tests pass, and User Stories 1–4 can proceed.

---

## Phase 3: User Story 1 - Solo Race Judging & Stable LPM Evaluation (Priority: P1) 🎯 MVP

**Goal**: Deliver dedicated Solo mode (1 car tracked via background subtraction alone, no roof stickers required, Car B UI hidden) and non-jittering completed-lap Laps Per Minute (`LPM`) calculation.

**Independent Test**: Run a Solo 3-lap and 60s timed race on a stickerless synthetic car; verify Car B is excluded, live LPM is `0.00` during lap 1 and equals `completed_laps / elapsed_time_of_completed_laps_in_minutes` thereafter, final timed LPM is accurate, and `tests/test_referee.py` (`test_r9_solo_mode_and_stable_lpm`) passes.

### Tests for User Story 1

- [x] T009 [P] [US1] Add automated test `test_r9_solo_mode_and_stable_lpm` in `tests/test_referee.py` verifying Solo stickerless tracking (`participant_mode="solo"`), `0.00` LPM before lap 1, exact completed-lap LPM on laps 1–3 (`±0.05 LPM`), and clean final LPM in timed mode

### Implementation for User Story 1

- [x] T010 [US1] Update `RaceEngine` in `src/referee/race_engine.py` to enforce `participant_mode="solo"` (only active Car A tracked/scored), compute stable live `lpm` (`0.0` before lap 1; `laps / (completed_elapsed_s / 60.0)` thereafter) and timed `final_lpm` per `data-model.md` (`CarRaceTelemetry.lpm`, `CarRaceTelemetry.final_lpm`, `RefereeConfig.participant_mode`)
- [x] T011 [US1] Update overlay rendering in `src/referee/worker.py` to display live `LPM` on the HUD and hide Car B elements when `participant_mode == "solo"`
- [x] T012 [US1] Update `#tab-referee` in `src/app.py` to add a `Solo` / `Head-to-Head` selector, hide unused Car B scoreboard/calibration controls in Solo mode, and display live `LPM` on each active car card

**Checkpoint**: User Story 1 (MVP) is complete and independently verified.

---

## Phase 4: User Story 2 - Head-to-Head Competition, Virtual Start/Finish & Auto-Sectors (Priority: P1)

**Goal**: Derive a spur-pruned, cyclically smoothed closed-loop centerline from `track_mask` and use it to auto-place `S1`, `S2`, `S3` evenly after the user draws a virtual Shared Start/Finish line (with hairpin-safe clamped gate lengths and full manual adjustment).

**Independent Test**: Extract centerline from a track mask (with and without skeleton spurs, plus a broken non-loop mask for graceful fallback), draw a virtual Shared Start/Finish line, verify `S1/S2/S3` are placed at 25%/50%/75% with smooth perpendicular tangents and clamped lengths, and run a 2-car Shared-Line Photo-Finish race (`test_r10_centerline_auto_sectors_and_shared_line`).

### Tests for User Story 2

- [x] T013 [P] [US2] Add automated test `test_r10_centerline_auto_sectors_and_shared_line` in `tests/test_referee.py` verifying spur-pruned cyclic centerline extraction, graceful `has_centerline=False` degradation on non-closed masks, hairpin-safe clamped auto-sectors (`S1/S2/S3` at 25%/50%/75%), and 2-car Shared-Line Photo-Finish

### Implementation for User Story 2

- [x] T014 [US2] Implement `extract_ordered_centerline(track_mask, num_waypoints=200)` in `src/referee/calibration.py` with distance-transform ridge/thinning, dead-end spur pruning down to the single closed cycle, arc-length resampling, cyclic smoothing, and graceful empty fallback (`has_centerline=False`) per `data-model.md` (`TrackGeometry.centerline_waypoints`, `TrackProfile.centerline_waypoints`)
- [x] T015 [US2] Implement `auto_place_sectors_from_finish(centerline_waypoints, finish_gate, track_mask, parallax_margin_px, max_half_len_px)` in `src/referee/calibration.py` computing tangents over a smoothed waypoint window and clamping gate half-lengths so gates never protrude into adjacent lanes on tight hairpins
- [x] T016 [US2] Wire `extract_ordered_centerline` into `OverheadVisionLayer` (`src/referee/vision_layer.py`), persist `centerline_waypoints` in `save_profile`/`load_profile` (`src/referee/calibration.py`), and update `POST /api/referee/shared_line` (`src/referee/router.py`, `src/referee/worker.py`) to accept `auto_sectors: bool = True`
- [x] T017 [US2] Add interactive **Draw Shared Finish Line** tool button and canvas click handler in `#tab-referee` (`src/app.py`) triggering `POST /api/referee/shared_line` with `auto_sectors=true` while preserving manual `3 Sectors` override

**Checkpoint**: User Stories 1 and 2 work independently across Solo, Pursuit, and Shared Line modes.

---

## Phase 5: User Story 3 - Configurable Informational Off-Track Fouls & Extensible Event Model (Priority: P2)

**Goal**: Record debounced off-track excursions (`>= 80%`, configurable) as extensible typed `FoulEvent` records (informational only, no stopped-on-track foul, preserving AEB compatibility and silent reverse/shortcut lap rejection).

**Independent Test**: Run `test_r11_typed_foul_events_and_aeb_stop_compatibility` verifying a 30s on-track stop logs `0` fouls, edge riding (`< 80%`) logs `0` fouls, a full excursion (`>= 80%`) logs `1` typed `FoulEvent(foul_type="off_track", penalty_s=0.0)` without overriding the winner, and reverse/shortcut crossings award `0` laps and `0` fouls.

### Tests for User Story 3

- [x] T018 [P] [US3] Add automated test `test_r11_typed_foul_events_and_aeb_stop_compatibility` in `tests/test_referee.py` verifying extensible typed `FoulEvent` creation, `0` fouls on 30s stationary AEB car, informational-only winner verdict, and silent reverse/shortcut lap rejection

### Implementation for User Story 3

- [x] T019 [US3] Update `RaceEngine` in `src/referee/race_engine.py` to append typed `FoulEvent(car_id, foul_type="off_track", race_elapsed_s, value=off_track_pct, penalty_s=0.0)` on each debounced `off_track_event` per `data-model.md` (`FoulEvent.foul_type`, `FoulEvent.penalty_s`, `CarRaceTelemetry.foul_events`), keeping scoring informational-only
- [x] T020 [US3] Update `#tab-referee` scoreboard in `src/app.py` to display per-car informational foul counts and off-track warning badges cleanly alongside laps, LPM, and times

**Checkpoint**: User Story 3 is complete and independently verified.

---

## Phase 6: User Story 4 - Auto-Assisted Calibration, Manual Fallback & Isolated Artifact Export (Priority: P2)

**Goal**: Deliver optional 4-corner ArUco auto-perspective (`DICT_4X4_50`, marker centers, 14% padding), optional closed-border + internal-dash auto track mask, step-by-step readiness/clear UX with clear `last_message` feedback, and isolated low-priority race recording/export (`summary.json`, `summary.csv`, `raw_overhead.mp4`, `overlay_overhead.mp4`).

**Independent Test**: Run `R12` (4-corner ArUco auto-corners + manual fallback), `R13` (auto track mask + `clear_step` + camera discovery), and `R14` (isolated race recording/export verifying playable `raw_overhead.mp4` unwarped, `overlay_overhead.mp4` annotated, `summary.json` with `recorded_fps`, and `summary.csv` under `runs/referee/`).

### Tests for User Story 4

- [x] T021 [P] [US4] Extend `SyntheticOverheadSource` in `src/referee/synthetic_source.py` with optional `draw_aruco_corners: bool = False` rendering `DICT_4X4_50` markers `0..3` at the 4 mat corners
- [x] T022 [P] [US4] Add `test_r12_aruco_auto_corners_and_manual_fallback` in `tests/test_referee.py` verifying marker-center detection (rotation-invariant), 14% padded Homography (`< 2 px` error), and graceful fallback when `< 4` markers are present
- [x] T023 [P] [US4] Add `test_r13_auto_track_mask_clear_step_and_camera_discovery` in `tests/test_referee.py` verifying closed-border + internal-dash auto track mask, `clear_step`, and mocked non-blocking camera discovery parsing
- [x] T024 [P] [US4] Add `test_r14_isolated_race_artifact_export` in `tests/test_referee.py` verifying `summary.json` (including `recorded_fps`), `summary.csv`, unwarped `raw_overhead.mp4`, and annotated `overlay_overhead.mp4` creation + clean flush/close on finish, stop, and restart

### Implementation for User Story 4

- [x] T025 [P] [US4] Implement `detect_aruco_corners(frame_bgr)` (locked to `DICT_4X4_50`, IDs `0=TL, 1=TR, 2=BR, 3=BL`, returning exact **marker centers**) and `auto_detect_track_mask(bg_topdown_bgr)` (closed-contour continuous borders + internal dashed-marking heuristic) in `src/referee/calibration.py`
- [x] T026 [P] [US4] Complete printable A4 marker generator in `tools/generate_aruco_corners.py` (`DICT_4X4_50`, IDs `0..3` labeled `TL/TR/BR/BL`)
- [x] T027 [P] [US4] Implement `RaceArtifactRecorder` in `src/referee/exporter.py` with bounded async writer thread (`queue.Queue(maxsize=30)`, drop-on-full), explicit `.copy()` of both `raw_frame` and `overlay_frame` before enqueue, FPS alignment logged as `recorded_fps` in `summary.json`, `summary.csv` export, and guaranteed flush/close on finish, manual stop, or race restart
- [x] T028 [US4] Integrate `auto_corners`, `auto_mask`, `clear_step`, and `RaceArtifactRecorder` (gated by `RefereeConfig.record_race`, default `True`) into `src/referee/worker.py`, writing clear diagnostic `last_message` strings on auto-calibration success or manual fallback
- [x] T029 [US4] Add `POST /api/referee/auto_corners`, `POST /api/referee/auto_mask`, `POST /api/referee/clear_step`, and `GET /api/referee/exports` endpoints in `src/referee/router.py`
- [x] T030 [US4] Update `#tab-referee` in `src/app.py` with: dynamic USB camera name selector (via `/api/referee/cameras` + manual index fallback), `Auto Corners (ArUco)` & `Auto Track Mask` buttons alongside manual fallbacks, per-step calibration readiness badges & `Clear` button, `Record Race` toggle (default ON), prominent `last_message` status banner, and post-race summary & export folder display

**Checkpoint**: All 4 User Stories are complete and independently testable.

---

## Phase 7: Polish, Exports & Full Regression Gate

**Purpose**: Verify clean public exports, zero edits to `src/vision_core.py`, and 100% pass rate across all baseline and extension tests.

- [x] T031 Update `src/referee/__init__.py` to export `CarPose`, `TrackGeometry`, `OverheadWorldState`, `FoulEvent`, `OverheadVisionLayer`, `RaceArtifactRecorder`, `detect_aruco_corners`, `auto_detect_track_mask`, `extract_ordered_centerline`, `auto_place_sectors_from_finish`, and `discover_usb_cameras` while keeping all existing exports intact
- [x] T032 Verify `git diff src/vision_core.py` is empty (`0` diff), verify `runs/` and `profiles/` remain gitignored, and run the full regression suite `python -m unittest discover -s tests -v` (all 66 `tests/test_system.py` tests + all `R1–R14` `tests/test_referee.py` tests must pass)
- [x] T033 Validate end-to-end flows from `specs/001-overhead-smart-referee/quickstart.md` (Solo LPM, Head-to-Head Shared Line + Auto-Sectors, ArUco/Auto-Mask + Manual Fallback, and `runs/referee/` artifact playback)

---

## Dependencies & Execution Order

### Phase Dependencies
- **Phase 1 (Setup)** → **Phase 2 (Foundational)** → **Phases 3–6 (User Stories US1–US4)** → **Phase 7 (Polish & Regression Gate)**
- **Within User Stories**: US1 (P1) and US2 (P1) can proceed immediately after Phase 2; US3 (P2) and US4 (P2) depend on Phase 2 (US4's `auto_mask` also calls US2's `extract_ordered_centerline`).

### Parallel Opportunities
- **Phase 2**: `T004` (`camera_discovery.py`) can run in parallel with `T003`/`T005`.
- **Phase 6**: `T021`, `T022`, `T023`, `T024` (tests/sim) and `T025`, `T026`, `T027` (`calibration.py`, `tools/generate_aruco_corners.py`, `exporter.py`) touch distinct files and can be implemented in parallel before wiring in `T028–T030`.

### Implementation Strategy (Incremental MVP)
1. **Milestone 1 (MVP)**: Phase 1 + Phase 2 + Phase 3 (`US1` — Solo Mode & Stable LPM + `OverheadWorldState` foundation).
2. **Milestone 2**: Phase 4 (`US2` — Ordered Centerline, Virtual Shared Finish Line & Auto-Sectors) + Phase 5 (`US3` — Extensible Typed Off-Track Fouls).
3. **Milestone 3 (Issue `#2` Complete)**: Phase 6 (`US4` — ArUco Auto-Corners, Auto-Mask, Camera Discovery, Isolated Video/Summary Export) + Phase 7 (Full Regression Gate).

