# Feature Specification: Lead-Vehicle Detection & Adaptive Cruise Control (ACC / Stop-and-Go)

**Feature Branch**: `v2-platform` (Spec directory: `specs/006-lead-vehicle-following`)  
**GitHub Issue**: `#9` (Simulator verification under master testbed Issue `#6`; Issue `#9` stays OPEN until live hardware validation; Issue `#6` stays OPEN until all scenarios pass)  
**Created**: 2026-12-27  
**Status**: Draft  
**Input**: Standalone specification for **Issue #9: Lead-Vehicle Detection & Adaptive Cruise Control (ACC / Stop-and-Go)** scoped to **`FPV Drive`** (`SIM · FPV ONLY` and Live FPV), with strictly zero ground-truth cheating and `0` diff in protected `main` files.

> **Scope Update (2026-12-28):** `Lead ACC` and the `lead_vehicle` scenario have been scoped exclusively to **`FPV Drive`** (`SIM · FPV ONLY` and Live FPV) and removed from `Overhead Drive` (runtime, REST API, Pit-Wall UI, `SIM · OH+FPV`, and Overhead-only tests). User Story 2 below is retained for historical context only and is out of active scope.

---

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Safe Gap-Controlled Following & Stop-and-Go in `FPV Drive` (Priority: P1)

An operator runs `FPV Drive` (in `Simulator` on `lead_vehicle` across `pink`, `white`, or `dark` track themes, or on the live RC car) with `Lead ACC` enabled. When the vehicle approaches a slower or stopping lead RC car traveling ahead in the same lane, the perception pipeline detects the lead vehicle strictly from FPV camera pixels, estimates its normalized road depth / apparent width gap, smoothly scales down the ego car's speed (`FOLLOW`) to maintain a safe following gap, comes to a full stop (`STOP_AND_GO`, `0%` throttle) if the lead vehicle halts or gap becomes too close, and smoothly resumes following once the lead vehicle pulls away — with `0` rear-end collisions and `0` off-track exits.

**Why this priority**: Smooth longitudinal speed regulation and collision-free Stop-and-Go behind a moving lead vehicle is the core capability of Issue `#9` on the primary `FPV Drive` pipeline without modifying `vision_core`.

**Independent Test**: Run `FPV Drive` (`SIM · FPV ONLY`) on `lead_vehicle` (covering both `periodic_slowdown` and `stop_and_go` lead profiles) across `pink`, `white`, and `dark`; verify `0` lead-vehicle collisions, `0` off-track exits, `0` false Pedestrian AEB stops, and smooth transitions `CRUISE -> FOLLOW -> STOP_AND_GO -> FOLLOW/CRUISE`.

**Acceptance Scenarios**:

1. **Given** `FPV Drive` is running on `lead_vehicle` (`pink`, `white`, or `dark`) with `Lead ACC` enabled and a slower lead car ahead (`periodic_slowdown`), **When** the ego car closes into the following corridor depth, **Then** the detector emits `DetectedObject(kind="lead_vehicle")`, `AccPlanner` transitions from `CRUISE` to `FOLLOW` with smooth speed scaling (`0 < speed_scale < 1`), and tracks safely behind the lead car with `0` collisions.
2. **Given** the lead car brakes to a full stop (`stop_and_go` profile) or the gap closes below the minimum stop threshold, **When** the ego car approaches, **Then** `AccPlanner` transitions to `STOP_AND_GO`, commands `cmd_speed = 0.0` and `algo_spd = 0.0` with an opaque `Speed: 0% (ACC)` HUD override card, holds safely until the lead car pulls away, and smoothly resumes without colliding.
3. **Given** the lead car is detected in the lane ahead, **When** both `Lead ACC` and `Obstacle Overtake` are enabled, **Then** the lead car region is strictly excluded from `HybridObstacleDetector` so the ego car follows the lead vehicle rather than swerving to overtake it as a static obstacle.

---

### User Story 2 - Lead-Vehicle Following in `Overhead Drive` (`gear == "D"`) with Reverse Bypass (Priority: P1)

An operator runs `Overhead Drive` (`SIM · OH+FPV` on `lead_vehicle` or Live Overhead with passive FPV enabled) in Drive (`D`) gear. The same vision-based lead-vehicle detector analyzes the nose-mounted FPV feed and feeds `AccPlanner`'s speed scale (`0.0..1.0`) into the overhead drive command path so the ego car smoothly regulates speed and stops behind the lead vehicle without disturbing solo FG-only overhead tracking. When shifted to Reverse (`R`), `Lead ACC` automatically bypasses (`ACC: BYPASSED (R)`).

**Why this priority**: Issue `#6` requires both simulation pipelines (`SIM · FPV ONLY` and `SIM · OH+FPV`) to pass `lead_vehicle` end-to-end with `0` collisions while preserving Issue `#4` reverse driving.

**Independent Test**: Run `Overhead Drive` (`SIM · OH+FPV`, `gear == "D"`) on `lead_vehicle` and verify `0` lead-vehicle collisions, `0` off-track exits, `0` false Pedestrian AEB stops, and `ACC: BYPASSED (R)` when shifted to `R`.

**Acceptance Scenarios**:

1. **Given** `Overhead Drive` is running in `gear == "D"` on `lead_vehicle` with `Lead ACC` enabled, **When** the nose FPV feed detects the lead car ahead, **Then** `AccPlanner` smoothly modulates throttle (`FOLLOW`) or halts cleanly (`STOP_AND_GO`, `speed_pct = 0.0`) without latching `E-STOP` or `SAFETY_PAUSE`, and auto-resumes as the lead car moves away.
2. **Given** `Overhead Drive` is shifted into Reverse (`gear == "R"`), **When** driving in reverse, **Then** `Lead ACC` automatically reports `BYPASSED_R` with `speed_scale = 1.0`.

---

### User Story 3 - Strict Safety Priority Hierarchy & Zero Phantom Activations on Clean Tracks (Priority: P1)

An operator drives on `clean` tracks (no lead vehicle) or encounters a Playmobil pedestrian while following a lead vehicle. On `clean` tracks across all 3 `FPV Drive` themes and `Overhead Drive`, multi-frame entry confirmation guarantees `0` phantom ACC slowdowns or stops. If a pedestrian enters the corridor at any moment during `FOLLOW`, `PedestrianAebGate` immediately preempts `Lead ACC` and halts the vehicle safely.

**Why this priority**: Phantom braking on empty tracks degrades driving fluency, and pedestrian safety must always strictly outrank ACC following.

**Independent Test**: Run full laps on `scenario="clean"` across `pink`, `white`, `dark` (`FPV Drive`) and `Overhead Drive` asserting `0` ACC activations; run a priority test introducing a pedestrian during `FOLLOW` asserting immediate `PedestrianAebGate` (`YIELD_STOP`) preemption.

**Acceptance Scenarios**:

1. **Given** `scenario="clean"` on `pink`, `white`, `dark` (`FPV Drive`) or `Overhead Drive`, **When** the car completes full laps around straightaways and tight curves, **Then** `AccPlanner` stays strictly in `CRUISE` (`0` phantom `FOLLOW` or `STOP_AND_GO` events).
2. **Given** the vehicle is in `FOLLOW` behind a lead car, **When** a Playmobil pedestrian triggers `PedestrianAebGate` (`YIELD_STOP` or `SLOWING`), **Then** `PedestrianAebGate` strictly preempts `AccPlanner` (`E-STOP` > `SAFETY_PAUSE` > `Pedestrian AEB` > `Lead-Vehicle ACC` > `Obstacle Overtake` > `Base Lane Following`).

---

### User Story 4 - Cohesive Pit-Wall UI Controls & Diagnostic FPV Overlay (Priority: P2)

An operator toggles and monitors `Lead ACC` from the Pit-Wall cockpit in both `FPV Drive` and `Overhead Drive` within the strict `100vh` zero-vertical-scroll layout. The FPV overlay renders a crisp `LEAD` bounding box and compact `ACC: FOLLOW` / `ACC: STOP` badge without colliding with the `YIELD: PEDESTRIAN` banner or bottom-center `vision_core` HUD.

**Why this priority**: Clear visibility of lead-vehicle lock, estimated gap depth, and ACC state enables rapid tuning and live hardware debugging.

**Independent Test**: Verify DOM IDs, toggle off/on behavior, status pill labels (`ACC: CRUISE / FOLLOW / STOP / BYPASSED (R) / OFF`), and `100vh` zero-scroll layout in both tabs.

**Acceptance Scenarios**:

1. **Given** either `FPV Drive` or `Overhead Drive` is active, **When** the operator toggles `Lead ACC` OFF, **Then** `AccPlanner` resets to `CRUISE`, stops scaling speed, and displays `ACC: OFF`.
2. **Given** `AccPlanner` enters `STOP_AND_GO` (`speed == 0%`) while `PedestrianAebGate` is `CLEAR`, **When** viewing the annotated FPV stream, **Then** an opaque bottom-center HUD override card displays `Speed: 0% (ACC)` so the video HUD never contradicts the `0%` speedometer.

---

### Edge Cases

- **Simulated vector lead-car sprite below pretrained COCO `car` threshold**: Read-only probing showed pretrained `yolo11n-seg-480.onnx` scores `~0.02` for COCO `car` on the vector-drawn `rc_lead_car.png` sprite (which has two symmetric red taillights + blue body + dark wheels). Therefore, lead-vehicle detection MUST combine Layer 1 (zero-extra-cost YOLO COCO vehicle classes `{car, truck, bus, motorcycle}` for real physical cars / future fine-tuned weights) with a pixel-only Layer 2 visual fallback (symmetric paired red taillight + compact centered rear-vehicle body detector inside the forward road corridor, strictly excluding `person` masks and cones/blocks).
- **Separation from cones/blocks (`static_obstacles`)**: A single orange traffic cone or yellow block has NO paired symmetric horizontal taillights and is narrower/off-center; `LeadVehicleDetector` must produce `0` false `lead_vehicle` detections on `static_obstacles`, while any confirmed `lead_vehicle` bbox is masked out of `HybridObstacleDetector` so the car follows rather than overtaking the lead car.
- **Stop-and-go chatter / oscillation**: Hysteresis between `FOLLOW` and `STOP_AND_GO` (separate stop-entry depth vs resume-exit depth + brief minimum stop hold) prevents rapid `0% <-> 12%` throttle chatter when hovering near the target gap.
- **Lead car disappears around a tight hairpin**: Brief loss of sight around a curve (`< loss_hold_s`) smoothly ramps speed back toward `CRUISE` rather than jolting instantly to `100%`.

---

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001 (Zero Ground-Truth Cheating — NON-NEGOTIABLE)**: All lead-vehicle detection and gap/depth estimation MUST operate strictly from real/simulated FPV camera pixels. Neither the detector nor `AccPlanner` may read `ScenarioTickMetrics`, `FpvProjectionTruth`, or simulator entity positions.
- **FR-002 (Hybrid Zero-Extra-Cost Lead-Vehicle Detector)**: The system MUST provide a real-time CPU-only lead-vehicle detector (`src/perception/lead_vehicle_detector.py`, `< 2.5 ms/frame` added CPU cost, zero new dependencies) combining:
  - **Layer 1 — Free YOLO-Seg Vehicle Classes (`0 ms` extra ONNX cost):** Reuse the existing `yolo11n-seg-480.onnx` forward pass to decode COCO vehicle classes `{2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}` inside the forward road corridor as `DetectedObject(kind="lead_vehicle", source="yolo_vehicle")`, strictly separated from `person` (owned by `PedestrianAebGate`) and non-vehicle `obstacle` (owned by `AdaptiveOvertakePlanner`).
  - **Layer 2 — Pixel-Only Rear-Vehicle Visual Fallback (`< 2.5 ms/frame`):** For miniature/simulated RC lead cars below pretrained COCO thresholds, detect paired horizontal symmetric red rear taillights + compact centered rear-vehicle body inside the forward corridor trapezoid (strictly masking out active YOLO `person` masks and rejecting single cones/blocks), emitting `DetectedObject(kind="lead_vehicle", source="rear_marker")`.
- **FR-003 (Strict Separation From Pedestrians & Static Obstacles)**:
  - `LeadVehicleDetector` MUST exclude all pixels overlapping active YOLO `person` masks/bboxes and produce `0` false triggers on `static_obstacles` (single cones/blocks).
  - `HybridObstacleDetector` MUST exclude regions overlapping confirmed `lead_vehicle` detections so the ego car follows a lead vehicle rather than swerving around it.
- **FR-004 (Strict Safety Priority Hierarchy)**: Command arbitration across both pipelines MUST enforce: `E-STOP` > `SAFETY_PAUSE` > `Pedestrian AEB (YIELD_STOP / SLOWING)` > `Lead-Vehicle ACC (STOP_AND_GO / FOLLOW)` > `Adaptive Obstacle Overtaking` > `Base Lane Following`, with automatic `BYPASSED_R` in `Overhead Drive` Reverse (`R`) gear.
- **FR-005 (Deterministic `AccPlanner` FSM)**: Provide `src/planning/acc_planner.py` implementing a sim-time-aware (`now_s`) FSM (`CRUISE -> FOLLOW -> STOP_AND_GO`, plus `BYPASSED_R`) with:
  - Multi-frame entry confirmation (`entry_confirm_ticks >= 2`) to prevent phantom slowdowns on `clean` tracks.
  - Smooth proportional `speed_scale` (`0.0..1.0`) in `FOLLOW` based on normalized corridor depth / apparent width gap.
  - Hysteresis between `FOLLOW` and `STOP_AND_GO` (distinct stop vs resume depth thresholds + brief hold) to eliminate stop/go chatter.
  - On `STOP_AND_GO`: `speed_scale = 0.0`, forcing both `cmd_speed = 0.0` and `algo_spd = 0.0` (and painting the opaque `Speed: 0% (ACC)` bottom-center HUD override card when `PedestrianAebGate` is `CLEAR`).
- **FR-006 (Dual-Pipeline Integration — Zero Diff in Protected Files)**:
  - **`FPV Drive` (`src/app.py`, minimal `# [V2 HOOK]` only):** Runs after `vision_core.process_frame()` and `AdaptiveOvertakePlanner`, and strictly **before** `PedestrianAebGate` and drive/sim output. Exposes `acc_enabled` (default `True`), `acc_state`, and `acc_gap_depth` in `/api/options` and `/api/status`.
  - **`Overhead Drive` (`src/overhead_drive/service.py`, `types.py`):** Runs on nose FPV frames in `gear == "D"` only (auto-bypassed as `BYPASSED_R` in `gear == "R"` and reset on `IDLE`/`E-STOP`), modulating throttle smoothly without latching `E-STOP`/`SAFETY_PAUSE` or disturbing solo FG-only overhead tracking. Exposes `acc_enabled`, `acc_state`, and `acc_gap_depth` in config/status.
- **FR-007 (Pit-Wall UI & FPV Overlay — `100vh` Zero Scroll)**:
  - FPV overlay draws a crisp teal/cyan `LEAD` bounding box + gap indicator and compact `ACC: FOLLOW` / `ACC: STOP` badge (non-overlapping with `YIELD: PEDESTRIAN` or `LIVE AUTO` banners) + opaque `Speed: 0% (ACC)` HUD card on full stop.
  - Both `FPV Drive` and `Overhead Drive` expose a compact `Lead ACC` toggle (`chkFpvAcc` / `odChkAcc`, default ON) and status pill (`fpvAccPill` / `odAccPill`: `ACC: CRUISE / FOLLOW / STOP / BYPASSED (R) / OFF`), keeping strictly `100vh` zero vertical scroll and zero top-header overlap.
- **FR-008 (Hard File Isolation & Regression Preservation)**: Strictly **`0` diff** vs `origin/main` in `src/vision_core.py`, `src/hardware/*`, `src/realistic_sim.py`, and `src/static/styles.css`. All `197` existing tests remain `100%` green.

### Key Entities

- **`DetectedObject` (`kind="lead_vehicle"`)**: Reuses existing `DetectedObject` with `source` extended to include `"yolo_vehicle"` and `"rear_marker"`, carrying `bbox`, `mask_bottom_xy`, `in_corridor`, and `corridor_depth_norm`.
- **`AccConfig`**: Camera-aware thresholds for `follow_depth_norm`, `stop_depth_norm`, `resume_depth_norm`, `min_follow_speed_scale`, `entry_confirm_ticks`, `stop_hold_s`, and `loss_ramp_s`.
- **`AccDecision`**: Single-tick planner output carrying `state` (`CRUISE | FOLLOW | STOP_AND_GO | BYPASSED_R`), `speed_scale` (`0.0..1.0`), `gap_depth_norm`, `lead_count`, `active_lead`, `detections`, and diagnostic `reason`.

---

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001 (`FPV Drive` Zero-Collision Pass Gate)**: `FPV Drive` (`SIM · FPV ONLY`) completes `lead_vehicle` (`periodic_slowdown` and `stop_and_go`) across `pink`, `white`, and `dark` with **`0` lead-vehicle collisions**, **`0` off-track exits**, and **`0` false Pedestrian AEB stops**.
- **SC-002 (`Overhead Drive` Zero-Collision Pass Gate)**: `Overhead Drive` (`SIM · OH+FPV`, `gear == "D"`) completes `lead_vehicle` with **`0` lead-vehicle collisions**, **`0` off-track exits**, and **`0` false Pedestrian AEB stops**, and reports `BYPASSED_R` in `gear == "R"`.
- **SC-003 (Zero Phantom Activations & Zero Cone False Triggers)**: Full simulated laps on `scenario="clean"` across `pink`, `white`, `dark`, and `Overhead Drive` produce **`0` phantom ACC activations**, and `static_obstacles` produces **`0` false `lead_vehicle` detections**.
- **SC-004 (Safety Priority Preemption)**: Introducing a pedestrian during `FOLLOW` immediately triggers `PedestrianAebGate` (`YIELD_STOP`, `speed == 0.0`).
- **SC-005 (Real-Time CPU Budget)**: Added CPU runtime of `LeadVehicleDetector.detect()` averages **`< 2.5 ms/frame`** on `640×360` (`0 ms` extra ONNX forward pass).
- **SC-006 (Zero Regressions & UI Integrity)**: Full unit test suite passes `100%` (`197` existing + new `A1–A10` tests), protected files stay at **`0` diff**, and both Pit-Wall tabs remain `100vh` with zero vertical scrolling.

---

## Assumptions & Open Questions (Before `/speckit-plan`)

- **Lead-Vehicle Sprite Realism vs. Visual Fallback**: Probing confirmed pretrained `yolo11n-seg-480.onnx` scores `0.02` on the current vector `rc_lead_car.png` sprite. The spec adopts a **2-Layer Hybrid Lead-Vehicle Detector** (Layer 1: free YOLO COCO vehicle classes `{car, truck, bus, motorcycle}` for real physical cars / future fine-tuned weights; Layer 2: paired symmetric red-taillight + centered rear-body visual fallback for the simulated RC lead car and miniature RC cars with red tail markers). *Open question*: Should we keep the current `rc_lead_car.png` with Layer 2 fallback (fast, deterministic), OR also optionally replace `rc_lead_car.png` with a real rear-view RC car photo if one is available?
- **Pit-Wall `100vh` Density Check**: Adding a third safety toggle (`Lead ACC`) alongside `Pedestrian AEB` and `Obstacle Overtake` in the right column of both tabs should stay strictly inside `100vh` without vertical scrolling — in `/speckit-plan` we can keep all 3 safety toggles ultra-compact (e.g., a tight 3-row compact safety strip or compact 2-column pill row) so `1280×720` laptop screens never overflow vertically.
- **Issue Lifecycle**: Issue `#9` remains OPEN after simulator verification until validated on live hardware (two physical RC cars on the mat); Issue `#6` remains OPEN until all scenarios (`#5`, `#7`, `#8`, `#9`) pass end-to-end.
