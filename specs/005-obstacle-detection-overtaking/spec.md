# Feature Specification: Non-Pedestrian Obstacle Detection & Adaptive Obstacle Overtaking

**Feature Branch**: `v2-platform` (Spec directory: `specs/005-obstacle-detection-overtaking`)  
**GitHub Issue**: `#8` (Simulator verification under master testbed Issue `#6`; Issue `#8` stays OPEN until live hardware validation; Issue `#6` stays OPEN until all scenarios pass)  
**Created**: 2026-12-26  
**Status**: Draft  
**Input**: Standalone specification for **Issue #8: Non-Pedestrian Obstacle Detection & Adaptive Obstacle Overtaking (Left or Right)** across both `FPV Drive` (`SIM · FPV ONLY` and Live FPV) and `Overhead Drive` (`SIM · OH+FPV` and Live Overhead, `gear == "D"` only), with strictly zero ground-truth cheating and `0` diff in protected `main` files.

---

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Adaptive Left-or-Right Overtaking in `FPV Drive` (Priority: P1)

An operator runs `FPV Drive` (in `Simulator` on `static_obstacles` across `pink`, `white`, or `dark` track themes, or on the live RC car) with `Obstacle Overtake` enabled. When the vehicle approaches a stationary non-pedestrian obstacle (an orange traffic cone, a colored obstacle block, or a foreign road-surface object) inside the forward driving corridor, the vision detector identifies the obstacle from camera pixels alone, measures free passing clearance on both the left and right sides within the lane borders, selects the side with the wider safe clearance (`PASS LEFT` for right-side obstacles, `PASS RIGHT` for left-side obstacles), steers smoothly around the obstacle at a bounded passing speed without leaving the track, and smoothly re-centers on the dashed lane line once cleared.

**Why this priority**: Passing stationary non-pedestrian road obstacles without colliding or exiting the track is the core deliverable of Issue `#8` and directly proves autonomous obstacle avoidance on the primary `FPV Drive` pipeline without modifying `vision_core`.

**Independent Test**: Run `FPV Drive` (`SIM · FPV ONLY`) on `static_obstacles` across all three track themes (`pink`, `white`, `dark`) and on paired left-side / right-side obstacle layouts; verify `0` obstacle collisions, `0` off-track exits, `0` false Pedestrian AEB stops, and clean return to lane center.

**Acceptance Scenarios**:

1. **Given** `FPV Drive` is running on `static_obstacles` (`pink`, `white`, or `dark`) with `Obstacle Overtake` enabled and an orange cone or obstacle block positioned on the right side of the lane (`right_clearance < left_clearance`), **When** the car approaches the obstacle, **Then** the detector classifies it as a non-pedestrian obstacle (`OBS R`), the planner selects `PASS LEFT`, steers smoothly around the left side of the obstacle, and returns to lane center with `0` collisions and `0` off-track exits.
2. **Given** a non-pedestrian obstacle is positioned on the left side of the lane (`left_clearance < right_clearance`), **When** the car approaches the obstacle, **Then** the detector labels it `OBS L`, the planner selects `PASS RIGHT`, passes cleanly on the right side inside track bounds, and re-centers smoothly with `0` collisions and `0` off-track exits.
3. **Given** a non-pedestrian obstacle blocks the entire width of the corridor (insufficient safe clearance on both left and right sides), **When** the car approaches, **Then** the planner transitions to `BLOCKED` and decelerates safely to a stop rather than colliding or driving off-track.

---

### User Story 2 - Adaptive Overtaking in `Overhead Drive` (`gear == "D"`) with Reverse Bypass (Priority: P1)

An operator runs `Overhead Drive` (`SIM · OH+FPV` on `static_obstacles` or Live Overhead with passive FPV enabled) in Drive (`D`) gear. The same vision-based obstacle detector analyzes the nose-mounted FPV feed, selects the safer passing side (`LEFT` or `RIGHT`), and feeds a smooth, rate-limited lateral offset (`d_target < 0` for left pass, `d_target > 0` for right pass) into the overhead path-following controller. The car passes cleanly inside track boundaries, ramps smoothly back to `d_target = 0` after clearing, keeps solo overhead vehicle tracking undisturbed, and automatically bypasses obstacle overtaking (`OVT: BYPASSED (R)`) when shifted to Reverse (`R`).

**Why this priority**: Issue `#6` requires both simulation pipelines (`SIM · FPV ONLY` and `SIM · OH+FPV`) to pass `static_obstacles` end-to-end with `0` collisions and `0` off-track exits while preserving Issue `#4` reverse-driving safety.

**Independent Test**: Run `Overhead Drive` (`SIM · OH+FPV`, `gear == "D"`) on `static_obstacles` and verify `0` obstacle collisions, `0` off-track exits, `0` false Pedestrian AEB stops, and `OVT: BYPASSED (R)` when shifted to `R`.

**Acceptance Scenarios**:

1. **Given** `Overhead Drive` is running in `gear == "D"` on `static_obstacles` with `Obstacle Overtake` enabled, **When** the nose FPV feed detects an obstacle ahead, **Then** the planner computes a rate-limited lateral offset toward the wider clear side (`d_target < 0` for left, `d_target > 0` for right), passes cleanly inside the track mask with `0` collisions and `0` off-track exits, and smoothly ramps back to `d_target = 0`.
2. **Given** `Overhead Drive` is shifted into Reverse (`gear == "R"`), **When** driving in reverse, **Then** obstacle overtaking is automatically bypassed (`OVT: BYPASSED (R)`), zero lateral offset is injected, and reverse driving remains unaffected.

---

### User Story 3 - Strict Safety Priority Over Pedestrians & Zero Phantom Swerves on Clean Tracks (Priority: P1)

An operator drives on `clean` tracks (no obstacles) or encounters a Playmobil pedestrian during an active overtake maneuver. On empty tracks, multi-frame entry confirmation and road-color filtering ensure `0` phantom swerves across all themes. When a pedestrian enters the corridor at any moment (even mid-overtake), `PedestrianAebGate` strictly preempts obstacle overtaking and halts the vehicle safely, and Playmobil figures are never misclassified as passable obstacles.

**Why this priority**: Safety regressions (swerving on empty curves or attempting to overtake a pedestrian instead of stopping) are unacceptable for autonomous operation.

**Independent Test**: Run full laps on `scenario="clean"` across `pink`, `white`, `dark` (`FPV Drive`) and `Overhead Drive` asserting `0` overtake activations; run a combined pedestrian + obstacle test asserting `PedestrianAebGate` immediately preempts an active overtake and stops the car with `0` pedestrian collisions.

**Acceptance Scenarios**:

1. **Given** `scenario="clean"` on `pink`, `white`, `dark` (`FPV Drive`) or `Overhead Drive`, **When** the car completes full laps around straightaways and tight curves, **Then** the obstacle planner remains strictly in `LANE_KEEP` (`0` phantom swerves, `0` false `BLOCKED` stops).
2. **Given** the vehicle is actively executing `SHIFT_OUT` or `PASS_HOLD` around an obstacle, **When** a Playmobil pedestrian triggers `PedestrianAebGate` (`SLOWING` or `YIELD_STOP`), **Then** `PedestrianAebGate` immediately overrides throttle/steering and halts the vehicle safely (`E-STOP` > `SAFETY_PAUSE` > `Pedestrian AEB` > `Obstacle Overtake` > `Lane Following`).
3. **Given** a Playmobil pedestrian stands inside the forward corridor (e.g., wearing a bright orange shirt), **When** both YOLO pedestrian detection and the obstacle detector inspect the frame, **Then** the region overlapping the active YOLO `person` mask/bbox is strictly excluded from obstacle detection so the pedestrian is never treated as a passable obstacle.

---

### User Story 4 - Cohesive Pit-Wall UI Controls & Diagnostic FPV Overlay (Priority: P2)

An operator monitors and toggles obstacle overtaking directly from the existing Pit-Wall cockpit in both `FPV Drive` and `Overhead Drive` without vertical scrolling or visual clutter. The FPV video displays clear obstacle boxes, side labels, and overtake state badges without colliding with the AEB banner or `vision_core` HUD.

**Why this priority**: Clear live visibility into detected obstacles, measured side clearances, and chosen passing direction is essential for tuning and live hardware debugging.

**Independent Test**: Open both `FPV Drive` and `Overhead Drive` tabs in a `1280×720`+ browser window; toggle `Obstacle Overtake` on/off; inspect the status pill (`OVT: CLEAR / LEFT / RIGHT / RETURN / BLOCKED / BYPASSED (R)`) and FPV overlay annotations (`OBS R` / `OBS L` / `OBS C`, `PASS LEFT` / `PASS RIGHT` / `RETURN` / `BLOCKED`) with zero vertical scrollbar and zero header/HUD overlap.

**Acceptance Scenarios**:

1. **Given** either `FPV Drive` or `Overhead Drive` is active, **When** the operator toggles `Obstacle Overtake` OFF, **Then** the planner resets to `LANE_KEEP`, stops injecting steering/lateral offsets, and displays `OVT: OFF` in the status pill.
2. **Given** an obstacle is detected and overtaken in `FPV Drive` or `Overhead Drive`, **When** viewing the annotated FPV stream, **Then** an amber/cyan `OBS` bounding box with lateral tag (`OBS R`, `OBS L`, or `OBS C`) and compact overtake badge (`PASS LEFT` / `PASS RIGHT` / `RETURN` / `BLOCKED`) appear cleanly without overlapping the `YIELD: PEDESTRIAN` banner or the bottom-center `Wheel / Speed` HUD.

---

### Edge Cases

- **Brightly colored Playmobil clothing (e.g., orange `#1` shirt on `ped_child_2`)**: Must NEVER trigger a false obstacle detection because active YOLO `person` mask/bbox regions (slightly padded) are masked out before obstacle blob extraction.
- **Tight curve perspective distortion**: On sharp hairpins, road borders curve across the upper corridor; obstacle detection must stay within the calibrated forward road corridor and require multi-frame entry confirmation (`>= 2` distinct ticks) so curb corners or room background objects never trigger phantom swerves.
- **Centered obstacle tie-breaking & hysteresis**: If an obstacle is near center (`|left_clearance - right_clearance| < margin`), the planner defaults to **LEFT** (`pass_side = "left"`), and once committed to `SHIFT_OUT` / `PASS_HOLD`, it locks `pass_side` with hysteresis so the car never oscillates left-right mid-pass.
- **Obstacle disappears below the camera blind spot mid-pass**: Because the nose camera loses sight of the cone/block as the car pulls alongside it, `PASS_HOLD` must hold the passing lateral offset for a bounded clearance duration/distance (`sim_time_s` / monotonic clock) before transitioning to `RETURN_CENTER`, ensuring the rear axle clears the obstacle before re-centering.
- **Consecutive obstacles on alternating sides**: After clearing a right-side cone (`PASS LEFT -> RETURN_CENTER`), approaching a left-side block must cleanly re-evaluate clearance and choose `PASS RIGHT` without stale side lock.
- **Track theme variation (`pink`, `white`, `dark`, overhead white-black mat)**: Thresholds must distinguish high-chroma cones/blocks and foreign road-surface anomalies from pastel pink mat, white paper, dark charcoal asphalt, and black/white lane dashes alike.

---

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001 (Zero Ground-Truth Cheating — NON-NEGOTIABLE)**: All obstacle detection, clearance measurement, and overtaking planning MUST operate strictly from real/simulated FPV camera pixels (and in `Overhead Drive`, the calibrated overhead pose/centerline already emitted by `OverheadWorldState`). Neither the obstacle detector nor the overtake planner may read `ScenarioTickMetrics`, `FpvProjectionTruth`, or any simulator ground-truth entity list.
- **FR-002 (2-Layer Hybrid Vision Obstacle Detector)**: The system MUST provide a real-time CPU-only 2-layer hybrid obstacle detector (`src/perception/obstacle_detector.py`, `< 3.0 ms/frame` average added CPU time on `640×360`, zero new third-party dependencies, drop-in compatible with a future fine-tuned `.onnx` model) combining:
  - **Layer 1 — Free YOLO-Seg Non-Person Detections (`0 ms` extra ONNX cost):** Reuse the existing `yolo11n-seg-480.onnx` forward pass already running for pedestrians to retain non-person COCO obstacle classes inside the forward corridor (e.g., `bottle`, `cup`, `backpack`, `handbag`, `suitcase`, `book`, `sports ball`, `vase`, `potted plant`, `chair`, `fire hydrant`, `stop sign`), while **strictly excluding `person`** (owned by `PedestrianAebGate`) and **separating vehicle classes (`car`, `truck`, `bus`, `motorcycle`)** for upcoming Issue `#9` (lead-vehicle following).
  - **Layer 2 — Color-Agnostic `CIE Lab` Road-Anomaly Detector (`< 3.0 ms/frame`):** Dynamically sample the clean road surface inside the lower/mid corridor per frame (robust median `L, a, b`) and compute perceptual Lab color distance (`ΔE`) + compact contour geometry inside the calibrated road trapezoid, strictly masking out active YOLO `person` masks (padded) and suppressing lane dashes / road borders (thin black/white centerline strokes & edge strips). Detects cones, blocks, and arbitrary foreign objects of any color across `pink`, `white`, `dark`, and the `Overhead` white-black mat without hardcoded orange/yellow saturation rules.
  - **Fusion & Deduplication:** Merge and deduplicate Layer 1 and Layer 2 detections via IoU into the shared `DetectedObject(kind="obstacle", ...)` contract carrying `left_clearance_frac`, `right_clearance_frac`, `lateral_zone`, and `source` (`"yolo_obj" | "road_anomaly"`).
- **FR-003 (Strict Pedestrian Exclusion)**: Before extracting obstacle candidates, the detector MUST mask out all pixels overlapping active YOLO `person` segmentation masks/bounding boxes (with a small safety padding) so Playmobil pedestrians are never classified as passable obstacles and remain exclusively owned by `PedestrianAebGate`.
- **FR-004 (Shared `DetectedObject` Contract & Dual-Side Clearance)**: Each detected obstacle MUST populate `DetectedObject(kind="obstacle", ...)` with bounding box, ground-contact `mask_bottom_xy` (`feet_xy`), normalized corridor depth, lateral lane position (`left` / `center` / `right`), and measured free passing clearance fractions on both sides (`left_clearance_frac`, `right_clearance_frac` relative to the corridor left/right edges at `feet_y`).
- **FR-005 (Strict Safety Priority Hierarchy)**: Command arbitration across both driving pipelines MUST enforce the strict priority order: `E-STOP` > `SAFETY_PAUSE` > `Pedestrian AEB (YIELD_STOP / SLOWING)` > `Adaptive Obstacle Overtaking` > `Base Lane Following`. Any active `PedestrianAebGate` stop or slowdown immediately preempts overtaking.
- **FR-006 (Adaptive Left-or-Right Overtaking Planner FSM)**: The system MUST provide a deterministic, sim-time-aware planner (`src/planning/overtake_planner.py`) implementing `LANE_KEEP -> SHIFT_OUT -> PASS_HOLD -> RETURN_CENTER` (plus `BLOCKED` and `BYPASSED_R`) with explicit `pass_side: "left" | "right" | None`:
  - Selects `LEFT` when `left_clearance_frac > right_clearance_frac`, `RIGHT` when `right_clearance_frac > left_clearance_frac`, and defaults to `LEFT` on near-equal ties if safe.
  - Enters `BLOCKED` (safe deceleration to `0%` throttle) when neither side meets the minimum safe passing clearance threshold.
  - Uses explicit `now_s` timestamps (sim clock in simulator, monotonic clock in live), multi-frame entry confirmation (`>= 2` ticks) to eliminate phantom swerves, and side-selection hysteresis to prevent mid-pass oscillation.
- **FR-007 (`FPV Drive` External Integration — Zero Diff in `vision_core.py`)**: In `FPV Drive` (`SIM · FPV ONLY` and Live Auto), the overtake planner MUST run externally after `vision_core.process_frame()` and before `PedestrianAebGate` and drive output, applying a bounded steering bias toward the selected `pass_side` and a safe passing speed cap during `SHIFT_OUT`/`PASS_HOLD`, then smoothly releasing control back to `vision_core` during `RETURN_CENTER`.
- **FR-008 (`Overhead Drive` Lateral-Offset Integration & Reverse Bypass)**: In `Overhead Drive` (`SIM · OH+FPV` and Live Overhead, `gear == "D"` only), the overtake planner MUST translate the chosen `pass_side` into a smooth, rate-limited lateral offset (`d_target < 0` for left pass, `d_target > 0` for right pass) applied to the Pure Pursuit lookahead target point, smoothly ramping back to `d_target = 0` after clearing, while leaving solo FG-only overhead tracking undisturbed. In `gear == "R"`, overtaking MUST be bypassed (`BYPASSED_R`) with zero lateral offset.
- **FR-009 (Pit-Wall UI & FPV Overlay)**:
  - FPV overlay MUST draw amber/cyan `OBS` bounding boxes with lateral tag (`OBS R` / `OBS L` / `OBS C`) and compact overtake status badge (`PASS LEFT` / `PASS RIGHT` / `RETURN` / `BLOCKED`) without overlapping the AEB banner (`y=34..62`) or bottom-center `vision_core` HUD (`y>=288`).
  - Both `FPV Drive` and `Overhead Drive` tabs MUST expose a compact `Obstacle Overtake` toggle (default ON) and status pill (`OVT: CLEAR / LEFT / RIGHT / RETURN / BLOCKED / BYPASSED (R) / OFF`), strictly preserving the `100vh` zero-vertical-scroll Pit-Wall layout and zero top-header overlap.
- **FR-010 (Hard File Isolation & Regression Preservation)**: Strictly **`0` diff** vs `origin/main` in `src/vision_core.py`, `src/hardware/*`, `src/realistic_sim.py`, and `src/static/styles.css`. Minimal `# [V2 HOOK]` lines only in `src/app.py` and `src/static/index.html`. All `186` existing tests must remain 100% green.
- **FR-011 (Dual-Side Validation Coverage)**: Automated tests (and `static_obstacles` / paired scenario layouts) MUST validate passing obstacles on **both** sides — right-side obstacles passed cleanly on the LEFT and left-side obstacles passed cleanly on the RIGHT — as well as the `BLOCKED` fallback when both sides are obstructed.

### Key Entities

- **`DetectedObject` (`kind="obstacle"`)**: Extended perception output carrying `bbox`, `mask_bottom_xy`, `in_corridor`, `corridor_depth_norm`, `lateral_zone` (`"left" | "center" | "right"`), `left_clearance_frac`, and `right_clearance_frac`.
- **`OvertakeConfig`**: Tunable thresholds for corridor entry depth, minimum safe side clearance, entry confirmation ticks, hold/return durations, FPV steering bias & speed cap, and Overhead lateral offset magnitude & ramp rate.
- **`OvertakeDecision`**: Single-tick planner output carrying `state` (`LANE_KEEP | SHIFT_OUT | PASS_HOLD | RETURN_CENTER | BLOCKED | BYPASSED_R`), `pass_side` (`"left" | "right" | None`), `fpv_steer_bias`, `speed_cap_scale`, `overhead_lateral_offset_px`, `obstacle_count`, `active_obstacle`, and diagnostic `reason`.

---

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001 (`FPV Drive` Zero-Collision Pass Gate)**: `FPV Drive` (`SIM · FPV ONLY`) completes `static_obstacles` across all three themes (`pink`, `white`, `dark`) with **`0` obstacle collisions**, **`0` off-track exits**, and **`0` false Pedestrian AEB stops**.
- **SC-002 (`Overhead Drive` Zero-Collision Pass Gate)**: `Overhead Drive` (`SIM · OH+FPV`, `gear == "D"`) completes `static_obstacles` with **`0` obstacle collisions**, **`0` off-track exits**, and **`0` false Pedestrian AEB stops**, and cleanly reports `BYPASSED_R` in `gear == "R"`.
- **SC-003 (Adaptive Dual-Side & Blocked Verification)**: Automated tests verify right-side obstacles trigger `PASS LEFT` (`0` collisions), left-side obstacles trigger `PASS RIGHT` (`0` collisions), and full-width obstructions trigger `BLOCKED` (full stop, `0` collisions).
- **SC-004 (Zero Phantom Swerves)**: Full simulated laps on `scenario="clean"` across `pink`, `white`, `dark` (`FPV Drive`) and `Overhead Drive` produce **`0` phantom overtake activations**.
- **SC-005 (Safety Priority Preemption)**: Introducing a pedestrian during an active overtake (`SHIFT_OUT` / `PASS_HOLD`) immediately triggers `PedestrianAebGate` override (`speed == 0.0`, `0` pedestrian collisions).
- **SC-006 (Real-Time CPU Budget)**: Average CPU runtime of `ObstacleDetector.detect()` on `640×360` frames is **`< 3.0 ms/frame`**.
- **SC-007 (Zero Regressions & UI Integrity)**: Full unit test suite passes `100%` (`186` existing tests + new obstacle/overtake tests), protected files remain at **`0` diff**, and both Pit-Wall tabs remain `100vh` with zero vertical scrolling.

---

## Assumptions

- **Single-Lane Bidirectional Clearance**: The physical mat and simulated tracks are single-lane roads with dashed centerlines where stationary cones/blocks occupy roughly 15%–25% of lane width on one side, leaving ~55%–70% free in-lane width on the opposite side for safe passing without crossing the outer road borders.
- **Confirmed `static_obstacles` Preset Layout**: `static_obstacles` in `src/sim_scenarios/presets.py` alternates **2 right-side + 2 left-side obstacles** (with realistic in-lane passing clearance on the opposite side for each) so BOTH `PASS LEFT` and `PASS RIGHT` are visibly demonstrated on every lap in both simulators.
- **Live Hardware Validation Scope**: Simulator verification (`FPV Drive` + `Overhead Drive`) completes the simulation milestone of Issue `#8`; Issue `#8` remains OPEN until live physical RC car + mat testing confirms real-world cone/block detection and passing clearance.
- **No Multi-Car Overhead Raw Injection Yet**: In `SIM · OVERHEAD + FPV`, `inject_overhead_raw` remains `False` by default so solo FG-only overhead tracking is unaffected; obstacle perception operates strictly from the nose-mounted FPV stream (matching real hardware where the overhead camera tracks the ego car and the nose FPV camera sees road-level obstacles ahead).
