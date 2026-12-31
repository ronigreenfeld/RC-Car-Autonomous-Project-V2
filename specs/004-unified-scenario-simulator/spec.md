# Feature Specification: Incremental Unified Scenario Simulator (FPV-Only & Overhead+FPV)

**Feature Branch**: `v2-platform` (Spec Directory: `specs/004-unified-scenario-simulator`)  
**GitHub Issue**: `#6`  
**Created**: 2026-12-26  
**Status**: Draft  
**Input**: Incremental Unified Scenario Simulator bridging both `SIM · FPV ONLY` (Live Control / FPV Drive Simulator) and `SIM · OVERHEAD + FPV` (Overhead Drive Simulator) as the shared simulation testbed for upcoming Issues #5 (Playmobil Pedestrian AEB), #7 (Reverse Parking), #8 (Left-Side Overtaking), and #9 (Lead-Vehicle Following).

> **Post-Implementation Scope Update (2026-12-28):** In the final V2 build: (1) `lead_vehicle` / `Lead ACC` is scoped exclusively to **`FPV Drive`** (`SIM · FPV ONLY` and Live FPV) and removed from `Overhead Drive`; (2) Autonomous Reverse Parking (`#7` / `007`) was deferred as `not planned`, so `parking_bay` remains a **static marked roadside stall preset for simulator geometry & heading-alignment visualization only** (no autonomous parking controller); (3) zero-diff verification compares against the V1 upstream baseline (`v1/main`).

---

## Read-Only Architecture Audit Summary (Existing Simulators)

1. **FPV-Only Simulator (`src/realistic_sim.py` — Protected, Strictly `0` Diff):**
   - Models a physical-scale C-track (`1400×1400 px` at `500 px/m`, `lane_width_m = 0.172 m`, `road_width_px = 86 px`, 3 themes: `pink_realistic`, `white_realistic`, `dark_realistic`, `CW`/`CCW`).
   - Uses exact live-camera IPM homography (`_ground_to_fpv_homography`) projecting ground-plane points onto a `640×360` FPV frame with horizon at `y = 202 px` (`0.56 * H`), yaw-scrolling panorama above horizon, optional lighting/glare/faults, and a downscaled top-down minimap (`render_global_map`).
   - Consumed directly by `src/app.py` inside the Simulator loop against `VisionConfig.for_live_camera()`.

2. **Overhead + FPV Simulator (`src/overhead_drive/sim_env.py` + `src/overhead_drive/closed_loop_sim.py`):**
   - Uses a `2000×2000 px` tight-hairpin white-black lab mat (`500 px/m`, `road_width_px = 155 px`, `~0.31 m` lane width), isotropically scaled (`1:1` letterbox, `>= 14%` padding) into a `640×360` top-down overhead canvas fed through the **real `OverheadVisionLayer`** (Solo FG tracking, zero ground-truth shortcuts).
   - Simultaneously renders a nose-mounted `640×360` FPV PiP via `TrackEnvironment.render_fpv(x, y, theta)` (`d_near = 0.14 m`, `d_far = 2.40 m`, `w_near = 0.55 m`, `w_far = 1.85 m`, horizon at `y = 115 px`).

3. **Unifying Bridge (Track-Agnostic Frenet Coordinates `(s, d)`):**
   - Although the two simulators differ in map dimensions (`1400×1400` vs `2000×2000`), lane widths (`86 px` vs `155 px`), and FPV camera intrinsics/horizons, both expose a closed-loop `centerline_px`, `road_width_px`, `px_per_meter`, ego pose `(x, y, theta)`, and ground-to-FPV perspective geometry.
   - Expressing every scenario entity in normalized Frenet coordinates `(s ∈ [0, 1), d ∈ lane-width units)` allows a single decoupled scenario engine (`src/sim_scenarios/`) to place, animate, evaluate ground-truth metrics, and render synchronized views on **both** simulators without duplicating scenario logic or modifying `src/realistic_sim.py`.

---

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Zero-Regression Dual-Pipeline Baseline & Clear Mode Labeling (Priority: P1)

As an engineer testing autonomous RC features, I want both simulators to clearly distinguish whether I am running **`SIM · FPV ONLY`** (inside `FPV Drive` -> Simulator) or **`SIM · OVERHEAD + FPV`** (inside `Overhead Drive` -> Simulator), with the default scenario set to **`clean`** so all existing driving benchmarks and 162 tests behave identically with zero regressions.

**Why this priority**: Preserves Constitution Principles I and IV (`0` diff in `src/realistic_sim.py`, `src/vision_core.py`, `src/hardware/*`) and eliminates any confusion between FPV-only perception/control and overhead+FPV perception/control.

**Independent Test**: Launch both `FPV Drive` (Simulator) and `Overhead Drive` (Simulator) with default `scenario="clean"`, verify their pipeline badges (`SIM · FPV ONLY` vs `SIM · OVERHEAD + FPV`), confirm zero scenario entities are rendered, and verify all 162 existing regression tests pass unchanged.

**Acceptance Scenarios**:

1. **Given** `FPV Drive` is in `Simulator` mode with default `clean` scenario, **When** a run starts, **Then** the UI displays the `SIM · FPV ONLY` pipeline indicator, `src/realistic_sim.py` produces bit-identical baseline driving behavior, and zero extra entities appear.
2. **Given** `Overhead Drive` is in `Simulator` mode with default `clean` scenario, **When** a run starts in `D` or `R`, **Then** the UI displays `SIM · OVERHEAD + FPV`, solo-car FG tracking and closed-loop lap benchmarks (`D4` forward `>= 4.0 LPM`, `D33/D34` reverse `>= 2.5 LPM`, `0` off-track exits) remain 100% unchanged.
3. **Given** either tab is switched to `Live` or `Video` mode, **When** the console updates, **Then** all scenario simulator controls and scenario ground-truth pills are completely hidden.

---

### User Story 2 - Realistic FPV-Only Entity Rendering & Ground-Truth BBoxes (`SIM · FPV ONLY`) (Priority: P1)

As a perception developer building Issue #5 (Playmobil pedestrian AEB) and future FPV-only obstacle/lead-vehicle detectors (#8, #9), I want `SIM · FPV ONLY` to project Playmobil pedestrians, orange traffic cones, obstacle blocks, a moving lead vehicle, and a roadside parking bay realistically into the `640×360` FPV camera view with accurate per-frame FPV bounding-box ground truth.

**Why this priority**: Enables immediate end-to-end development and quantitative benchmarking (precision, recall, distance error) of `yolo11n-seg` pedestrian detection and FPV-only obstacle/lead-car detection before touching live hardware.

**Independent Test**: Run `SIM · FPV ONLY` on each preset (`pedestrian_crossing`, `static_obstacles`, `lead_vehicle`, `parking_bay`, `mixed_traffic`), verify that entities project into the FPV frame with proper perspective scaling (`1/z`), ground-contact shadows, and back-to-front Z-ordering, and confirm per-frame FPV ground-truth bboxes align with the rendered sprite pixels.

**Acceptance Scenarios**:

1. **Given** `pedestrian_crossing` is active in `SIM · FPV ONLY`, **When** the ego car approaches within the trigger distance, **Then** a cropped real-photo Playmobil pedestrian steps from the roadside into the active lane, pauses briefly, and completes crossing, with realistic scale growth as distance decreases.
2. **Given** `static_obstacles` is active in `SIM · FPV ONLY`, **When** the ego car drives toward placed orange cones and obstacle blocks, **Then** the real-photo cone and block sprites render on the road surface at the configured `(s, d)` offsets (leaving realistic left-side passing clearance where configured) with accurate `fpv_bbox`, `feet_xy`, and `distance_px` ground truth.
3. **Given** `lead_vehicle` is active in `SIM · FPV ONLY`, **When** the lead RC car drives ahead on the centerline (steady slow cruise, periodic slowdown, or stop-and-go), **Then** a crisp rear-view RC car renders ahead in FPV with accurate gap telemetry (`lead_vehicle_gap_px`).
4. **Given** two or more entities overlap along the camera line of sight, **When** the FPV frame is rendered, **Then** nearer entities cleanly occlude farther entities (back-to-front Z-buffer sorting).

---

### User Story 3 - Synchronized Dual-View Rendering (`SIM · OVERHEAD + FPV`) (Priority: P2)

As an engineer testing overhead-guided driving (`D`/`R`), reverse parking (`#7`), and multi-camera fusion, I want `SIM · OVERHEAD + FPV` to render the exact same synchronized scenario world onto both the top-down overhead canvas and the nose-mounted FPV PiP simultaneously, without breaking solo ego-car tracking.

**Why this priority**: Guarantees that overhead planning (parking bay alignment, overtaking clearance, pedestrian position) and FPV perception observe the exact same world coordinates at every tick.

**Independent Test**: Step `ClosedLoopOverheadSim` with `pedestrian_crossing`, `static_obstacles`, `lead_vehicle`, and `parking_bay`, confirm each entity appears at matching world coordinates in both top-down and FPV PiP views, and verify that in `clean` mode (and on-screen overlay rendering) ego-car tracking remains rock-solid.

**Acceptance Scenarios**:

1. **Given** `parking_bay` is active in `SIM · OVERHEAD + FPV`, **When** the simulator renders a frame, **Then** a painted rectangular roadside parking stall aligned with a straight segment appears at the exact same physical location on both the overhead view and the FPV PiP, and ground truth reports `in_parking_bay` and `parking_heading_err_deg`.
2. **Given** `mixed_traffic` is active in `SIM · OVERHEAD + FPV`, **When** the ego car moves along the track, **Then** pedestrians, cones/blocks, and the lead vehicle move/stay synchronized between the overhead view and the FPV PiP at the exact same simulation timestamp.

---

### User Story 4 - Deterministic Collision, Distance & Parking Ground-Truth Telemetry & Export (Priority: P2)

As a QA and algorithm engineer, I want deterministic per-tick world ground truth (nearest pedestrian distance, nearest obstacle distance, lead-vehicle gap, typed collision counts, parking-bay containment/heading error) and per-frame FPV projection ground truth exposed in status APIs and backward-compatible run exports.

**Why this priority**: Allows automated unit/integration tests for Issues #5, #7, #8, and #9 to assert quantitative safety outcomes (e.g., "0 pedestrian collisions", "stopped >= X cm ahead", "parked within Y degrees") without brittle image heuristics.

**Independent Test**: Drive a simulated ego car directly through a stationary pedestrian, an obstacle cone, and into a parking bay; verify collision counters increment once per distinct contact event (debounced), distances shrink monotonically toward zero, parking metrics flip to `in_parking_bay=True`, and exported summaries include the new fields without shifting existing CSV column positions.

**Acceptance Scenarios**:

1. **Given** a scenario with a pedestrian, cone, and lead vehicle, **When** the ego car contacts each entity, **Then** `collision_count` increments with typed contact breakdown (`pedestrian`, `obstacle`, `lead_vehicle`) without double-counting consecutive frames of the same contact.
2. **Given** a recorded simulator run finishes, **When** `summary.json` / `summary.csv` / `telemetry.csv` are exported, **Then** all existing columns remain in their exact prior order and new scenario summary fields (`sim_pipeline`, `scenario_id`, `collision_count`, etc.) are appended backward-compatibly.

---

### User Story 5 - Cohesive Pit-Wall UI Scenario Selector & Compact Ground-Truth Pill (Priority: P3)

As a user operating the Pit-Wall dashboard, I want a compact, professional Scenario selector and ground-truth status pill visible **only in Simulator mode** in both `FPV Drive` and `Overhead Drive`, preserving the `100vh` zero-vertical-scroll layout.

**Why this priority**: Provides immediate 1-click visual testing of all scenarios without cluttering `Live Car` or `Video` modes or breaking the Pit-Wall layout.

**Independent Test**: Open both `FPV Drive` and `Overhead Drive` at `1280×720` / `1366×768`, switch between `Simulator` and `Live`, verify scenario controls appear only in `Simulator`, verify switching scenarios while `IDLE`/`E_STOP` resets cleanly, and confirm `document.documentElement.scrollHeight <= window.innerHeight`.

**Acceptance Scenarios**:

1. **Given** `FPV Drive` -> `Simulator` is active, **When** I pick `Pedestrian Crossing` from the Scenario selector and press `START`, **Then** the scenario loads immediately, the header pill reflects `SIM · FPV ONLY`, and the compact scenario pill shows live collision/distance feedback.
2. **Given** `Overhead Drive` -> `Simulator` is active and `DRIVING`, **When** I attempt to change the scenario mid-drive, **Then** the change is rejected cleanly (or requires `IDLE`/`E_STOP`) so active telemetry is never corrupted mid-lap.

---

### Edge Cases

- **Missing cropped sprite assets**: If any PNG under `src/sim_scenarios/assets/` is missing or unreadable, the renderer MUST fall back cleanly to crisp procedural vector sprites (Playmobil silhouette, orange traffic cone, obstacle block, rear-view RC car) without crashing.
- **Behind-camera or extreme-close entities**: Entities behind the camera (`z <= z_near`) or outside the horizontal frustum MUST be clipped cleanly without divide-by-zero, inverted projection, or oversized `cv2.resize` memory spikes.
- **Track direction (`CW` vs `CCW`)**: Frenet progress `s` and lateral offset `d` (positive = right of travel, negative = left of travel) MUST automatically follow the host simulator's active driving direction (`CW` or `CCW`) so left-side passing clearance and roadside parking bays stay geometrically consistent.
- **Overhead Solo FG-only tracker interference**: In `SIM · OVERHEAD + FPV`, rendering scenario entities onto the overhead display/overlay frame MUST NOT cause `OverheadVisionLayer`'s Solo FG-only tracker to jump off the ego car onto a cone, pedestrian, or lead car (scenario footprints on raw overhead vs overlay must be cleanly controlled — see Open Design Questions).
- **Backward compatibility of `clean` preset**: When `scenario == "clean"`, the scenario engine performs zero sprite blending and zero frame mutation, preserving exact frame budgets and all 162 existing tests.

---

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001 (Dual-Pipeline Separation & Labeling)**: System MUST explicitly track and expose `sim_pipeline` as `"fpv_only"` (for `FPV Drive` Simulator wrapping `src/realistic_sim.py`) or `"overhead_fpv"` (for `Overhead Drive` Simulator inside `ClosedLoopOverheadSim`), and display corresponding UI indicators (`SIM · FPV ONLY` vs `SIM · OVERHEAD + FPV`).
- **FR-002 (Zero Diff in Protected Files)**: System MUST NOT modify `src/realistic_sim.py`, `src/vision_core.py`, `src/hardware/*`, or `src/static/styles.css`. Integration with `src/realistic_sim.py` MUST be strictly external (wrapper/compositor pattern).
- **FR-003 (Track-Agnostic Frenet Scenario Engine)**: System MUST provide a self-contained `src/sim_scenarios/` package representing all scenario entities in Frenet coordinates `(s, d)` (normalized arc-length `s ∈ [0, 1)`, lateral offset `d` in lane-width units) resolved dynamically against any host simulator's centerline and lane width.
- **FR-004 (Four Core Entity Types)**: The scenario engine MUST support:
  1. **Pedestrian (`#5`)**: Playmobil adult/child figure supporting stationary or proximity-triggered crossing (steps into lane when ego is within trigger distance, pauses, and finishes crossing).
  2. **Static Obstacles (`#8` & `#5` negative test)**: Orange traffic cones and obstacle blocks placed at configurable `(s, d)` offsets (supporting right-lane placement with left-side passing clearance).
  3. **Lead Vehicle (`#8` & `#9`)**: Autonomous second RC car moving along the centerline with configurable speed profile (`steady_slow`, `periodic_slowdown`, `stop_and_go`) and physical bounding footprint.
  4. **Marked Reverse Parking Bay (`#7`)**: Rectangular roadside parking stall aligned with a straight segment, rendered with painted bay markings on both overhead and FPV views, plus containment and heading-alignment evaluation.
- **FR-005 (Six Built-In Scenario Presets)**: System MUST provide deterministic presets: `clean` (default, zero entities), `pedestrian_crossing`, `static_obstacles`, `lead_vehicle`, `parking_bay`, and `mixed_traffic`.
- **FR-006 (Realistic FPV Perspective Projection & Assets)**: System MUST perspective-project visible entities into the `640×360` FPV frame using true relative bearing, `1/z` scaling, ground-contact projection with subtle contact shadow, and back-to-front Z-buffer sorting, using lightweight transparent PNG sprites cropped from `%USERPROFILE%\Desktop\playmobil_test\` (adult Playmobil, child Playmobil, orange cone, obstacle block) plus a crisp rear-view RC car asset under `src/sim_scenarios/assets/`, with procedural vector fallbacks.
- **FR-007 (Synchronized Top-Down Overhead Rendering)**: In `SIM · OVERHEAD + FPV`, the system MUST render synchronized top-down footprints of all active scenario entities matching their exact world coordinates in the FPV PiP.
- **FR-008 (World & FPV Projection Ground Truth)**: Every simulation tick MUST compute deterministic world ground truth (`sim_pipeline`, `scenario_id`, `nearest_pedestrian_dist_px`, `nearest_obstacle_dist_px`, `lead_vehicle_gap_px`, `collision_count`, typed collision breakdown, `in_parking_bay`, `parking_heading_err_deg`) AND per-frame FPV projection ground truth (list of visible entities with `id`, `kind`, `fpv_bbox`, `feet_xy`, `distance_px`).
- **FR-009 (Backward-Compatible APIs & Exports)**: Both `FPV Drive` and `Overhead Drive` status/config APIs MUST support reading and setting `scenario` (only while stopped/`IDLE`/`E_STOP`, or cleanly resetting the simulator), exposing live scenario ground truth, and appending scenario fields backward-compatibly to run summaries/telemetry without altering existing CSV column positions.
- **FR-010 (Simulator-Only Pit-Wall UI Integration)**: Both `FPV Drive` and `Overhead Drive` MUST display a compact Scenario dropdown and compact Ground-Truth status pill **strictly when Simulator mode is active** (hidden in Live/Video modes), matching the GT7/F1 Pit-Wall theme and maintaining `100vh` with zero vertical scrolling.
- **FR-011 (CPU-Only Performance Budget)**: Scenario stepping and sprite compositing MUST run on standard CPU without GPU dependencies and add `< 3 ms` per frame on average at `640×360` so both simulators stay real-time (`>= 22–25 FPS`).

### Key Entities

- **`TrackAdapter`**: Lightweight read-only geometry adapter exposing a host simulator's centerline polyline, arc-length table, `road_width_px`, `px_per_meter`, and ground-to-FPV projection parameters (`RealisticSimAdapter` and `OverheadSimAdapter`).
- **`ScenarioEntity`**: Unified world object with `id`, `kind` (`"pedestrian" | "obstacle" | "lead_vehicle" | "parking_bay"`), `subtype` (`"playmobil_adult" | "playmobil_child" | "cone" | "block" | "rc_car" | "bay"`), Frenet state `(s, d)`, physical dimensions (`width_m`, `height_m`, `length_m`), and behavior state machine (e.g., crossing phase, lead-car speed profile).
- **`FpvProjectionTruth`**: Per-frame ground-truth record for one entity visible in FPV (`id`, `kind`, `subtype`, `fpv_bbox: [x1, y1, x2, y2]`, `feet_xy: [x, y]`, `distance_m`, `distance_px`).
- **`ScenarioTickMetrics`**: Per-tick aggregated world + FPV ground truth (`sim_pipeline`, `scenario_id`, distances, debounced `collision_count` by kind, parking-bay status, and `fpv_visible: list[FpvProjectionTruth]`).

---

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001 (Zero Regressions)**: `python -m unittest discover -s tests -v` passes 100% of all 162 existing tests plus all new scenario simulator tests, with `git diff origin/main -- src/vision_core.py src/hardware src/realistic_sim.py src/static/styles.css` strictly empty (`0` diff).
- **SC-002 (FPV Projection & Ground-Truth Accuracy)**: For every entity type (pedestrian, cone, block, lead vehicle), projected FPV sprite pixels match reported `fpv_bbox` and `feet_xy` within `<= 2 px`, scale monotonically inversely with distance (`1/z`), and maintain correct back-to-front Z-occlusion order.
- **SC-003 (Neural & Classical Perception Readiness)**: Simulated FPV frames from `pedestrian_crossing` and `static_obstacles` maintain realistic ground-contact edges and authentic prop colors/proportions suitable for `yolo11n-seg` pedestrian detection and FPV-only obstacle detection.
- **SC-004 (Dual-View Synchronization)**: In `SIM · OVERHEAD + FPV`, entity world positions rendered in the overhead view and the nose-mounted FPV PiP match the same simulation state to `0` frame skew at every tick.
- **SC-005 (Real-Time CPU Budget)**: Average added CPU overhead of scenario stepping + FPV compositing on `640×360` frames is `< 3.0 ms/frame` on standard CPU.
- **SC-006 (Ergonomic Pit-Wall UI)**: Both `FPV Drive` and `Overhead Drive` remain strictly `100vh` with zero vertical scrollbars in `Simulator`, `Live`, and `Video` modes, and scenario controls are completely invisible outside `Simulator` mode.

---

## Assumptions & Open Design Decisions (For Review Before `/speckit-plan`)

1. **Overhead Raw Frame vs. Display Overlay for Scenario Entities in `SIM · OVERHEAD + FPV`**:
   - In `ClosedLoopOverheadSim`, `OverheadVisionLayer` currently runs `fg_only_single_car=True` (background subtraction assuming a single moving foreground blob = ego car). If moving pedestrians or a lead vehicle are drawn into the **raw** overhead camera frame before `OverheadVisionLayer`, the existing solo FG tracker would see multiple foreground blobs and could momentarily confuse the lead car with the ego car until multi-object tracking is added in Issues #8/#9.
   - **Recommended default for Issue #6**: Draw scenario entities onto the **FPV PiP frame** (so FPV perception sees them 100% realistically) AND onto the **overhead display/diagnostic overlay frame** (so the operator sees full synchronized dual-view motion), while keeping an explicit toggle (`inject_overhead_raw=False` by default for solo-tracker safety, settable to `True` when Issues #8/#9 add multi-car overhead tracking).
2. **Sprite Asset Extraction**:
   - Transparent PNG sprites for adult Playmobil, child Playmobil, orange cone, and obstacle block will be extracted once from `%USERPROFILE%\Desktop\playmobil_test\` (resized cleanly to compact `~128–192 px` tall PNGs totaling `< 250 KB`) and committed under `src/sim_scenarios/assets/`.
3. **Scoped Spec Boundary & Issue Lifecycle (Waves 1–3 Complete; Standalone Specs for Upcoming Capabilities):**
   - **Waves 1–2 (Completed — Local Checkpoint `e486dfb`, Issue `#6` Foundation):** Established the unified dual-pipeline scenario simulator (`SIM · FPV ONLY` and `SIM · OVERHEAD + FPV`), `src/sim_scenarios/` Frenet engine, 6 built-in presets, real-photo RGBA sprites, homography ground-width FPV projection, Pit-Wall UI controls, and `S1–S11` benchmarks.
   - **Wave 3 (Completed & Sim-Verified — Issue `#5` Sim Phase + Issue `#6` Pedestrian Scenario):**
     - **FR-012 (Zero Ground-Truth Cheating — NON-NEGOTIABLE):** Every perception and planning module MUST operate strictly from simulated/real camera pixels (`yolo11n-seg-480.onnx` on FPV frames). Controllers MUST NEVER read `ScenarioTickMetrics` or simulator ground truth; ground truth is strictly for evaluation and automated pass/fail gates.
     - **FR-013 (Playmobil Pedestrian Detection & Yield-to-Pedestrian AEB):**
       - Decoupled `src/perception/` package with extensible `DetectedObject(kind: "pedestrian" | "obstacle" | "lead_vehicle")` contract.
       - Pretrained `yolo11n-seg-480.onnx` running purely on `onnxruntime` (CPU) + OpenCV/NumPy (zero PyTorch/Ultralytics runtime dependency; weights under gitignored `models/yolo11n-seg-480.onnx` with export helper and graceful fallback).
       - Non-blocking background inference worker (latest-frame-wins) + camera-aware **Feet-in-Corridor ROI** (upright aspect-ratio & min-height gates, 2-tick entry confirmation) + `PedestrianAebGate` FSM (`CLEAR -> SLOWING -> YIELD_STOP -> automatic resume after 1.0 s continuous clear`).
       - Wired to BOTH `FPV Drive` (external post-vision safety gate before actuation/sim step) AND `Overhead Drive` (active on nose FPV in `gear == "D"`, automatically bypassed in `gear == "R"` with `AEB: BYPASSED (R)` badge).
       - Live FPV overlay rendering all `PED` detections (`SIDE`/`FAR`/braking), segmentation mask, corridor trapezoid, `YIELD: PEDESTRIAN` banner, and post-AEB HUD readout + Pit-Wall AEB toggle & status pill (`100vh` zero scroll).
       - **Wave 3 Pass Gate (`P1–P12`):** Passes `pedestrian_crossing` (both adult and child crossing pedestrians) in BOTH `FPV Drive` and `Overhead Drive` with **`0` collisions**, clean auto-resume, **`0` phantom stops** across all `clean` themes (`pink`, `white`, `dark`, `Overhead`), and **`0` false stops** on `static_obstacles`.
   - **Issue Status & Future Standalone Specs (1 SPEC = 1 Capability):**
     - **Issue `#5` (Pedestrian AEB):** Simulator phase complete & verified (`P1–P12`); **stays OPEN** until validated in a live run on the physical RC car and mat.
     - **Issue `#6` (Master Unified Scenario Simulator):** **Stays OPEN** as the master simulator testbed until all scenario algorithms pass end-to-end.
     - Upcoming autonomous algorithms are tracked in their own standalone specs rather than inside `004`:
       - `005` — **Issue `#8`**: Non-Pedestrian Obstacle Detection & Left-Side Overtaking (`static_obstacles`)
       - `006` — **Issue `#9`**: Lead-Vehicle Following / Adaptive Cruise Control (`lead_vehicle`)
       - `007` — **Issue `#7`**: Autonomous Reverse Parking & Mixed Traffic (`parking_bay`, `mixed_traffic`)
