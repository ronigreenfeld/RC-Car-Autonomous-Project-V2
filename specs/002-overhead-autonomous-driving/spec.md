# Feature Specification: Overhead Autonomous Driving

**Feature Branch**: `v2-platform` (Spec Directory: `specs/002-overhead-autonomous-driving`, GitHub Issue `#3`)

**Created**: 2026-12-20

**Status**: Clarified & Ready for Planning

**Input**: User description: "GitHub Issue #3: Overhead Autonomous Driving (Lane-Keeping / Track-Following from Overhead Camera) — Solo car autonomous track-following >= 4.0 LPM with 0 off-track exits, reusing Shared Overhead Vision & Map Layer from Issue #2, strict isolation from FPV driving, exclusive driver ownership lock, instant stationary heading lock via elongated footprint + selected CW/CCW centerline arrow, two-tier stop model (auto-resuming SAFETY_PAUSE vs. latched E_STOP), closed-loop tight-hairpin overhead simulator first, dedicated Overhead Drive top-level tab with diagnostic overlay + Wheels/Speed HUD + tunable parameters, optional passive FPV video recording, and final parallel integration with Overhead Smart Referee."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Closed-Loop Tight-Hairpin Overhead Simulator Validation (Priority: P1)

As an engineer validating overhead autonomous driving before placing the physical RC car on the mat, I want to run a closed-loop overhead simulator that reuses the platform's existing track environments (specifically including realistic tight hairpin / U-turn track geometry matching the real physical lab mat), kinematic car physics, and realistic latency (`~100-200 ms`) and lighting perturbations, renders an overhead camera feed into the real Shared Overhead Vision & Map Layer, and drives the simulated car continuously around the track using steering and throttle commands computed solely from the overhead feed.

**Why this priority**: Per Constitution Principle IV (Simulation-First Verification), closed-loop simulation on realistic tight-hairpin geometry must be built and verified first so perception, instant heading lock, curvature-aware path tracking, latency compensation, and two-tier safety stops are proven end-to-end before risking the physical car.

**Independent Test**: Start the closed-loop overhead simulator on a calibrated tight-hairpin track, launch autonomous driving, and verify the simulated car initializes its forward heading immediately at `t = 0` along the selected `CW`/`CCW` centerline tangent, follows the track smoothly at >= 4.0 LPM with 0 off-track exits under `100-200 ms` latency and lighting perturbations, pauses & auto-resumes on transient tracking loss (`SAFETY_PAUSE`), and halts permanently on manual `E_STOP` or backwards placement.

**Acceptance Scenarios**:

1. **Given** a calibrated tight-hairpin overhead track in the closed-loop simulator with a stationary solo car positioned on the track and prominent `CW` directional arrows rendered along the centerline, **When** the user starts Overhead Autonomous Driving, **Then** the controller immediately locks the car's initial heading at `t = 0` by aligning its elongated footprint axis with the local `CW` centerline tangent and enters `DRIVING` without a blind launch phase.
2. **Given** the simulated car is in `DRIVING` mode on the tight-hairpin track under realistic latency (`100-200 ms`) and lighting perturbations, **When** it completes a 60-second autonomous run, **Then** it sustains >= 4.0 LPM with 0 off-track exits while keeping steering smooth and throttle clamped within the configured `Speed Cap`.
3. **Given** the simulated car is actively driving, **When** a transient tracking dropout (`LOST`) or stale overhead feed (`> 250-300 ms`) occurs, **Then** the watchdog immediately enters `SAFETY_PAUSE` (`throttle = 0, steering = 0` within `<= 50 ms`) and automatically resumes `DRIVING` once valid `TRACKED` frames recover continuously for `>= 4` consecutive frames (`~200 ms`).
4. **Given** the simulated car is actively driving, **When** manual `E_STOP` (`SPACE` or button) or a backwards-placement mismatch occurs, **Then** the controller immediately enters latched `E_STOP` (`throttle = 0, steering = 0` within `<= 50 ms`) and NEVER auto-resumes until explicitly cleared by the user.

---

### User Story 2 - Dedicated `Overhead Drive` Tab, Diagnostic Overlay, Wheels/Speed HUD & Live Tuning (Priority: P2)

As an operator tuning overhead driving across different tracks and RC cars, I want a dedicated, single-screen top-level **`Overhead Drive`** dashboard tab featuring pre-launch `CW`/`CCW` directional centerline arrows, a clear overhead diagnostic overlay, a familiar Wheels & Speed HUD, calibration-readiness status with a 1-click jump to `Overhead Referee -> Calibration`, and live-tunable driving controls (`Speed Cap`, `Lookahead`, `Steering Gain`, `CW/CCW`) so I can inspect vision tracking and tune vehicle response without modifying code.

**Why this priority**: A dedicated, uncluttered workspace gives operators full visual observability and live tuning while preserving clean room for upcoming overhead driving capabilities (`#4-#9`).

**Independent Test**: Open the `Overhead Drive` tab (simulated or live) and verify it fits on one screen without vertical scrolling, displays pre-launch directional arrows along the centerline, renders all diagnostic overlay elements, updates the Wheels & Speed HUD in real time, and applies parameter changes (`Speed Cap`, `Lookahead`, `Steering Gain`, `CW/CCW`) immediately without restarting the server.

**Acceptance Scenarios**:

1. **Given** a calibrated overhead track is active and the operator opens the `Overhead Drive` tab before starting, **When** the track is viewed, **Then** prominent directional arrows along the centerline clearly show the active direction (default `CW`, toggleable to `CCW`), and a compact calibration-readiness indicator displays status with a 1-click link to `Overhead Referee -> Calibration` if calibration is incomplete.
2. **Given** an active overhead driving session, **When** the user views the `Overhead Drive` display, **Then** the overlay renders the calibrated track mask, road borders, derived centerline with directional arrows (and internal dashed cues where visible), detected car footprint with a forward-pointing heading arrow, lookahead target point with planned steering arc, and controller state (`IDLE`, `DRIVING`, `SAFETY_PAUSE`, or `E_STOP`).
3. **Given** an active overhead driving session, **When** the controller issues steering and throttle commands, **Then** the live Wheels & Speed HUD displays the current steering angle/wheel direction, commanded throttle vs. `Speed Cap`, and live overhead vision latency/FPS in a visual style consistent with the existing FPV cockpit.
4. **Given** an operator adjusts `Speed Cap`, `Lookahead`, `Steering Gain`, or `CW`/`CCW` in the UI, **When** the change is applied, **Then** the controller adopts the updated parameters immediately on subsequent control ticks and clamps throttle strictly at or below the active `Speed Cap`.

---

### User Story 3 - Live Physical RC Car Overhead Autonomous Driving & Exclusive Control Lock (Priority: P3)

As an operator running the physical RC car under a calibrated USB overhead webcam, I want to drive the car autonomously around the track purely from the overhead camera while enforcing that no other controller (FPV Autonomous or Manual) can send conflicting commands simultaneously, reusing the exact same USB camera handle and calibration from Issue #2, and without modifying or regressing the existing FPV driving pipeline.

**Why this priority**: This delivers the core real-world capability of Issue #3 once simulation, diagnostics, and safety gates are validated.

**Independent Test**: Connect the physical RC car and calibrated USB overhead webcam, attempt to start Overhead Autonomous Driving while another control source is active (confirming exclusive ownership enforcement), then run an uninterrupted overhead autonomous session and verify smooth lap completion, instant `SAFETY_PAUSE` on occlusion, and latched `E_STOP` on `SPACE`.

**Acceptance Scenarios**:

1. **Given** FPV Autonomous or Manual driving is currently active, **When** the user requests Overhead Autonomous Driving (or vice versa), **Then** the exclusive control authority arbitrator prevents concurrent command streams by rejecting the conflicting start with a clear status message or cleanly halting the prior controller before transferring ownership.
2. **Given** the physical car is placed on a calibrated overhead track aligned with the displayed `CW`/`CCW` arrows, **When** the user starts Overhead Autonomous Driving, **Then** the controller locks heading immediately from the elongated car footprint + local centerline tangent (no AI models, no headlight heuristics, no extra roof stickers), fuses velocity heading once moving, and tracks the loop smoothly via real-time vehicle commands.
3. **Given** the operator accidentally placed the physical car facing opposite to the selected `CW`/`CCW` arrows, **When** the car starts moving, **Then** velocity-heading verification immediately detects the mismatch and halts into latched `E_STOP` with a clear warning (`Car facing opposite to selected direction — rotate car or flip CW/CCW`).
4. **Given** the physical car is driving under overhead control, **When** the user presses `SPACE` or `E-STOP`, **Then** zero throttle and centered steering are transmitted immediately (`<= 50 ms`) and remain strictly latched until the user explicitly clears `E_STOP`.

---

### User Story 4 - Parallel Overhead Referee Integration & Optional Passive FPV Recording (Priority: P4)

As an operator evaluating and archiving overhead autonomous runs, I want to run Overhead Autonomous Driving in parallel with the passive Overhead Smart Referee (sharing the exact same overhead camera and world state) and optionally record the car's raw Wi-Fi FPV video (`fpv_raw.mp4`) without running FPV vision processing, so every run automatically measures LPM, counts off-track fouls, and exports synchronized video and telemetry artifacts.

**Why this priority**: Integrating with the Overhead Smart Referee and passive FPV recording completes the end-to-end evaluation workflow once standalone overhead driving is proven stable.

**Independent Test**: Start an Overhead Autonomous Driving run with Referee monitoring and `Record FPV Video` enabled, verify both consume the single Shared Overhead Vision & Map Layer without USB camera conflict or control latency degradation, and verify the finished run exports `summary.json`, `summary.csv`, `raw_overhead.mp4`, `overlay_overhead.mp4`, and (when toggled ON and available) `fpv_raw.mp4`.

**Acceptance Scenarios**:

1. **Given** the Overhead Smart Referee and Overhead Autonomous Driving are both active on the same overhead camera, **When** a race/run executes, **Then** both consume the single Shared Overhead Vision & Map Layer without opening a duplicate camera handle, the Referee remains strictly passive (zero driving commands), and LPM + off-track fouls are measured live.
2. **Given** the `Record FPV Video` toggle is enabled during an overhead run, **When** the car's Wi-Fi video stream is available, **Then** raw FPV frames are recorded passively to `fpv_raw.mp4` without executing FPV lane-keeping vision processing and without adding latency to overhead control commands.
3. **Given** the `Record FPV Video` toggle is enabled but the car's FPV stream is unavailable or disconnects mid-run, **When** overhead driving is active, **Then** overhead driving continues uninterrupted and logs a non-fatal status note rather than triggering `SAFETY_PAUSE` or `E_STOP`.

---

### Edge Cases

- **Missing or Incomplete Calibration**: User presses Start without a calibrated track mask or closed-loop centerline -> controller refuses to start, enters/stays in latched `E_STOP`/`IDLE` with zero throttle, and displays a clear prerequisite prompt with a 1-click jump to `Overhead Referee -> Calibration`.
- **Backwards Placement on Track**: Operator places car facing opposite to the displayed `CW`/`CCW` centerline arrows -> as soon as initial displacement is detected opposing the selected tangent, controller halts immediately into latched `E_STOP` with `Car facing opposite to selected direction — rotate car or flip CW/CCW` (preventing dangerous 180-degree U-turns on a narrow track).
- **Brief Hand/Shadow Occlusion**: Overhead view of the car is momentarily blocked -> tracking drops to `LOST` -> independent watchdog immediately enters `SAFETY_PAUSE` (`throttle = 0, steering = 0` in `<= 50 ms`) -> once the car is clearly `TRACKED` again for `>= 4` consecutive fresh frames (`~200 ms`), controller smoothly auto-resumes `DRIVING`.
- **Overhead Feed Stall / USB Disconnect**: Overhead vision timestamps stop advancing for `> 250-300 ms` -> independent watchdog immediately triggers `SAFETY_PAUSE` (`throttle = 0, steering = 0` in `<= 50 ms`) and only resumes if fresh `TRACKED` frames recover cleanly for `>= 4` frames.
- **Manual `E_STOP` Precedence Over `SAFETY_PAUSE`**: Operator presses `SPACE` or `E-STOP` while in `SAFETY_PAUSE` or `DRIVING` -> controller transitions to strictly latched `E_STOP` and will NOT auto-resume even when tracking is valid.
- **Tight Hairpin / U-Turn Under 100-200 ms Latency**: High speed entering a sharp 180-degree hairpin -> curvature-aware speed modulation slows the car ahead of the bend while bounded lookahead prevents chord-cutting across inner borders.
- **Concurrent Control Attempt**: User attempts to start FPV Autonomous or Manual driving while Overhead Autonomous Driving holds control authority -> single-owner `ControlAuthorityLock` prevents interleaved UDP commands.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001 (Shared Vision Reuse)**: The overhead driving controller MUST consume real-time car pose, track mask, and ordered centerline waypoints from the existing Shared Overhead Vision & Map Layer (`OverheadWorldState`) built in Issue #2, without opening a duplicate USB camera capture or duplicating perspective/mask calibration.
- **FR-002 (Strict Isolation from FPV Baseline)**: Implementation MUST NOT modify `src/vision_core.py` or degrade baseline FPV autonomous driving or baseline unit tests.
- **FR-003 (Exclusive Control Authority Lock)**: The system MUST enforce a single-owner vehicle control lock so at most one active controller (`OVERHEAD_AUTO`, `FPV_AUTO`, or `FPV_MANUAL`) can send steering and throttle commands to the RC car at any moment.
- **FR-004 (Instant Stationary Heading Lock & Velocity Fusion — No AI / No Headlights)**: The system MUST initialize vehicle heading immediately while stationary (`t = 0`) without AI models, headlight heuristics, or extra stickers by aligning the elongated overhead car footprint principal axis with the local centerline tangent of the selected `CW`/`CCW` direction. Once moving, the controller MUST continuously fuse and verify heading against actual displacement velocity.
- **FR-005 (Default `CW` Direction, Pre-Launch Arrows & Backwards-Placement Guard)**: The default loop direction MUST be Clockwise (`CW`) with a clear UI toggle (`CW` / `CCW`), and prominent directional arrows MUST be rendered along the calibrated centerline BEFORE starting so the operator can verify or flip direction prior to launch. If initial vehicle motion opposes the selected `CW`/`CCW` direction, the controller MUST halt immediately into latched `E_STOP` with a clear warning (`Car facing opposite to selected direction — rotate car or flip CW/CCW`).
- **FR-006 (Closed-Loop Path Tracking & Curvature Speed Control)**: Once in `DRIVING` state, the controller MUST track the calibrated closed-loop centerline smoothly using lookahead path-following and curvature-aware speed modulation, strictly respecting the user-configured `Speed Cap`.
- **FR-007 (Two-Tier Stop Model — `SAFETY_PAUSE` vs. Latched `E_STOP`)**: The controller MUST implement two distinct stop states enforced by an independent fast watchdog (`<= 50 ms` to command `throttle = 0, steering = 0`):
  - **`SAFETY_PAUSE` (Auto-Hold / Auto-Resume)**: Triggered automatically when the tracked car becomes `LOST` or the overhead vision feed goes stale (`> 250-300 ms`).
  - **`E_STOP` (Hard Latched Stop)**: Triggered by the `SPACE` hotkey, `E-STOP` button, missing calibration/centerline, or backwards-placement mismatch.
- **FR-008 (Recovery Policies)**:
  - From **`SAFETY_PAUSE`**, the controller MUST automatically resume `DRIVING` once valid `TRACKED` status and fresh overhead frames recover continuously for a stability debounce window (`>= 4` consecutive valid frames / `~200 ms`).
  - From **`E_STOP`**, the controller MUST remain strictly latched (`throttle = 0, steering = 0`) and NEVER auto-resume until explicitly cleared by the user (pressing `SPACE` again or clicking Resume/Start).
- **FR-009 (Closed-Loop Tight-Hairpin Overhead Simulator First)**: The system MUST provide a closed-loop overhead simulator that reuses the platform's existing track geometries (including realistic tight hairpin / U-turn track geometry matching the real physical lab mat), kinematic car physics, and realistic latency (`~100-200 ms`) and lighting perturbations, rendering an overhead camera view into the real Shared Overhead Vision & Map Layer so end-to-end perception, control, and safety can be validated before live physical-car runs.
- **FR-010 (Diagnostic Overhead Overlay & Wheels/Speed HUD)**: The UI MUST display an overhead diagnostic overlay (track mask, road borders, centerline with directional arrows, car footprint + forward heading arrow, lookahead target point + planned steering arc, and controller state badge `IDLE / DRIVING / SAFETY_PAUSE / E_STOP`) alongside a live Wheels & Speed HUD (steering wheel/front-wheel orientation, throttle/Speed Cap, and live overhead latency/FPS) visually consistent with the existing FPV cockpit.
- **FR-011 (User-Tunable Driving Parameters)**: The UI MUST expose live-tunable controls for `Speed Cap`, `Lookahead Distance`, `Steering Gain`, and `Direction (CW/CCW)` so operators can adapt to different RC cars and tracks without editing code.
- **FR-012 (Dedicated `Overhead Drive` Top-Level Tab)**: Overhead Autonomous Driving MUST live in its own dedicated top-level dashboard tab (**`Overhead Drive`**) within a single-screen (`100vh`) layout with zero vertical scrolling, leaving clean room for upcoming overhead driving issues (`#4-#9`). It MUST share the single `Shared Overhead Vision & Map Layer` and calibration from Issue #2 under the hood and display a compact calibration-readiness indicator with a 1-click link back to `Overhead Referee -> Calibration` when uncalibrated.
- **FR-013 (Optional Passive FPV Video Recording)**: The UI MUST provide an optional toggle (`Record FPV Video`, default OFF) that passively captures raw frames from the car's Wi-Fi FPV stream to `fpv_raw.mp4` during overhead runs without running FPV lane-keeping vision processing and without impacting overhead control latency or UDP delivery.
- **FR-014 (Parallel Referee Integration & Synchronized Export)**: Overhead Autonomous Driving MUST work cleanly both standalone and in parallel with the passive Overhead Smart Referee on the same overhead vision stream, exporting synchronized overhead artifacts (`summary.json`, `summary.csv`, `raw_overhead.mp4`, `overlay_overhead.mp4`) plus optional `fpv_raw.mp4` into the gitignored run export directory.

### Key Entities

- **OverheadDriveConfig**: User-tunable controller parameters — `speed_cap`, `lookahead_px` (or meters/ratio), `steering_gain`, `direction` (`cw` default | `ccw`), `watchdog_timeout_ms` (`250-300 ms`), `resume_debounce_frames` (`>= 4`), and `record_fpv_video` toggle (default `False`).
- **OverheadDriveState**: Real-time controller FSM state and diagnostics — `state` (`IDLE` | `DRIVING` | `SAFETY_PAUSE` | `E_STOP`), `stop_reason`, `heading_rad`, `heading_source` (`footprint_tangent` | `velocity_fused`), `lookahead_point`, `planned_arc`, `commanded_steer`, `commanded_speed`, `control_latency_ms`, and `control_owner`.
- **ControlAuthorityLock**: Platform-wide single-owner arbitration token ensuring only one control source (`NONE` | `FPV_AUTO` | `FPV_MANUAL` | `OVERHEAD_AUTO`) can issue commands to the physical vehicle at any instant.
- **ClosedLoopOverheadSim**: Closed-loop simulation environment combining realistic tight-hairpin track geometry, kinematic car physics, and `100-200 ms` latency + lighting perturbations with an overhead camera renderer feeding the real Shared Overhead Vision & Map Layer.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001 (Track-Following Performance on Tight Hairpins)**: In the closed-loop tight-hairpin overhead simulator (with `100-200 ms` latency and lighting perturbations) and on calibrated physical lab tracks, the solo car sustains **>= 4.0 LPM** over a 60-second run with **0 off-track exits**.
- **SC-002 (Instant Heading Lock & Backwards Guard)**: On stationary starts aligned with the displayed `CW`/`CCW` arrows, heading locks instantaneously at `t = 0` (`0 s` blind launch) in 100% of valid placements; on intentionally backwards placements, latched `E_STOP` triggers with a clear warning before the car travels half a car-length.
- **SC-003 (Two-Tier Watchdog Responsiveness & Clean Auto-Resume)**: On injected tracking loss (`LOST`), stale overhead feed (`> 300 ms`), or manual `E_STOP` (`SPACE`), vehicle throttle drops to `0` within `<= 50 ms` in 100% of test trials; `SAFETY_PAUSE` auto-resumes cleanly after `>= 4` consecutive valid frames, while `E_STOP` stays latched indefinitely until user release.
- **SC-004 (Zero Regression & CPU Real-Time Budget)**: All existing baseline FPV tests and Overhead Referee tests (`R1-R20`) pass with zero regressions, `src/vision_core.py` remains completely unmodified, and overhead driving + optional passive FPV recording run smoothly on a CPU-only laptop without dropping below 20 FPS overhead processing or stalling the web UI.
- **SC-005 (Exclusive Ownership Integrity)**: Attempting to activate two competing driving sources concurrently succeeds for at most one controller in 100% of test scenarios, with zero interleaved commands sent to the vehicle.

## Assumptions

- **Solo Car Scope**: Issue #3 covers autonomous lane-keeping/track-following for a single (`Solo`) car on an obstacle-free track. Reverse driving (`#4`), pedestrian yield/AEB (`#5`), parking (`#7`), overtaking (`#8`), and car-following (`#9`) are explicitly out of scope for this specification.
- **Pre-Calibrated Track Reuse**: Overhead driving relies on the perspective alignment (4-corner Homography), empty-track background, track mask, and closed-loop centerline provided by the Shared Overhead Vision & Map Layer calibrated via Issue #2.
- **CPU-Only Execution**: All overhead vision, closed-loop path tracking, diagnostic overlay rendering, and optional passive FPV recording run on a standard CPU-only laptop without GPU dependencies.
- **Vehicle Kinematics Calibration**: Existing physical vehicle steering limits and calibration constants (`src/hardware/`) are reused as-is without modifying baseline hardware drivers.
