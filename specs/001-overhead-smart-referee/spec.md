# Feature Specification: Overhead Smart Referee Completion

**Feature Branch**: `v2-platform` (spec directory: `specs/001-overhead-smart-referee`, GitHub Issue `#2`)

**Created**: 2026-12-18

**Status**: Clarified (Ready for Planning)

**Input**: User description: "Complete the passive Overhead Smart Referee for solo and head-to-head races (GitHub Issue #2) with a decoupled Shared Overhead Vision & Map Layer, optional auto-calibration with mandatory manual fallback, Solo stickerless and Head-to-Head roof-sticker tracking, stable LPM calculation, extensible off-track foul reporting, and isolated end-of-race video/summary export."

## Current Baseline vs. Remaining Scope (Issue #2)

### Already Implemented Baseline
- Isolated passive background worker running independently of FPV driving with clean resource teardown on stop and server shutdown.
- Support for three overhead visual sources: synthetic overhead simulation, live USB webcams, and recorded overhead videos (with pause, resume, restart, and loop).
- Core calibration workflow: empty-track background capture, manual 4-corner perspective rectification with outer padding so off-track cars stay visible, semi-automatic track mask extraction plus erase/add brush refinement, manual 3-sector gate placement, click-to-sample roof-sticker color profiling, and reusable track profiles.
- Hybrid foreground + roof-sticker tracking (plus single-car foreground-only fallback), short-gap motion-blur coasting, configurable off-track percentage detection with roof-parallax margin and debouncing, and core `Pursuit` / `Shared Line` lap counting with sub-frame Photo-Finish interpolation.
- Baseline automated verification covering homography padding, profile persistence, hybrid tracking, 3-frame dropout coasting, Pursuit 3-lap races, start/sector jitter and reverse rejection, 80% off-track debouncing, Photo-Finish interpolation, and isolated worker lifecycle.

### Remaining Gaps to Complete Issue #2
- **Decoupled Two-Layer Overhead Architecture**: Separate the **Shared Overhead Vision & Map Layer** (camera capture, perspective alignment, empty background, track mask, derived centerline/loop geometry, real-time car pose/tracking) from the **Referee Logic Layer** consumer so upcoming overhead autonomous driving (`#3`, `#4`) reuses the exact same stream without camera contention or refactoring.
- **Optional Auto-Calibration with Mandatory Manual Fallback**: Add optional 4-corner ArUco perspective detection, optional automatic track-loop mask detection (continuous borders + internal dashed markings), interactive placement of the virtual Shared Start/Finish line with automatic even placement of 3 sectors (`S1`, `S2`, `S3`) + manual adjustment, calibration readiness indicators, step undo/clear, and clear USB camera discovery.
- **Explicit Solo vs. Head-to-Head & Stable LPM**: Dedicated Solo mode (stickerless background-subtraction tracking, unused Car B UI hidden), Head-to-Head roof-sticker mode, and non-jittering completed-lap LPM calculation.
- **Extensible Typed Foul Model (Off-Track Only for `#2`) & Isolated End-of-Race Export**: Informational off-track fouls backed by an extensible typed foul event structure, plus isolated low-priority recording and export (`summary.json`/`summary.csv`, `raw_overhead.mp4`, `overlay_overhead.mp4`) under `runs/referee/`.

## Clarifications

### Session 2026-12-18
- Q: How should overhead vision and refereeing be layered for upcoming overhead driving features? → A: Split strictly into a **Shared Overhead Vision & Map Layer** (camera, perspective, background, track mask, centerline/loop geometry, car pose/tracking) and a **Referee Logic Layer** consumer so future overhead driving reuses the same stream without camera conflicts.
- Q: Which auto-calibration features should be supported and how should manual controls behave? → A: Support optional 4-corner ArUco perspective detection, optional automatic track-loop detection (closed borders + internal dashed markings), simple empty-track background capture (no moving-car background estimation), and user-drawn virtual Start/Finish line with automatic even placement of `S1/S2/S3` — with mandatory manual fallback/override at every step.
- Q: How should Solo vs. Head-to-Head tracking and LPM be defined? → A: Solo tracks one car via background subtraction alone (no colored roof stickers required) and hides Car B UI; Head-to-Head uses colored roof stickers (`Click-to-Sample`); live LPM is `completed_laps / elapsed_time_of_completed_laps_in_minutes` (`0.00` until lap 1 finishes) to avoid inter-lap jitter, with clean final LPM for timed races.
- Q: Which violations must be reported in Issue #2 (`FR-006`)? → A: Strictly **Off-Track (`>= 80%`, configurable)** only (no stopped-on-track foul, preserving AEB compatibility), backed by an extensible typed foul event model; 3-sector and direction checks continue silently preventing false laps from reverse motion or shortcuts without counting them as fouls.
- Q: How should fouls affect race scoring (`FR-007`)? → A: Informational only for now (displayed beside laps and times; no automatic winner override or time penalty yet, structured so optional time penalties can be added later).
- Q: What end-of-race summary and artifacts must be exported (`FR-010`)? → A: On-screen summary plus a structured folder under `runs/referee/` containing a machine-readable summary (`JSON` and/or `CSV`), raw overhead video (`raw_overhead.mp4`), and annotated overlay video (`overlay_overhead.mp4`), recorded strictly inside the isolated low-priority referee process with a UI toggle enabled by default.

---

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Solo Race Judging & Stable Laps-Per-Minute Evaluation (Priority: P1)

As a race operator testing a single autonomous or manual RC car on the track, I want to run the Overhead Smart Referee in **Solo** mode without needing a colored roof sticker so I can accurately measure its pace in **laps per minute (LPM)**, individual lap times, best lap, and off-track fouls without interfering with how the car is driven.

**Why this priority**: Solo benchmarking (measuring 4–6 laps/min with zero fouls) is the primary day-to-day evaluation workflow for every autonomous driving improvement.

**Independent Test**: Run a 60-second or fixed-lap Solo session on a calibrated overhead source (synthetic, recorded video, or live USB webcam) with one stickerless car; verify only Car A is tracked and displayed (Car B UI hidden), live LPM remains `0.00` until lap 1 finishes and equals `completed_laps / elapsed_time_of_completed_laps_in_minutes` thereafter, and FPV driving latency is unaffected.

**Acceptance Scenarios**:

1. **Given** a calibrated track and Solo mode selected, **When** a single car without roof stickers is placed on the track and the race starts, **Then** the system tracks the car via background subtraction alone, hides Car B UI elements, and displays Car A's live laps, LPM, last lap time, best lap time, and foul count.
2. **Given** a Solo run in progress before lap 1 is completed, **When** the car is still on its first lap, **Then** live LPM displays `0.00` rather than oscillating; once lap 3 completes at `36.0s`, live LPM reports `5.00 LPM`.
3. **Given** a Solo run executing concurrently with live FPV autonomous driving, **When** the referee monitors and records the track, **Then** the referee issues zero vehicle control commands and causes no measurable slowdown to FPV driving.

---

### User Story 2 - Head-to-Head Competition with Photo-Finish (Priority: P1)

As a race referee running a two-car head-to-head race, I want to judge both cars simultaneously using distinct roof stickers in either **Pursuit (Per-Car Start)** mode (cars starting at different positions on the track) or **Shared Finish Line** mode, with sub-frame Photo-Finish resolution so close finishes are decided fairly and transparently.

**Why this priority**: Head-to-head judging with reliable two-car separation and Photo-Finish is a core deliverable of Issue `#2`.

**Independent Test**: Run a two-car race in both `Pursuit` and `Shared Line` modes where both cars start at distinct or shared positions, pass closely during overtakes, and cross the finish line within the same frame; verify zero ID swaps, accurate per-car lap counts and LPM, and correct Photo-Finish winner and gap.

**Acceptance Scenarios**:

1. **Given** two cars with distinct sampled roof stickers starting at different positions in `Pursuit` mode, **When** `Start Race` is triggered, **Then** both cars share the exact same race start clock, each car automatically locks its own perpendicular finish line after moving out of its start position, and laps are counted independently after traversing all 3 sectors.
2. **Given** `Shared Finish Line` mode is selected, **When** the operator draws the virtual Start/Finish line on the track mask, **Then** the system automatically places the 3 intermediate sectors (`S1`, `S2`, `S3`) evenly around the track loop (with manual adjustment available), and both cars are judged against that shared finish line.
3. **Given** both cars cross their finish line during the same frame interval, **When** sub-frame interpolation resolves the crossing timestamps, **Then** the car that crossed earlier is declared the winner and the winning time gap is displayed to millisecond precision.

---

### User Story 3 - Configurable Off-Track Fouls & Extensible Foul Reporting (Priority: P2)

As a race referee, I want the system to accurately detect and report full off-track excursions (`>= 80%` of the car footprint outside the parallax-adjusted track mask) as informational fouls alongside lap metrics, while silently preventing false laps from reverse motion or shortcuts and avoiding any false fouls when a car stops on track.

**Why this priority**: Accurate, fair off-track judging — without breaking compatibility with future AEB stops or penalizing minor edge riding — is essential for trustworthy race evaluation.

**Independent Test**: Inject controlled off-track excursions (edge-riding `< 80%`, full off-track `>= 80%`), a 30-second on-track stop, a reverse finish crossing, and a skipped-sector shortcut in synthetic overhead tests; verify `0` false fouls on edge-riding and on-track stops, exactly `1` informational off-track foul per full excursion, and `0` false laps from reverse or shortcuts.

**Acceptance Scenarios**:

1. **Given** default foul settings (`80%` off-track threshold, parallax margin, 3-frame debounce), **When** a car rides the track border (`< 80%` outside) or remains stopped on the track for 30+ seconds, **Then** zero fouls are recorded and the stopped car remains continuously tracked.
2. **Given** a car drives completely off the track (`>= 80%` outside for at least the debounce window) while remaining visible inside the padded camera frame, **When** it returns to the track, **Then** exactly one informational off-track foul event is recorded, displayed alongside laps/times without overriding the winner, and highlighted visually during the excursion.
3. **Given** a car reverses across a finish line or skips a sector gate, **When** the invalid crossing occurs, **Then** no lap is awarded and no bogus foul is logged.

---

### User Story 4 - Auto-Assisted Calibration with Manual Fallback & Race Artifact Export (Priority: P2)

As an operator setting up the overhead webcam on a new table or lighting environment, I want optional one-click auto-calibration helpers (4-corner ArUco perspective, automatic track-loop mask detection, and auto-placed sectors) with full manual fallback at every step, plus automatic export of race summary and raw/overlay videos at race end.

**Why this priority**: Fast, resilient calibration makes live USB webcam judging practical in under 2 minutes, while saved raw/overlay videos and structured summaries allow post-race review and verification.

**Independent Test**: Calibrate a track using both automatic helpers (4-corner ArUco + auto track-loop mask + virtual Start/Finish line with auto-sectors) and manual overrides (manual corners, brush erase/add, sector drag), save and reload the profile, complete a race with recording enabled, and verify `runs/referee/<race_id>/` contains the summary file plus playable `raw_overhead.mp4` and `overlay_overhead.mp4`.

**Acceptance Scenarios**:

1. **Given** a mat with 4 corner ArUco markers, **When** the operator triggers auto-corners, **Then** perspective alignment locks automatically with outer padding; if markers are absent or obscured, the operator can fall back to manual 4-corner clicking at any time.
2. **Given** an empty-track background image, **When** the operator triggers automatic track-loop detection, **Then** the system identifies the closed drivable loop bounded by continuous borders and containing internal dashed markings; the operator can always refine or replace it via Magic Wand, brush, or polygon tools.
3. **Given** recording is enabled (default on) when a race finishes, **When** the race transitions to `FINISHED`, **Then** an on-screen final summary appears and a structured folder under `runs/referee/` is saved containing the machine-readable race summary (`JSON`/`CSV`), `raw_overhead.mp4`, and `overlay_overhead.mp4`, with zero impact on FPV latency.

---

### Edge Cases

- What happens when a car stops completely on the track (e.g., yielding to a pedestrian or stalling) for 30+ seconds? Static empty-track background subtraction MUST keep detecting it without absorbing it into the background, and no stopped-on-track foul is raised.
- What happens when a car's roof sticker momentarily disappears for 3–5 frames due to motion blur or overhead glare while crossing a sector or finish line? Motion prediction MUST bridge the gap and preserve line-crossing detection.
- What happens when two cars pass side-by-side during a close overtake in Head-to-Head mode? Distinct roof-sticker color profiles MUST maintain separate car identities without ID swaps.
- What happens when a car sits and jitters directly on its start/finish line or wobbles back and forth on a sector line? Zero false laps and zero corrupted sector direction locks MUST occur.
- What happens when automatic 4-corner ArUco detection or automatic track-loop mask detection fails due to missing markers, dark asphalt surfaces, or glare? The system MUST report a clear non-blocking status message and allow seamless manual fallback without losing previously completed calibration steps.
- What happens when a USB webcam is already locked by another application or unplugged mid-session? The system MUST fail fast with a clear user message and never hang the web dashboard or driving loop.
- What happens when disk space is constrained or the user disables recording? Toggling recording off MUST skip video file writing cleanly while still displaying the on-screen end-of-race summary.

---

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001 (Passive Isolation)**: The Overhead Smart Referee MUST operate strictly as a passive observer and MUST NEVER send steering, throttle, or stop commands to any vehicle controller.
- **FR-002 (Solo & Head-to-Head Modes)**: Users MUST be able to select between **Solo** (1 car tracked via background subtraction alone without requiring colored roof stickers, hiding unused Car B UI) and **Head-to-Head** (2 cars separated via sampled colored roof stickers) modes.
- **FR-003 (Stable Lap Rate & Timing Metrics)**: The system MUST compute and display per-car lap count, **laps per minute (LPM)**, last lap time, best lap time, and elapsed race time. Live LPM MUST be calculated from completed laps (`completed_laps / elapsed_time_of_completed_laps_in_minutes`), displaying `0.00` until lap 1 completes, with a clean final LPM computed at race end for timed races.
- **FR-004 (Flexible Start/Finish Judging)**: The system MUST support both **Pursuit (Per-Car Start)** (automatic perpendicular personal finish line after initial movement, unified race start clock) and **Shared Finish Line** modes, validated by 3 direction-agnostic cyclic sector gates with sub-frame linear interpolation for Photo-Finish resolution.
- **FR-005 (Configurable Off-Track Fouls)**: The system MUST measure each car's off-track footprint percentage against a parallax-tolerant track mask (using padded perspective rectification so off-track cars remain visible) and count one debounced foul per distinct excursion exceeding the configurable threshold (default `80%`).
- **FR-006 (Foul Scope & Extensible Event Model)**: Reported fouls for Issue `#2` MUST be limited strictly to **Off-Track (`>= 80%`, configurable)** with no stopped-on-track foul (preserving future AEB compatibility). The internal foul model MUST use extensible typed foul events so future infractions (collisions, pedestrian hits, lane crossings) can be added without redesign. The 3-sector and direction checks MUST continue silently preventing false laps from reverse motion or shortcuts without counting them as fouls.
- **FR-007 (Informational Scoring Policy)**: Detected fouls MUST be informational only for Issue `#2` — displayed alongside lap counts and lap times without automatically overriding the race winner or applying time penalties, while keeping the race verdict structure ready for optional future time-penalty rules.
- **FR-008 (Auto-Assisted Calibration with Mandatory Manual Fallback)**: Every calibration step MUST retain a manual fallback/override:
  - Empty-track background capture saved into the track profile (no moving-car background estimation).
  - Perspective alignment: optional automatic 4-corner ArUco marker detection (4 corner markers on the mat) plus manual 4-corner selection.
  - Track mask: optional automatic track-loop detection (closed region bounded by continuous borders containing internal dashed markings) plus manual Magic Wand, brush (erase/add), and polygon tools.
  - Virtual Start/Finish line & sectors: user draws the virtual Shared Start/Finish line on the track mask, which automatically places `S1`, `S2`, `S3` evenly around the track loop, with full manual placement/drag adjustment.
  - Roof-sticker sampling (`Click-to-Sample` for Head-to-Head), step-by-step readiness indicators, per-step undo/clear, and named profile save/load.
- **FR-009 (Multi-Source Stability & Camera Discovery)**: The system MUST support synthetic overhead simulation, recorded overhead videos (with pause/resume/restart/loop), and live USB webcams with fast non-blocking open, recognizable camera selection, lighting-drift compensation, and clean resource release on stop or server shutdown.
- **FR-010 (End-of-Race Summary & Isolated Artifact Export)**: Upon race completion, the system MUST display a clear on-screen final summary (winner, Photo-Finish gap, per-car laps, LPM, lap times, fouls) AND export a structured folder under `runs/referee/` containing: (1) a machine-readable race summary (`JSON` and/or `CSV`), (2) raw overhead race video (`raw_overhead.mp4`), and (3) annotated overhead overlay video (`overlay_overhead.mp4` showing track mask/bounds, finish line, sectors, car tracking, laps, fouls, and LPM). Recording MUST execute strictly inside the isolated low-priority referee process with a UI toggle enabled by default so disk I/O never impacts FPV latency.
- **FR-011 (Decoupled Two-Layer Overhead Architecture)**: The overhead subsystem MUST be cleanly separated into two layers:
  - **Shared Overhead Vision & Map Layer**: owns camera capture, perspective rectification, empty background, track mask, derived track centerline/loop geometry, and real-time car pose/tracking.
  - **Referee Logic Layer (Consumer)**: consumes tracked car states and track geometry to compute laps, LPM, fouls, and race results, enabling future overhead autonomous driving (`#3`, `#4`) to subscribe to the same vision/map layer without duplicating camera ownership.

### Key Entities

- **Overhead Vision & Map State**: Shared layer output containing the calibrated top-down view, track surface mask, derived closed-loop centerline geometry, parallax-adjusted legal mask, and real-time tracked car poses (position, velocity, heading, tracking status).
- **Track Profile**: A reusable calibration bundle containing perspective corners (manual or 4-corner ArUco), empty-track background, track surface mask, derived centerline, parallax margin, virtual shared finish line, 3 sector gates, sampled car color profiles, and foul/race thresholds.
- **Participant Car**: A tracked vehicle (`Car A`, plus optional `Car B` in Head-to-Head) characterized by its tracking mode (foreground-only in Solo, sampled color signature in Head-to-Head), real-time top-down pose, tracking status (`TRACKING`, `COASTING`, `LOST`), and off-track footprint percentage.
- **Race Session**: An active or completed judging run defined by participant mode (`Solo` / `Head-to-Head`), start mode (`Pursuit` / `Shared Line`), win rule (`Target Laps` / `Timed`), unified start timestamp, per-car lap/LPM/foul records, final winner verdict with Photo-Finish gap, and optional exported artifact folder.
- **Typed Foul Event**: An extensible, timestamped infraction record linked to a participant car (`type="off_track"` for Issue `#2`, structured for future foul types and optional penalty weights).

---

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001 (Calibration Speed & Resilience)**: An operator can calibrate a new physical track on a live USB webcam (using auto-assisted helpers or manual fallback) and save a reusable profile in **under 2 minutes**, and reload a saved profile in **under 5 seconds**.
- **SC-002 (Timing & Lap-Rate Accuracy)**: In both Solo and Head-to-Head races, lap count accuracy is **100%** across valid laps (`0` false laps from start-line jitter, sector jitter, reverse crossings, or shortcuts), live LPM exhibits zero inter-lap jitter and matches completed-lap pace within `±0.05 LPM`, and same-frame Photo-Finishes resolve the correct winner with sub-frame (`< 25 ms`) gap accuracy.
- **SC-003 (Tracking & Foul Reliability)**: Under normal lighting drift, 30+ second on-track stops, and up to 5 consecutive frames of sticker occlusion/motion blur, tracking maintains `0` ID swaps during close overtakes, `0` false fouls during border riding (`< 80%` off-track) or on-track stops, and **100%** single-event informational foul detection on full off-track excursions (`>= 80%`).
- **SC-004 (Zero Impact on FPV Driving & Artifact Completeness)**: Running the Overhead Smart Referee with video recording enabled concurrently with FPV autonomous driving introduces **zero measurable degradation** to FPV control latency, runs smoothly on a standard CPU-only laptop (`>= 18 FPS` overhead display), and exports a complete, readable `runs/referee/` artifact bundle (`summary`, `raw_overhead.mp4`, `overlay_overhead.mp4`) upon race completion.
- **SC-005 (Architectural Reuse & Automated Regression Gate)**: The Shared Overhead Vision & Map Layer exposes tracked car states and track geometry independently of referee scoring, and **100%** of automated tests (both extended overhead referee tests and all 66 baseline FPV tests from `main`) pass cleanly.

---

## Assumptions

- The physical overhead USB webcam is mounted in a fixed, stationary position (tripod or overhead rig) covering the full track mat with modest outer margin; handheld camera movement is outside supported live-judging accuracy.
- When optional 4-corner ArUco auto-perspective is used, 4 standard ArUco markers are placed at the four corners of the track mat; when markers are absent, manual 4-corner picking is used.
- In Head-to-Head races, each car carries a visually distinct roof-mounted color sticker (`~1.5–2 cm`); in Solo mode, no roof sticker is required.
- The referee runs on a standard Windows CPU-only laptop without GPU/CUDA acceleration, and exported race bundles live under gitignored `runs/referee/`.
- All race judging remains strictly passive during Issue `#2`; active overhead vehicle control and reverse driving are deferred to Issues `#3` and `#4`.
