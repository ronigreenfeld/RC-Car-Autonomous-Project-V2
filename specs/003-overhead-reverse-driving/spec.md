# Feature Specification: Overhead Autonomous Driving in Reverse

**Feature Branch**: `v2-platform` (Spec Directory: `specs/003-overhead-reverse-driving`, GitHub Issue `#4`)

**Created**: 2026-12-24

**Status**: Draft

**Input**: User description: "Issue #4: Overhead Autonomous Driving in Reverse on branch v2-platform — mechanical-style D/R gear shifter in Overhead Drive tab, physically accurate reverse kinematics and anti-jackknife control in CW and CCW, conservative live-hardware reverse safety defaults, closed-loop tight-hairpin reverse simulator (>= 2.5 LPM, 0 off-track in both CW and CCW), and zero regression to Forward D mode or protected main files."

> **Post-Implementation Scope Update (2026-12-28):** Verified in both closed-loop simulation and live physical runs (`3` consecutive reverse laps, `0` off-track fouls). Autonomous reverse parking remains out of scope (`not planned` for V2). In the standalone V2 repository, the protected-file zero-diff gate compares against the V1 upstream baseline (`v1/main`, see `docs/TESTING_STRATEGY.md`).

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Closed-Loop Reverse Driving in Tight-Hairpin Simulator (Priority: P1)

An engineer opens the `Overhead Drive` tab in `Simulator` mode, shifts the mechanical gear selector from `D` (Drive) to `R` (Reverse), chooses either `CW` (default) or `CCW`, and starts autonomous driving. The simulated car spawns rear-first along the active directional arrows, reverses smoothly around the tight-hairpin track using real overhead vision perception under realistic command latency and lighting perturbations, completes multiple clean laps with zero off-track exits, and renders the nose-mounted FPV picture-in-picture view showing the receding track behind the vehicle.

**Why this priority**: In accordance with the project's simulation-first principle, reverse kinematics, inverted steering sign, rear-steer anti-jackknife stabilization, and latency compensation must be verified end-to-end in closed-loop simulation before commanding the physical RC car in reverse.

**Independent Test**: Run the closed-loop overhead simulator in `R` gear for 60 simulated seconds in both `CW` and `CCW` directions at `150 ms` command latency through the real overhead vision pipeline, and verify `>= 2.5 LPM`, `0` off-track exits, `0` unintended stops, and strict throttle cap enforcement.

**Acceptance Scenarios**:

1. **Given** `Overhead Drive` is connected in `Simulator` mode and `IDLE` with gear set to `R` and direction `CW`, **When** the user presses `Start` (or `Enter`), **Then** the car reverses smoothly along the `CW` centerline for 60 seconds, achieving `>= 2.5 LPM` with `0` off-track exits and negative throttle magnitude strictly bounded by `Speed Cap`.
2. **Given** `Overhead Drive` is in `Simulator` mode and `IDLE` with gear set to `R` and direction switched to `CCW`, **When** the user presses `Start`, **Then** the car reverses smoothly along the `CCW` centerline for 60 seconds, achieving `>= 2.5 LPM` with `0` off-track exits and accurate lap counting in `CCW`.
3. **Given** the simulator is driving in `R` gear, **When** the user toggles `1x / 2x` simulation speed (`X`), **Then** physics stability, latency modeling, and lap accuracy remain consistent without destabilizing reverse steering.

---

### User Story 2 - Tactile Mechanical Gear Shifter (`D` / `R`) & Safety Interlocks (Priority: P1)

An operator using the `Overhead Drive` cockpit sees an unmistakable, racing-game / automotive-style vertical gated gear shifter (`D` / `R`) integrated directly inside the single-screen (`100vh`, zero vertical scrolling) interface. The shifter defaults to `D` on connect/load, can only be shifted when stationary (`IDLE` or `E_STOP`), and switches the entire cockpit, HUD overlay, KPI gauges, and tuning profile into a clearly marked Reverse (`R`) state when engaged.

**Why this priority**: Reverse driving on a fast physical RC car carries higher jackknife and crash risk than forward driving; preventing accidental mid-motion gear shifts and making active Reverse mode visually unmistakable are mandatory safety prerequisites.

**Independent Test**: Interact with the `Overhead Drive` UI and keyboard shortcut `G` across `IDLE`, `DRIVING`, `SAFETY_PAUSE`, and `E_STOP` states, verifying visual indicators, interlock rejection during motion, per-gear default loading, and zero vertical page scroll.

**Acceptance Scenarios**:

1. **Given** the user opens or connects `Overhead Drive`, **When** the session initializes, **Then** the gear shifter defaults to `D` (illuminated cool cyan/green glow), and `R` is inactive.
2. **Given** the system is in `IDLE` or `E_STOP`, **When** the user clicks the `R` slot on the shifter or presses `G`, **Then** the lever slides smoothly to `R` with an unmistakable amber/red `REV` warning glow, the `SPEED` KPI card displays a `REV` indicator, the live overhead HUD banner displays `R`, and safe Reverse tuning defaults are loaded and reflected in the sliders.
3. **Given** the car is actively `DRIVING` or in `SAFETY_PAUSE`, **When** the user clicks the shifter or presses `G`, **Then** the gear change is strictly rejected, the active gear remains unchanged, and a clear status message explains that gear shifting is only allowed while stopped.
4. **Given** the user switches from `R` back to `D` while `IDLE`, **When** the shift completes, **Then** all Forward (`D`) defaults are restored cleanly without any leftover reverse parameters.

---

### User Story 3 - Live Physical RC Car Autonomous Reverse Driving & Hardware Safety (Priority: P2)

An operator places the physical RC car rear-first along the calibrated mat's directional arrows (`CW` or `CCW`), shifts to `R` in `Live Overhead` mode, adjusts `Speed Cap` if needed (`1%` steps via slider or `+/-`), and starts driving. The vehicle reverses smoothly around the physical track under conservative live reverse speed/gain defaults, uses displacement-based travel heading (immune to stationary roof/LED shape noise while moving), and preserves all fast safety mechanisms (`E-STOP <= 50 ms`, `SAFETY_PAUSE` auto-resume, backwards-placement protection, single control authority, and zero UDP flooding).

**Why this priority**: Delivering real-world autonomous reverse driving on the physical Wi-Fi RC car is the core milestone of Issue `#4`, while conservative defaults and hard safety guards protect the hardware from high-speed reverse spinouts.

**Independent Test**: Verify live-mode controller dispatch, conservative reverse defaults, backwards-placement `E_STOP`, `SAFETY_PAUSE` auto-resume on distinct fresh frames, instant `SPACE` `E-STOP`, and non-flooding distinct-frame UDP actuation in automated integration tests and on the calibrated physical mat.

**Acceptance Scenarios**:

1. **Given** `Overhead Drive` is in `Live Overhead` mode with a valid calibration and gear set to `R`, **When** the operator presses `Start`, **Then** the system commands negative throttle strictly clamped within the conservative live reverse `Speed Cap`, steers with inverted Ackermann sign, and updates moving travel heading from multi-frame displacement rather than noisy blob orientation.
2. **Given** the gear is `R` and direction is `CW`, **When** the operator accidentally places the car nose-first along the `CW` arrows and presses `Start`, **Then** the car's initial reverse displacement moves opposite to `CW` and once cumulative reversed displacement reaches the noise-safe threshold (`>= backwards_guard_dist_px`), the controller latches `E_STOP` with a clear reverse-aware warning message.
3. **Given** the car is reversing in `Live Overhead` mode, **When** tracking is lost or the overhead camera feed stalls beyond the watchdog timeout, **Then** the watchdog commands zero throttle (`0%`) and neutral steering (`50%`) within `<= 50 ms`, enters `SAFETY_PAUSE`, and automatically resumes reverse driving only after `>= 4` consecutive distinct valid frames recover.
4. **Given** the car is reversing in `Live Overhead` mode, **When** the operator presses `SPACE` (`E-STOP`), **Then** the vehicle receives an immediate zero-throttle emergency stop (`<= 50 ms`) and remains strictly latched in `E_STOP` until explicitly cleared.

---

### User Story 4 - Reverse Run Telemetry, Video Recording & Post-Finish Export (Priority: P3)

After completing a reverse driving session (in `Simulator` or `Live Overhead` mode), the operator presses `Finish` (`ESC`) and downloads the run ZIP bundle. All exported artifacts accurately reflect that the run occurred in Reverse (`R`), enabling post-run analysis of reverse lap times, steering behavior, and cross-track error.

**Why this priority**: Quantitative post-run diagnostics (`telemetry.csv`, `summary.json`, `overlay_overhead.mp4`, `fpv_raw.mp4`) are essential for tuning physical reverse performance and verifying zero-regression benchmarks.

**Independent Test**: Run a reverse session with recording enabled, press `Finish`, download the ZIP bundle, and verify that `summary.json`, `summary.csv`, `telemetry.csv` (including `gear="R"` and signed negative `speed_pct`), and the recorded MP4 videos are complete, readable, and properly flushed.

**Acceptance Scenarios**:

1. **Given** a reverse run (`R`) has finished via `Finish` (`ESC`), **When** the operator downloads the exported ZIP archive, **Then** `summary.json` and `summary.csv` record `gear: "R"`, `telemetry.csv` includes a `gear` column populated with `"R"` and signed negative `speed_pct` values, and `overlay_overhead.mp4` displays the `R` gear badge in the HUD banner.
2. **Given** a forward run (`D`) is executed after a reverse run, **When** exported, **Then** all exported metadata and telemetry accurately record `gear: "D"` and positive `speed_pct` with zero cross-contamination.

---

### Edge Cases

- **Mid-drive gear shift attempt**: Clicking `D`/`R` or pressing `G` during `DRIVING` or `SAFETY_PAUSE` MUST be rejected without interrupting the active control loop or changing throttle sign.
- **Instant physical reverse engagement**: Because the physical RC car engages reverse immediately upon receiving negative throttle bytes (no brake double-tap), the reverse corner floor and live reverse speed cap MUST remain conservative by default so the car does not launch abruptly or spin out on start.
- **Rear-steer jackknife oscillation**: If a large heading error or tight hairpin causes aggressive steering in reverse, rear-steer Ackermann dynamics can rapidly amplify yaw error. Steering gain, lookahead distance, slew-rate damping, and curvature speed reduction MUST keep the vehicle bounded without limit-cycle divergence or cross-lane jumping.
- **Backwards car placement in Reverse**: Placing the car nose-first along the selected `CW`/`CCW` arrow while in `R` gear causes initial motion opposite to the arrow; the guard MUST ignore tiny stationary jitter (`< backwards_guard_dist_px`) and latch `E_STOP` cleanly once real backwards motion is confirmed.
- **Stationary `t = 0` heading lock in Reverse**: When starting from rest in `R`, the elongated car footprint gives an axis modulo `180°`; the controller MUST resolve the travel-direction vector along the selected `CW`/`CCW` centerline tangent (not the nose direction), and in live mode switch exclusively to multi-frame displacement heading once moving.
- **CCW lap counting in simulator**: Reversing or driving in `CCW` crosses the simulator's start/finish line in the opposite direction to `CW`; lap counting MUST work identically for both `CW` and `CCW` without modifying `src/simulator.py`.
- **Control authority & E-STOP isolation**: Switching gears or starting in `R` MUST respect `ControlAuthorityLock` (refusing to start if FPV Autonomous or Manual holds authority) and MUST never interfere with `E-STOP` or protected baseline FPV files.
- **Zero Forward (`D`) regression**: Switching back to `D` or running existing Forward tests (`D1–D31`, Referee `R1–R21`, and `main` `test_system.py`) MUST produce identical behavior and 100% passing results.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001 (Gear State & Default)**: The `Overhead Drive` system MUST support two discrete gears: `D` (Drive / Forward) and `R` (Reverse). Gear MUST always initialize to `D` on page load and on `connect()` in both `Simulator` and `Live Overhead` modes.
- **FR-002 (Gear Shift Safety Interlock)**: Changing gear (`D <-> R`) MUST be permitted **only** when the controller FSM is in `IDLE` or `E_STOP`. Any gear-change request received during `DRIVING` or `SAFETY_PAUSE` MUST be rejected with a clear user-facing status message, leaving the active gear unchanged.
- **FR-003 (Mechanical-Style Gear Shifter UI & Shortcut)**: The `#tab-overhead-drive` interface MUST integrate a vertical gated mechanical-style gear shifter with a tactile sliding lever knob and distinct illuminated detent slots for `D` (cool cyan/green glow) and `R` (amber/red `REV` warning glow), strictly preserving the existing single-screen `100vh` layout with zero vertical scrolling. A scoped keyboard shortcut `G` (active only when `Overhead Drive` is the visible tab and focus is not inside a text/select input) MUST toggle `D <-> R` under the same `IDLE`/`E_STOP` interlock and MUST be listed in the bottom keyboard shortcuts legend.
- **FR-004 (Unmistakable Reverse Visual & Telemetry Indicators)**: When gear `R` is active, the system MUST clearly indicate Reverse across: (a) the illuminated gear shifter, (b) the `SPEED` KPI card (`REV` badge and negative/reverse speed readout), (c) the overhead diagnostic video HUD banner (e.g., `OVERHEAD DRIVE | R | CW | ...`), and (d) all exported run records (`summary.json`, `summary.csv`, `telemetry.csv`).
- **FR-005 (Reverse Kinematics & Inverted Steering Sign)**: When driving in `R`, the controller MUST frame tracking along the vehicle's **rear travel direction** $\theta_{\text{travel}} = \text{wrap}(\theta_{\text{nose}} + \pi)$ and apply inverted Ackermann steering sign: turning the rear path clockwise/right on screen ($\alpha_{\text{travel}} > 0$) MUST command left front wheels (`wheel_pct < 50`), and turning the rear path counter-clockwise/left ($\alpha_{\text{travel}} < 0$) MUST command right front wheels (`wheel_pct > 50`). Outgoing throttle commands in `R` MUST be negative (`-speed_cap <= speed_pct <= 0.0`).
- **FR-006 (Reverse Travel-Heading Estimation)**:
  - At `t = 0` (stationary launch) and after `SAFETY_PAUSE` recovery, the controller MUST lock initial travel heading immediately by aligning the elongated overhead footprint axis with the local `CW` or `CCW` centerline tangent.
  - Once moving in `Live Overhead` mode, the controller MUST compute travel heading strictly from low-lag multi-frame displacement `atan2(dy, dx)` (ignoring noisy `axis_angle_rad`).
  - Once moving in `Simulator` mode, the controller MUST resolve the crisp footprint axis into the reverse travel hemisphere without lag.
- **FR-007 (Anti-Jackknife Reverse Stabilization & Latency Compensation)**: The controller MUST provide reverse-specific path-following stabilization (tailored reverse steering gain, lookahead distance, curvature slowdown, yaw-rate / slew-rate damping, and kinematic latency compensation using inverted reverse yaw rate $\omega = -(|v|/L)\tan(\delta)$) while preserving local progress-tracked path windowing to prevent cross-lane jumping on tight hairpins.
- **FR-008 (Reverse-Aware Backwards-Placement Guard)**: While in `R` gear, if initial cumulative displacement after launch moves opposite to the selected `CW`/`CCW` centerline tangent by `>= backwards_guard_dist_px`, the controller MUST immediately latch `E_STOP` and report a clear reverse-aware warning (e.g., `"Car moving opposite to selected direction in Reverse — rotate car 180° (rear-first) or flip CW/CCW"`).
- **FR-009 (Separate Per-Gear Tuning Profiles & Conservative Live Reverse Defaults)**: The system MUST maintain independent default tuning profiles for `(mode, gear)` combinations (`sim+D`, `sim+R`, `live+D`, `live+R`) so Forward (`D`) parameters are never altered by Reverse (`R`). Switching gear or mode MUST load the appropriate safe defaults and synchronize them to the UI sliders (`Defaults` button restores defaults for the currently active `(mode, gear)`). Live `R` defaults MUST be conservative (e.g., lower default `Speed Cap` and gentle `Steering Gain`) while remaining adjustable in `1%` steps via slider and `+/-` hotkeys.
- **FR-010 (Preserved Safety, Watchdog & Non-Flooding Actuation)**: All existing safety guarantees MUST apply identically in `R` gear: `20 ms` watchdog thread triggering `SAFETY_PAUSE` within `<= 50 ms` on `LOST` car or stale feed (`> watchdog_timeout_ms`), auto-resume only after `>= 4` consecutive distinct valid `frame_id`s, strictly latched `E_STOP` via `SPACE`/button (`<= 50 ms` UDP zero-throttle dispatch), exclusive `ControlAuthorityLock`, and distinct-frame non-flooding UDP dispatch (`~22 Hz`).
- **FR-011 (Closed-Loop Reverse Simulator Without Modifying `src/simulator.py`)**: `ClosedLoopOverheadSim` MUST support `gear="R"`, spawning the car rear-first along `CW` or `CCW`, simulating true negative-velocity Ackermann bicycle kinematics ($\dot{x} = v\cos\theta$, $\dot{y} = v\sin\theta$, $\dot{\theta} = (v/L)\tan(\delta)$ with `v <= 0`, first-order motor lag, servo slew/EMA/deadband, and `150 ms` FIFO command latency) inside `src/overhead_drive/closed_loop_sim.py` without modifying `src/simulator.py`, feeding rendered overhead frames through the real `OverheadVisionLayer`, accurately counting laps in both `CW` and `CCW`, and rendering the nose-mounted FPV PiP view showing the receding track.
- **FR-012 (Recording & Export Schema Extension)**: Recorded `telemetry.csv` MUST include a `gear` column (`"D"` or `"R"`) and signed `speed_pct` (negative in `R`, non-negative in `D`). `summary.json` and `summary.csv` MUST include the `gear` field. All existing export artifacts (`raw_overhead.mp4`, `overlay_overhead.mp4`, optional `fpv_raw.mp4`, `telemetry.csv`, `summary.json`, `summary.csv`) MUST package cleanly into the post-`Finish` ZIP download.
- **FR-013 (Hard Isolation & Zero-Regression Boundary)**: All implementation changes MUST remain on branch `v2-platform` with strictly **`0` diff** relative to `origin/main` in `src/vision_core.py`, `src/hardware/*`, and `src/simulator.py`. All existing baseline (`test_system.py`), Referee (`R1–R21`), and Forward Overhead Drive (`D1–D31`) tests MUST remain 100% passing.

### Key Entities

- **Gear (`"D"` | `"R"`)**: Discrete transmission mode governing throttle polarity (`+` in `D`, `-` in `R`), steering sign inversion, rear-first simulator spawn orientation, per-gear tuning profile selection, HUD/UI styling, and export metadata.
- **Per-Gear Drive Profile**: Mode- and gear-specific default parameter set (`speed_cap`, `corner_speed_floor` / `live_corner_floor`, `lookahead_px`, `min_lookahead_px`, `steering_gain`, `latency_comp_s`, slew/damping bounds) ensuring Forward `D` and Reverse `R` tuning remain decoupled.
- **Travel-Direction Pose**: Effective vehicle motion heading $\theta_{\text{travel}}$ aligned with the rear travel direction during `R` (and nose direction during `D`), fused from stationary footprint-axis tangent alignment at `t = 0` and multi-frame displacement during live motion.
- **Reverse Telemetry & Run Summary**: Extended run record capturing `gear` (`"D"`/`"R"`), signed `speed_pct`, physical `wheel_pct`, `cte_px`, `heading_rad`, lap count, LPM, and off-track count.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001 (Sim Reverse Benchmark — CW)**: In `ClosedLoopOverheadSim` with `gear="R"`, `direction="cw"`, `150 ms` FIFO command latency, lighting perturbations, and real `OverheadVisionLayer` perception, the car completes a 60-second run achieving **`>= 2.5 LPM`** with **`0` off-track events** and `0` unintended `E_STOP`s.
- **SC-002 (Sim Reverse Benchmark — CCW)**: Under the same 60-second closed-loop conditions with `gear="R"` and `direction="ccw"`, the car achieves **`>= 2.5 LPM`** with **`0` off-track events** and accurate `CCW` lap counting.
- **SC-003 (Reverse Steering Sign & Kinematics Verification)**: Automated unit tests verify that in `R` gear, positive rear-path heading error ($\alpha_{\text{travel}} > 0$, turn rear right) outputs `wheel_pct < 50`, negative error outputs `wheel_pct > 50`, throttle is strictly negative (`-speed_cap <= speed_pct <= 0`), and bicycle yaw rate matches $\dot{\theta} = (v/L)\tan(\delta)$ with `v < 0`.
- **SC-004 (Gear Interlock & Backwards-Guard Verification)**: Automated tests verify that (a) gear shift `D <-> R` succeeds in `IDLE` and `E_STOP` and is rejected in `DRIVING` and `SAFETY_PAUSE`, (b) default gear is always `D`, and (c) placing the car nose-first along the arrows in `R` latches `E_STOP` once reversed displacement exceeds `backwards_guard_dist_px` while ignoring small stationary jitter.
- **SC-005 (Safety & Latency Parity)**: Automated tests verify `SAFETY_PAUSE` within `<= 50 ms` on stale/lost feed, auto-resume only after `>= 4` distinct fresh frames, latched `E_STOP` within `<= 50 ms`, and zero UDP command flooding in `R` gear.
- **SC-006 (Export Completeness)**: Automated export tests verify that a finished `R` run produces a valid ZIP containing `summary.json` (`gear="R"`), `summary.csv`, `telemetry.csv` (with `gear="R"` and negative `speed_pct`), and readable `raw_overhead.mp4` and `overlay_overhead.mp4`.
- **SC-007 (Single-Screen Cockpit Ergonomics)**: The updated `#tab-overhead-drive` layout with the integrated mechanical `D`/`R` gear shifter fits cleanly within a `100vh` desktop viewport with zero vertical scrolling.
- **SC-008 (Zero Regression & Protected Files)**: `git diff origin/main -- src/vision_core.py src/hardware src/simulator.py` is empty (`0` diff), Forward `D` closed-loop benchmark (`D4 >= 4.0 LPM`, `0` exits) passes unchanged, and 100% of existing + new tests pass via `python -m unittest discover -s tests -v`.

## Assumptions

- **Hardware Reverse Behavior**: Confirmed by read-only audit of `src/hardware/car_control.py` and `src/hardware/car_config.py` that `CarController.drive(throttle_pct, steering_pct)` natively accepts negative `throttle_pct` in `[-100.0, 0.0]`, mapping linearly from `0x80` (`128`, stop) down to `0x00` (`0`, full reverse) with `throttle_deadzone_raw = 0`, immediate engagement (no double-tap brake sequence), and full command-age watchdog (`0.50s`) and `_estop_latched` protection.
- **Simulator Reverse Physics**: Confirmed by read-only audit of `src/simulator.py` that `RCVehicle.update()` clips `speed_pct` to `[0.0, 100.0]` and `TrackEnvironment.check_state()` counts laps in `CW` only. Therefore, reverse kinematics and bidirectional `CW`/`CCW` lap counting for the overhead simulator will be implemented cleanly inside `src/overhead_drive/closed_loop_sim.py` without modifying `src/simulator.py`.
- **Steering Gauge Convention in Reverse**: The `STEERING` KPI gauge and `telemetry.csv` `wheel_pct` column report the actual physical front-wheel steering command (`0% = full left, 50% = straight, 100% = full right`) sent to the servo, so operator debugging and hardware telemetry remain directly comparable.
- **Conservative Live Reverse Defaults**: Initial live `R` defaults will start conservatively (e.g., `speed_cap = 14%`, `live_corner_floor = 12%`, gentler `steering_gain`) and can be tuned in `1%` steps via the `Speed Cap` slider or `+/-` shortcuts during physical testing.
- **Scope Boundary**: Solo vehicle reverse track-following only. Autonomous reverse parking, obstacle avoidance/overtaking, pedestrian AEB, and multi-car head-to-head reverse racing remain out of scope for Issue `#4` (tracked under separate GitHub Issues).
