---
description: "Wave-ordered implementation tasks for Issue #4: Overhead Autonomous Driving in Reverse"
---

# Tasks: Overhead Autonomous Driving in Reverse

**Input**: Design documents from `specs/003-overhead-reverse-driving/`
**Prerequisites**: `plan.md`, `spec.md`, `research.md`, `data-model.md`, `contracts/reverse-drive-contract.md`, `quickstart.md`
**Branch**: `v2-platform` (GitHub Issue `#4`)
**Protected Files (`0` diff vs `origin/main`)**: `src/vision_core.py`, `src/hardware/*`, `src/simulator.py`

## Format: `[ID] [P?] [Story?] Description`

- **[P]**: Can run in parallel (different files, no dependencies on incomplete tasks)
- **[Story]**: Maps to User Stories in `spec.md` (`[US1]` Closed-Loop Reverse Sim, `[US2]` Mechanical Gear Shifter & Interlocks, `[US3]` Live Physical Reverse & Safety, `[US4]` Reverse Telemetry & Export)

---

## Wave 1: Core Reverse Control, Sim Physics & Benchmarks (`D32–D35`)

**Goal**: Implement reverse travel-direction Pure-Pursuit control with anti-jackknife stabilization and reverse closed-loop tight-hairpin simulation (`CW` and `CCW`, `150 ms` latency, real `OverheadVisionLayer`) without touching `src/simulator.py`, and verify `>= 2.5 LPM` with `0` off-track exits in automated tests.

**Independent Test**: Run `python -m unittest tests.test_overhead_drive -v` and confirm `D1–D35` pass (`D4 >= 4.0 LPM` forward unchanged; `D33/D34 >= 2.5 LPM` reverse in both `CW` and `CCW` with `0` off-track).

### Phase 1: Foundational Contracts (Wave 1)

- [x] T001 Extend `OverheadDriveConfig.gear`, `DriveControlOutput.gear`, `DriveControlOutput.speed_pct`, `DriveOverlayHint.gear`, and `OverheadDriveState.gear` with `"D" | "R"` normalization (default `"D"`) per `data-model.md` in `src/overhead_drive/types.py`

### Phase 2: User Story 1 & Core Reverse Controller (Wave 1)

- [x] T002 [US1] Implement reverse travel-direction framing, inverted Ackermann steering (`alpha_travel > 0 -> wheel_pct < 50`), inverted kinematic latency compensation (`omega = -(|v|/L)*tan(delta)`), anti-jackknife damping (tighter reverse slew limit, pre-hairpin curvature slowdown, heading-rate damping), signed negative throttle clamping (`-speed_cap <= speed_pct <= 0.0` per `data-model.md` `DriveControlOutput.speed_pct`), reverse-aware backwards-placement guard (`BACKWARDS_WARNING_REV`), and `IDLE`/`E_STOP`-only gear-change interlock in `src/overhead_drive/controller.py`
- [x] T003 [P] [US1] Add `gear="D"|"R"` rear-first spawning, zero-diff negative-velocity Ackermann bicycle kinematics helper (`_step_reverse_kinematics`, keeping `src/simulator.py` untouched), and bidirectional (`CW`/`CCW`) lap counting in `src/overhead_drive/closed_loop_sim.py`
- [x] T004 [US1] Add unit test `D32` verifying reverse steering sign (`alpha > 0 -> wheel < 50`, `alpha < 0 -> wheel > 50`), negative throttle clamping, and inverted bicycle yaw rate (`v < 0`) in `tests/test_overhead_drive.py`
- [x] T005 [US1] Add closed-loop benchmark tests `D33` (`R` + `CW`) and `D34` (`R` + `CCW`) verifying 60-second runs at `150 ms` FIFO latency through real `OverheadVisionLayer` achieve `>= 2.5 LPM` with `0` off-track events and `0` unintended stops in `tests/test_overhead_drive.py`
- [x] T006 [US3] Add test `D35` verifying reverse backwards-placement guard (ignores small jitter `< backwards_guard_dist_px`, latches `E_STOP` with reverse warning when nose-first along arrows) and controller gear-change interlock in `tests/test_overhead_drive.py`

**Wave 1 Checkpoint**: STOP and verify `D1–D35` + full regression suite pass and `git diff origin/main -- src/vision_core.py src/hardware src/simulator.py` is empty before starting Wave 2.

---

## Wave 2: Service Profiles, Safety Parity, Worker HUD, Mechanical Shifter UI & Export/Regression Tests (`D36–D39`)

**Goal**: Wire per-`(mode, gear)` profiles, service/API gear interlocks, `Reset` gear preservation, live overhead HUD `[REV]` banner, tactile vertical gated mechanical `D`/`R` gear shifter inside `#tab-overhead-drive` (`100vh`, zero vertical scrolling), backward-compatible `gear` telemetry/export, and full safety/export/regression tests.

**Independent Test**: Run `python -m unittest discover -s tests -v` (`100%` green across all `142` existing tests + `D32–D39`), verify `0` diff on protected files, and inspect `#tab-overhead-drive` in browser (`100vh`, zero scroll).

### Phase 3: Service, Router & Worker HUD (User Stories 2, 3, 4)

- [x] T007 [US2] Implement `_profile_defaults(mode, gear)` for `sim+D`, `sim+R`, `live+D`, and `live+R` per `data-model.md`, enforce default `gear="D"` on `connect()`, enforce `IDLE`/`E_STOP`-only gear shifting with clear rejection message, preserve active `gear` across `reset()`, and render `D`/`R` + amber/red `[REV]` badge in `render_sim_drive_overlay()` and `DriveOverlayHint` in `src/overhead_drive/service.py`
- [x] T008 [US4] Append `gear` as the final column in `TELEMETRY_CSV_HEADER` (`telemetry.csv`) and `summary.csv`, include `"gear"` in `summary.json`, and record signed `speed_pct` in `src/overhead_drive/service.py`
- [x] T009 [P] [US2] Surface gear-shift interlock rejection (`ok: false, rejected: true, message`) cleanly from `POST /api/overhead_drive/config` per `contracts/reverse-drive-contract.md` in `src/overhead_drive/router.py`
- [x] T010 [P] [US2] Update `_draw_drive_overlay()` to render `OVERHEAD DRIVE | R | CW | ...` with distinct amber/red `[REV]` badge styling when `gear == "R"` in `src/referee/worker.py`

### Phase 4: Mechanical Gear Shifter UI & Cockpit Ergonomics (User Story 2)

- [x] T011 [US2] Add the compact vertical gated mechanical-style `D`/`R` gear shifter widget (sliding metallic knob, cyan/emerald glow for `D`, amber/red `REV` warning glow for `R`, locked state during `DRIVING`/`SAFETY_PAUSE`) inside `#tab-overhead-drive`, strictly preserving `100vh` single-screen layout with zero vertical scrolling in `src/app.py`
- [x] T012 [US2] Wire cockpit reverse UX and shortcuts in `#tab-overhead-drive` in `src/app.py`:
  - Use `Math.abs(speed_pct)` for the `SPEED` SVG speedometer needle angle in `R` while displaying signed `-X.X% / Cap%` readout and amber/red `REV` badge.
  - Synchronize UI sliders (`Speed Cap`, `Lookahead`, `Steering Gain`, `Sim Latency`) immediately whenever gear shifts via shifter click or scoped `G` hotkey, and make the `Defaults` button restore the active `(mode, gear)` profile defaults.
  - Add scoped `G` hotkey (active only when `#tab-overhead-drive` is visible and not focused on inputs) and update the bottom keyboard shortcuts legend with `G Gear (D/R)`.

### Phase 5: Integration, Safety, Export & Final Regression Gate (Wave 2)

- [x] T013 [US2] Add test `D36` verifying service/API gear interlock (`IDLE`/`E_STOP` allowed, `DRIVING`/`SAFETY_PAUSE` rejected), default `D` on `connect()`, active gear preserved across `reset()`, and clean per-`(mode, gear)` profile switching in `tests/test_overhead_drive.py`
- [x] T014 [US3] Add test `D37` verifying `SAFETY_PAUSE` (`<= 50 ms`), distinct `frame_id` auto-resume (`>= 4` frames), latched `E_STOP` (`<= 50 ms`), and non-flooding distinct-frame UDP dispatch in `R` gear in `tests/test_overhead_drive.py`
- [x] T015 [US4] Add test `D38` verifying post-`Finish` reverse ZIP export contains `summary.json` (`gear="R"`), `summary.csv` (`gear="R"`), `telemetry.csv` (`gear="R"` + negative `speed_pct`), and readable `raw_overhead.mp4` & `overlay_overhead.mp4` in `tests/test_overhead_drive.py`
- [x] T016 [US2] Add test `D39` verifying zero Forward `D` regression after `D -> R -> D` cycles and `#tab-overhead-drive` HTML/JS contract checks (mechanical shifter IDs, `G` shortcut, `REV` indicator, `Math.abs` speedometer needle handling) in `tests/test_overhead_drive.py`
- [x] T017 Run final verification gate: `python -m unittest discover -s tests -v` (`100%` green across all existing `142` tests + `D32–D39`) and confirm `git diff origin/main -- src/vision_core.py src/hardware src/simulator.py` is strictly empty (`0` diff)

---

## Dependencies & Execution Order

- **Wave 1 (`T001–T006`)**: `T001` blocks `T002` and `T003` (which can run in parallel), followed by `T004–T006` and the Wave 1 checkpoint.
- **Wave 2 (`T007–T017`)**: Depends on Wave 1 passing. `T007` + `T008` (`service.py`), `T009` (`router.py`), and `T010` (`worker.py`) can be parallelized across files; `T011–T012` (`src/app.py`) follow the API/status contract; `T013–T016` validate Wave 2; `T017` is the final regression and protected-file gate.
