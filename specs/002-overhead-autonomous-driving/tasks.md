# Tasks: Overhead Autonomous Driving (Issue #3)

**Input**: Design documents from `/specs/002-overhead-autonomous-driving/` (`spec.md`, `plan.md`, `research.md`, `data-model.md`, `contracts/control-and-api.md`)  
**Branch**: `v2-platform` (Zero modifications to `src/vision_core.py`, `src/hardware/*`, and `src/simulator.py`)  
**Test Command**: `python -m unittest discover -s tests -v`

---

## Wave 1: Foundations, Core Controller & Closed-Loop Tight-Hairpin Simulator (Priority: P1)

**Goal**: Deliver the normalized car long-axis feature, platform control-authority lock, Pure-Pursuit controller with canonical `CW`/`CCW` winding & backwards guard, and isotropic closed-loop tight-hairpin simulator verified end-to-end (`>= 4.0 LPM`, `0` off-track exits).

- [x] **T001** Extend `CarDetection` and `CarPose` in `src/referee/types.py` with additive `axis_angle_rad: Optional[float] = None` (default `None`, backward-compatible with all `R1–R20` tests).
- [x] **T002** Compute elongated foreground contour principal axis `axis_angle_rad` in `src/referee/detector_tracker.py` via `cv2.minAreaRect`, explicitly normalizing to the longer edge (`if w < h: angle_deg += 90.0`, wrapped to `[0, pi)`) when aspect ratio `>= 1.25`.
- [x] **T003** Create `src/overhead_drive/__init__.py` and `src/overhead_drive/types.py` defining `OverheadDriveConfig`, `OverheadDriveState`, and `DriveOverlayHint`.
- [x] **T004** Implement thread-safe `ControlAuthorityLock` (`NONE | FPV_AUTO | FPV_MANUAL | OVERHEAD_AUTO`) in `src/overhead_drive/authority.py` supporting lock retention during `SAFETY_PAUSE`, clean release on `disconnect`/`IDLE`/`E_STOP`, and universal E-STOP bypass.
- [x] **T005** Implement `OverheadPurePursuitController` in `src/overhead_drive/controller.py` with:
  - Shoelace signed-area canonicalization of `centerline_waypoints` to screen-space **CW** (reversing only when `direction == "ccw"`).
  - Instant `t = 0` stationary heading lock aligning `axis_angle_rad` with local `CW`/`CCW` tangent (fallback to tangent when circular).
  - Distinct `frame_id`-gated circular EMA velocity-heading fusion (`speed >= 15 px/s`).
  - Noise-safe backwards-placement guard (`>= 10 px` cumulative net displacement from launch -> `dot < -0.35` latches `E_STOP` with exact warning).
  - Kinematic latency compensation (`latency_comp_s + frame_age`) and curvature-aware lookahead bounding & speed modulation strictly clamped `<= speed_cap`.
- [x] **T006** Implement `ClosedLoopOverheadSim` in `src/overhead_drive/closed_loop_sim.py` reusing `RCVehicle`, `VehicleConfig`, and `TrackEnvironment` from `src/simulator.py` (read-only) with:
  - Strictly **isotropic 1:1 scaling** (centered/letterboxed `2000×2000` tight-hairpin mat inside `640×360` with `>= 14%` padding).
  - Configurable FIFO command-latency buffer (`100–200 ms`), room-lighting/shadow perturbations, optional ArUco corner markers, and off-track / lap counters.
  - Direct integration feeding rendered overhead frames into the real `OverheadVisionLayer`.
- [x] **T007** Create `tests/test_overhead_drive.py` with unit & closed-loop simulation tests:
  - **D1**: Canonical `CW`/`CCW` Shoelace winding & verified Y-down image-space left/right steering sign against `RCVehicle` `wheel_pct` (`50 = straight`, `> 50 = right`, `< 50 = left`).
  - **D2**: `cv2.minAreaRect` long-axis normalization across `0°..180°` (zero 90° flips) & instant `t = 0` stationary heading lock (`CW` & `CCW`).
  - **D3**: Noise-safe backwards-placement guard (2 px jitter never triggers; true `>= 10 px` backwards launch latches `E_STOP`).
  - **D4**: Closed-loop tight-hairpin overhead simulation (real `OverheadVisionLayer` + `150 ms` latency + lighting perturbations) sustaining **`>= 4.0 LPM`** with **`0` off-track exits**.
  - **D5**: `ControlAuthorityLock` exclusivity & `SAFETY_PAUSE` lock-retention unit tests.
- [x] **T008** Run Wave 1 verification (`python -m unittest discover -s tests -v`) confirming all 87 existing tests + `D1–D5` pass with `0` diff in `src/vision_core.py`, `src/hardware/*`, and `src/simulator.py`.

---

## Wave 2: Main-Process Service, Watchdog, Live Hardware & Dedicated `Overhead Drive` Tab (Priority: P2–P3)

**Goal**: Wire the 50 Hz main-process driving service, independent 20 ms watchdog (`SAFETY_PAUSE` vs. latched `E_STOP`), live `CarController` integration, exclusive control lock in `src/app.py`, and the dedicated single-screen `100vh` **`Overhead Drive`** tab.

- [x] **T009** Extend `src/referee/worker.py` (minimal additive changes):
  - Support compact `set_drive_overlay` command (`direction`, `fsm_state`, `heading_rad`, `lookahead_point`, `planned_arc`, `show_arrows`) rendered on the top-down view, and clear cleanly when `None`.
  - Expose `active_export_dir` in `RefereeSnapshot` / status while a referee race is recording.
- [x] **T010** Implement `OverheadDriveService` in `src/overhead_drive/service.py`:
  - 50 Hz main-process control loop consuming `OverheadWorldState` from `RefereeProcessManager.get_world_state()` (live mode) or `ClosedLoopOverheadSim` (sim mode).
  - Independent `20 ms` watchdog timer (`<= 50 ms` reaction): auto-triggers `SAFETY_PAUSE` on `LOST` or stale feed (`> 250–300 ms`), auto-resumes `DRIVING` only after `>= 4` newly arriving distinct `frame_id`s report `TRACKING`; strictly latches `E_STOP` on `SPACE`/button/missing calibration/backwards guard until manual clear.
  - Sends `throttle=0, steer=50` on stop, retains `OVERHEAD_AUTO` lock in `SAFETY_PAUSE`, releases lock on `disconnect`/`IDLE`/`E_STOP`, and sends `set_drive_overlay(None)` on disconnect.
  - Diagnostic overlay renderer for closed-loop sim `/overhead_drive/video_feed` (track mask, borders, centerline + pre-launch `CW`/`CCW` arrows, car footprint + heading arrow, lookahead target + planned steering arc, state badge).
- [x] **T011** Implement FastAPI `APIRouter` in `src/overhead_drive/router.py` exposing `/api/overhead_drive/status`, `/connect`, `/disconnect`, `/start`, `/estop`, `/clear_estop`, `/reset`, `/config`, and `/overhead_drive/video_feed`.
- [x] **T012** Integrate into `src/app.py`:
  - Mount `overhead_drive_router` and register clean shutdown in `_lifespan`.
  - Enforce `ControlAuthorityLock` across ALL FPV autonomous and manual endpoints (`/api/start`, `/ws/manual`, manual drive endpoints) while keeping universal E-STOP always allowed.
  - Add dedicated top-level **`Overhead Drive`** tab (`#tab-overhead-drive`) in a clean `100vh` single-screen layout (zero vertical scrolling): mode selector (`Closed-Loop Tight-Hairpin Sim` / `Live Overhead Camera (Shared)`), `Connect`/`Disconnect`, `Start Drive`/`E-STOP (SPACE)`/`Clear E-STOP`/`Reset`, `CW`/`CCW` direction toggle, compact calibration-readiness indicator with 1-click jump to `Overhead Referee -> Calibration`, familiar FPV-style **Wheels & Speed HUD** (SVG steering wheel, speed gauge, latency/FPS, state badge), live sliders (`Speed Cap`, `Lookahead`, `Steering Gain`), `Record FPV Video` toggle (default OFF), and safely scoped `SPACE` hotkey (active only on `Overhead Drive`, ignores text inputs, prevents scroll & button double-trigger).
- [x] **T013** Add integration tests **D6–D8** in `tests/test_overhead_drive.py`:
  - **D6**: Independent watchdog `<= 50 ms` stop latency, distinct `frame_id` gating (50 Hz loop does not double-count cached frames), `SAFETY_PAUSE` auto-resume after `>= 4` distinct fresh frames, and strictly latched `E_STOP` immunity to auto-resume.
  - **D7**: Exclusive `ControlAuthorityLock` enforcement across `/api/start`, `/ws/manual`, and `/api/overhead_drive/start` (plus universal E-STOP and overlay cleanup on disconnect).
  - **D8**: FastAPI `/api/overhead_drive/*` lifecycle & `#tab-overhead-drive` HTML/UI presence.
- [x] **T014** Run Wave 2 verification (`python -m unittest discover -s tests -v`) confirming all 87 existing tests + `D1–D8` pass.

---

## Wave 3: Optional Passive FPV Recording & Parallel Referee Export (Priority: P4)

**Goal**: Add non-blocking passive raw FPV recording (`fpv_raw.mp4`) with zero `vision_core.py` calls and crash-safe finalization inside parallel Overhead Smart Referee ZIP bundles.

- [x] **T015** Implement `PassiveFpvRecorder` in `src/overhead_drive/fpv_recorder.py`:
  - Lightweight background daemon thread reading raw frames from RTSP (`cv2.CAP_FFMPEG`, zero `vision_core.py` imports) to `fpv_raw.mp4`.
  - Graceful non-fatal handling if FPV stream is offline or disconnects mid-run (logs status note, never triggers `SAFETY_PAUSE`/`E_STOP`).
  - Clean `stop_and_flush()` closing `cv2.VideoWriter` and `cv2.VideoCapture`.
- [x] **T016** Wire `PassiveFpvRecorder` into `OverheadDriveService` and `src/referee/router.py`:
  - When `record_fpv_video == True` and a Referee race is active, target `active_export_dir / "fpv_raw.mp4"`; otherwise target gitignored `runs/overhead_drive/<run_id>/fpv_raw.mp4`.
  - Flush and close `PassiveFpvRecorder` automatically when the referee race finishes AND invoke a pre-ZIP flush guard in `GET /api/referee/exports/{race_id}/download` so `fpv_raw.mp4` is always valid and playable inside the ZIP.
- [x] **T017** Add tests **D9–D10** in `tests/test_overhead_drive.py`:
  - **D9**: `PassiveFpvRecorder` non-fatal behavior on unavailable RTSP + zero impact on overhead driving loop.
  - **D10**: Synchronized Referee + `PassiveFpvRecorder` export producing a valid, playable `fpv_raw.mp4` bundled inside `GET /api/referee/exports/{race_id}/download`.

---

## Wave 4: Final Regression & Boundary Gate

- [x] **T018** Verify `git diff --stat src/vision_core.py src/hardware src/simulator.py` is strictly empty (`0` diff), and confirm `runs/` and `profiles/` remain untracked/gitignored.
- [x] **T019** Run full regression suite (`python -m unittest discover -s tests -v`) confirming all 66 `main` tests + `R1–R20` + `D1–D10` pass with zero failures.
- [x] **T020** Stop before committing/pushing for live browser & simulator QA verification.
