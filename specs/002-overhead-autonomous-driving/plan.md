# Implementation Plan: Overhead Autonomous Driving

**Branch**: `v2-platform` | **Date**: 2026-12-20 | **Spec**: [spec.md](./spec.md)

**Input**: Feature specification from `/specs/002-overhead-autonomous-driving/spec.md` (GitHub Issue `#3`)

## Summary

Implement autonomous solo track-following driven purely from the overhead camera feed (`>= 4.0 LPM`, `0` off-track exits on tight-hairpin tracks) while keeping `src/vision_core.py` and `src/hardware/*` completely unmodified (`0` diff). The design reuses the existing isolated `OverheadVisionLayer` and single USB camera handle from Issue #2, places a platform-wide `ControlAuthorityLock`, a latency-compensated curvature-aware Pure-Pursuit controller, and an independent fast `<= 50 ms` safety watchdog (`SAFETY_PAUSE` vs. latched `E_STOP`) in the main process, validates everything first in a closed-loop tight-hairpin overhead simulator (`ClosedLoopOverheadSim` reusing `src/simulator.py` kinematics & tracks), exposes a dedicated single-screen `Overhead Drive` dashboard tab (`100vh`) with pre-launch `CW`/`CCW` arrows and familiar Wheels & Speed HUD, and adds optional passive raw FPV video recording (`fpv_raw.mp4`) synchronized with Overhead Smart Referee exports.

## Technical Context

**Language/Version**: Python 3.12 (Windows)  
**Primary Dependencies**: Existing repo stack only (`opencv-python`, `numpy`, `fastapi`, `uvicorn`, `pydantic`) — zero new pip dependencies  
**Storage**: Gitignored local run artifacts under `runs/referee/<race_id>/` (when paired with Referee) or `runs/overhead_drive/<run_id>/` (standalone)  
**Testing**: `python -m unittest discover -s tests -v` (`tests/test_system.py` + `tests/test_referee.py` + new `tests/test_overhead_drive.py`)  
**Target Platform**: Standard CPU-only Windows laptop + Tech FPV WiFi RC Car (UDP `172.16.11.1:23458` at 40 Hz, RTSP `ch00_1`) + USB overhead webcam  
**Project Type**: Local real-time robotics & FastAPI web dashboard  
**Performance Goals**: `>= 4.0 LPM` with `0` off-track exits on tight-hairpin track under `100–200 ms` latency; `<= 50 ms` watchdog stop latency; `>= 20 FPS` overhead vision on CPU  
**Constraints**: `0` diff in `src/vision_core.py` and `src/hardware/*`; single USB camera owner (no duplicate capture); exclusive `ControlAuthorityLock`; single-screen `100vh` `Overhead Drive` tab with zero vertical scrolling  
**Scale/Scope**: Solo car forward track-following only (Issue `#3`); reverse (`#4`), pedestrians (`#5`), parking (`#7`), overtaking (`#8`), and car-following (`#9`) are out of scope

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

- **Principle I (Strict Separation from Main FPV Baseline)**: PASS — New package `src/overhead_drive/` with FastAPI `APIRouter`; `0` diff in `src/vision_core.py`, `src/hardware/*`, `src/simulator.py`, `run_sim.py`, `run_video.py`. Minimal modular edits to `src/app.py` (mount router, hook `ControlAuthorityLock`, add `#tab-overhead-drive`) and additive `axis_angle_rad` + optional `drive_overlay` hint in `src/referee/`.
- **Principle II (Single Control Authority & Fail-Safe Priority)**: PASS — Platform-wide `ControlAuthorityLock` enforces at most one active driver (`OVERHEAD_AUTO` XOR `FPV_AUTO` XOR `FPV_MANUAL`). Independent `20 ms` watchdog enforces `<= 50 ms` stop reaction for `SAFETY_PAUSE` and strictly latched `E_STOP`. Referee remains strictly passive.
- **Principle III (CPU-Only Real-Time Isolation)**: PASS — Overhead vision remains in the isolated `spawn` worker (`BELOW_NORMAL_PRIORITY_CLASS`). Optional `PassiveFpvRecorder` runs on its own background daemon thread with zero `vision_core.py` calls and clean teardown in FastAPI `lifespan`/`atexit`.
- **Principle IV (Simulation-First Verification & Regression Gates)**: PASS — `ClosedLoopOverheadSim` (tight-hairpin track + `100–200 ms` latency + lighting perturbations) is built and verified via `tests/test_overhead_drive.py` (`D1–D10`) before live hardware runs, alongside all 87 existing tests.
- **Principle V (Simplicity, Modularity & Documentation Hygiene)**: PASS — Zero new dependencies, clean KISS separation, concise English docs and code, `runs/` and `profiles/` remain gitignored.

## Project Structure

### Documentation (this feature)

```text
specs/002-overhead-autonomous-driving/
├── plan.md                        # This file
├── research.md                    # Phase 0 architecture & control research
├── data-model.md                  # Entities, config, and two-tier FSM
├── quickstart.md                  # Verification & operator runbook
├── contracts/
│   └── control-and-api.md         # IPC, REST API, authority lock, and export contracts
├── checklists/
│   └── requirements.md            # 16/16 specification quality checklist
└── tasks.md                       # Generated next via /speckit-tasks
```

### Source Code (repository root)

```text
src/
├── overhead_drive/                # NEW dedicated package for Issue #3
│   ├── __init__.py                # Public exports
│   ├── types.py                   # OverheadDriveConfig, OverheadDriveState, DriveOverlayHint
│   ├── authority.py               # Thread-safe ControlAuthorityLock (NONE|FPV_AUTO|FPV_MANUAL|OVERHEAD_AUTO)
│   ├── controller.py              # Instant-heading Pure-Pursuit, latency comp, hairpin speed mod, backwards guard
│   ├── closed_loop_sim.py         # Tight-hairpin overhead sim reusing src/simulator.py RCVehicle & TrackEnvironment
│   ├── fpv_recorder.py            # Optional non-blocking passive RTSP -> fpv_raw.mp4 recorder (no vision_core)
│   ├── service.py                 # Main-process control loop, 20ms watchdog (SAFETY_PAUSE vs E_STOP), sim/live runner
│   └── router.py                  # FastAPI APIRouter (/api/overhead_drive/*, /overhead_drive/video_feed)
├── referee/                       # MINIMAL additive extensions (preserving all R1-R20 tests)
│   ├── types.py                   # Add optional axis_angle_rad on CarDetection/CarPose
│   ├── detector_tracker.py        # Compute elongated contour principal axis_angle_rad via minAreaRect
│   └── worker.py                  # Accept compact set_drive_overlay hint to render CW/CCW arrows & steering arc
├── app.py                         # Mount overhead_drive_router, hook ControlAuthorityLock, add 100vh Overhead Drive tab
├── vision_core.py                 # UNTOUCHED (0 diff)
├── simulator.py                   # UNTOUCHED (0 diff — reused read-only by closed_loop_sim.py)
└── hardware/                      # UNTOUCHED (0 diff)

tests/
├── test_system.py                 # UNTOUCHED (66 baseline tests)
├── test_referee.py                # UNTOUCHED (21 referee tests R1-R20)
└── test_overhead_drive.py         # NEW automated verification suite (D1-D10)
```

**Structure Decision**: Dedicated `src/overhead_drive/` package cleanly separates active overhead vehicle actuation, control arbitration, and closed-loop simulation from the passive `src/referee/` observer package and the untouched `src/vision_core.py` FPV baseline, while reusing `OverheadVisionLayer` and `src/simulator.py` with zero code duplication.

## Complexity Tracking

No constitution violations; zero entries required.
