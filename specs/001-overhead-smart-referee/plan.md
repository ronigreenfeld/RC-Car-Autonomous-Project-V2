# Implementation Plan: Overhead Smart Referee Completion

**Branch**: `v2-platform` (spec directory: `specs/001-overhead-smart-referee`, GitHub Issue `#2`) | **Date**: 2026-12-18 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `/specs/001-overhead-smart-referee/spec.md`

---

## Summary

Evolve the existing `src/referee/` foundation and `Overhead Referee` tab in `src/app.py` to close GitHub Issue `#2` with zero regressions to `main` FPV driving (`src/vision_core.py` untouched). The plan splits `src/referee/` cleanly into a **Shared Overhead Vision & Map Layer** (emitting a read-only `OverheadWorldState` with ordered track centerline waypoints and car poses reusable by upcoming overhead autonomous driving in `#3`/`#4`) and a **Referee Logic Layer** consumer (Solo stickerless & Head-to-Head roof-sticker judging, non-jittering LPM, extensible typed off-track fouls, and isolated low-priority `raw_overhead.mp4` / `overlay_overhead.mp4` / `JSON` / `CSV` export under `runs/referee/`), while adding optional auto-calibration helpers (4-corner `DICT_4X4_50` ArUco, closed-border + dashed-line auto track mask, and auto-placed sectors from the virtual Start/Finish line) with mandatory manual fallback at every step and non-blocking Windows USB camera discovery.

---

## Technical Context

**Language/Version**: Python 3.12  
**Primary Dependencies**: `opencv-python` (5.0.0, includes `cv2.aruco` with `DICT_4X4_50`), `numpy`, `fastapi`, `uvicorn`, `imageio-ffmpeg` (existing `requirements.txt` — zero new dependencies)  
**Storage**: Local gitignored filesystem — reusable track profiles under `profiles/referee/<name>/` (`JSON` + `PNG`) and exported race bundles under `runs/referee/<race_id>/` (`summary.json`, `summary.csv`, `raw_overhead.mp4`, `overlay_overhead.mp4`)  
**Testing**: Python `unittest` (`python -m unittest discover -s tests -v`), covering all 66 baseline FPV tests (`tests/test_system.py`) and extended overhead referee tests (`tests/test_referee.py`)  
**Target Platform**: Standard Windows CPU-only laptop (no GPU/CUDA) with integrated + external USB webcams  
**Project Type**: Local real-time computer vision & FastAPI web application (`src/app.py` + isolated `multiprocessing` referee worker)  
**Performance Goals**: Overhead referee `>= 18–22 FPS` at `640×360` with active recording; zero measurable latency impact on `< 5 ms` FPV driving loop; USB camera discovery `< 500 ms` non-blocking; profile reload `< 5 s`  
**Constraints**: Strictly passive referee (zero `CarController` writes); `src/vision_core.py` `0` diff; `runs/` and `profiles/` gitignored; stay on `v2-platform` without creating new Git branches  
**Scale/Scope**: 1–2 simultaneous RC cars (`Solo` and `Head-to-Head`), 1 overhead camera source at a time, single-operator local web UI

---

## Constitution Check

*GATE: Evaluated pre-design and re-verified post-design against `.specify/memory/constitution.md` (v1.0.0).*

| Principle | Gate Status | Compliance Details |
| :--- | :--- | :--- |
| **I. Strict Separation from Main FPV Baseline** | **PASS** | All new logic lives inside `src/referee/` and `tools/generate_aruco_corners.py`. `src/vision_core.py` and `src/hardware/*` remain 100% untouched (`0` diff). Changes in `src/app.py` are strictly scoped to the existing `#tab-referee` UI panel. |
| **II. Single Control Authority & Fail-Safe Priority** | **PASS** | Referee remains 100% passive with zero imports or calls to `CarController`. Emits read-only `OverheadWorldState` so future overhead controllers (`#3`, `#4`) consume vision cleanly via a separate single-owner control arbitrator. |
| **III. CPU-Only Real-Time Isolation** | **PASS** | All vision, ArUco, auto-mask, centerline extraction, tracking, JPEG encoding, and MP4/JSON/CSV recording run inside the isolated `spawn` worker (`BELOW_NORMAL_PRIORITY_CLASS`) with a bounded non-blocking recorder queue (`maxsize=30`, drop-on-full). Clean teardown in `lifespan` and `atexit`. |
| **IV. Simulation-First Verification & Regression Gates** | **PASS** | Every new capability (Solo LPM, ArUco auto-corners, auto-mask + centerline + auto-sectors, typed off-track fouls, isolated export) will be verified via `SyntheticOverheadSource` and `tests/test_referee.py` alongside all 66 `tests/test_system.py` baseline tests. |
| **V. Simplicity, Modularity & Documentation Hygiene** | **PASS** | Zero new pip dependencies (`cv2.aruco` and `imageio-ffmpeg` are already installed); clean two-layer separation; concise English docs and contracts. |

**Post-Design Gate Verdict**: **ALL GATES PASS (0 violations).**

---

## Project Structure

### Documentation (this feature)

```text
specs/001-overhead-smart-referee/
├── plan.md                              # This file (/speckit-plan output)
├── research.md                          # Phase 0 architecture & algorithm decisions
├── data-model.md                        # Phase 1 entities, OverheadWorldState & state transitions
├── quickstart.md                        # Phase 1 end-to-end validation guide
├── contracts/
│   └── world-state-and-api.md           # Shared vision contract, /api/referee/* & export schema
├── checklists/
│   └── requirements.md                  # Spec quality checklist (16/16 passing)
└── tasks.md                             # Phase 2 output (/speckit-tasks — not created yet)
```

### Source Code (repository root — evolving existing modules)

```text
src/
├── app.py                               # Scoped UI updates to #tab-referee ONLY (Solo/H2H, LPM, camera names, auto-cal buttons, Shared Line tool, readiness indicators, record toggle)
├── vision_core.py                       # UNTOUCHED (0 diff)
└── referee/
    ├── __init__.py                      # Backwards-compatible public exports + new contracts
    ├── types.py                         # CarPose, TrackGeometry, OverheadWorldState, FoulEvent, extended RefereeConfig/TrackProfile/CarRaceTelemetry/RefereeSnapshot
    ├── calibration.py                   # Existing manual + padded Homography + NEW: detect_aruco_corners (DICT_4X4_50, 0..3), auto_detect_track_mask, extract_ordered_centerline, auto_place_sectors_from_finish
    ├── detector_tracker.py              # Existing hybrid/FG tracker + Solo/H2H participant gating + confidence decay
    ├── vision_layer.py                  # NEW: Shared Overhead Vision & Map Layer coordinator emitting immutable OverheadWorldState
    ├── race_engine.py                   # Extended: Solo/H2H support, stable completed-lap LPM + timed final LPM, extensible FoulEvent list (off_track only in #2, informational)
    ├── exporter.py                      # NEW: RaceArtifactRecorder (bounded async writer thread inside low-priority worker) writing raw_overhead.mp4, overlay_overhead.mp4, summary.json, summary.csv
    ├── camera_discovery.py              # NEW: Non-blocking Windows DirectShow camera enumeration via imageio-ffmpeg
    ├── synthetic_source.py              # Extended: optional 4-corner ArUco markers on synthetic mat + Solo test helper
    ├── worker.py                        # Refactored to wire OverheadVisionLayer -> RaceEngine -> RaceArtifactRecorder + new calibration commands
    └── router.py                        # Extended: /api/referee/cameras, /auto_corners, /auto_mask, /clear_step, /exports, enhanced /shared_line
tools/
└── generate_aruco_corners.py            # NEW: Tiny CLI helper to generate printable A4 corner marker sheet (DICT_4X4_50 IDs 0=TL, 1=TR, 2=BR, 3=BL)
tests/
├── test_system.py                       # UNTOUCHED baseline (66 tests must stay 100% green)
└── test_referee.py                      # Existing R1-R8b + NEW R9-R14 tests (Solo LPM, ArUco auto-corners, auto-mask & centerline/auto-sectors, typed fouls, isolated video/summary export, camera discovery)
```

**Structure Decision**: Evolve `src/referee/` in place into a clear two-layer architecture (`vision_layer.py` + `calibration.py` + `detector_tracker.py` as Shared Overhead Vision & Map Layer; `race_engine.py` + `exporter.py` as Referee Logic Layer) rather than creating a parallel package. This guarantees zero regressions for existing `R1–R8b` tests, clean reuse of `OverheadWorldState` for Issues `#3` and `#4`, and zero edits to `src/vision_core.py`.

---

## Complexity Tracking

No constitution violations; table not required.
