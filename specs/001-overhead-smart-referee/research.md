# Phase 0 Research: Overhead Smart Referee Completion

**Feature**: `specs/001-overhead-smart-referee/spec.md` (GitHub Issue `#2`)  
**Date**: 2026-12-18

---

## 1. Two-Layer Refactor Inside `src/referee/`

- **Decision**: Evolve `src/referee/` in place into two explicit internal layers rather than creating a parallel package:
  - **Shared Overhead Vision & Map Layer** (`calibration.py`, `detector_tracker.py`, `vision_layer.py`): owns frame acquisition, perspective Homography, empty-track background, track surface mask, ordered centerline waypoints, parallax legal mask, and hybrid/FG-only car tracking, emitting a read-only `OverheadWorldState` snapshot each frame.
  - **Referee Logic Layer** (`race_engine.py`, `exporter.py`): pure consumer of `OverheadWorldState` responsible for Solo/Head-to-Head lap counting, stable LPM, extensible typed fouls, Photo-Finish verdicts, and isolated race artifact export.
- **Rationale**: Preserves 100% backwards compatibility with existing `src/referee/__init__.py` exports and tests (`R1–R8b`), avoids duplicate code, and exposes `OverheadWorldState` so future overhead autonomous driving (`#3`, `#4`) subscribes directly to the same camera/map/tracking pipeline without USB device contention.
- **Alternatives considered**: Creating a brand-new `src/overhead/` package alongside `src/referee/` — rejected to avoid code duplication and conflicting USB camera ownership.

---

## 2. Optional 4-Corner ArUco Auto-Perspective (`DICT_4X4_50`)

- **Decision**: Use OpenCV's built-in `cv2.aruco` (`cv2.aruco.DICT_4X4_50`, verified present in installed OpenCV 5.0.0 with zero new dependencies) with fixed corner marker IDs: `0=TL, 1=TR, 2=BR, 3=BL`. Lock auto-corner extraction explicitly to **marker centers** (invariant to paper sticker rotation on the mat) and pass them directly into the existing `compute_padded_homography(..., padding_ratio=0.14)`. Provide a small standalone helper script (`tools/generate_aruco_corners.py`) to output a printable A4 sheet of IDs `0–3`.
- **Rationale**: Four corner markers yield true perspective interpolation across tilted tripod mounts (unlike a single marker), require zero external packages, and fall back cleanly to manual 4-corner clicking/dragging whenever fewer than 4 markers are visible.
- **Alternatives considered**: Single ArUco marker pose estimation (inaccurate across full mat due to lens/angle extrapolation); `apriltag` Python package (unnecessary extra dependency violating KISS).

---

## 3. Automatic Track-Loop Mask & Ordered Centerline Waypoints

- **Decision**:
  - **Auto Track Mask**: For light/white mats with dark continuous borders, compute illumination-invariant Black Top-Hat dark lines, extract continuous border contours, evaluate candidate closed regions by checking for internal dashed centerline markings (short dark segments inside the region), and select the highest-scoring closed loop as the track mask. Always retain manual fallback/refinement (Magic Wand, erase/add brush, polygon).
  - **Ordered Centerline Extraction**: Given any valid binary `track_mask` (auto or manual), compute Euclidean distance transform (`cv2.distanceTransform`), extract the medial ridge / thinned skeleton, **prune dead-end spurs/branches down to the single closed track cycle** before nearest-neighbor loop ordering, resample to `N=200` evenly arc-length-spaced `(x, y)` waypoints, and apply **cyclic smoothing** so local tangents are smooth. If a mask does not form a valid closed loop, degrade gracefully (`has_centerline=False`, manual sectors remain fully usable).
  - **Auto-Sectors from Start/Finish Line**: When the user draws a virtual Shared Start/Finish line across the track mask, find its intersection index `i_0` on the ordered centerline loop and automatically place `S1`, `S2`, `S3` at `i_0 + 25%`, `i_0 + 50%`, and `i_0 + 75%` along the loop. Compute each sector's local tangent over a **smoothed waypoint window** and **clamp gate half-lengths** (bounded by local road width + parallax margin and a strict cap) so gates never protrude into adjacent track lanes on tight hairpins — while keeping full manual adjustment.
- **Rationale**: Reuses the exact same ordered centerline geometry for both automatic sector placement in Issue `#2` and pure-pursuit / path-following in upcoming overhead driving (`#3`, `#4`).
- **Alternatives considered**: Manual-only sector placement (slower setup, no reusable centerline for `#3`/`#4`); `scikit-image` skeletonization (rejected to avoid adding heavy dependencies; pure NumPy + OpenCV distance-transform/thinning is `< 15 ms` once at calibration time).

---

## 4. Non-Blocking Windows USB Camera Discovery

- **Decision**: Enumerate human-readable USB camera names on Windows via `imageio-ffmpeg`'s bundled `ffmpeg -list_devices true -f dshow -i dummy` (already in `requirements.txt`), parsing `"<Device Name>" (video)` entries in DirectShow index order (`0, 1, 2, ...`). Ensure USB camera opening in `src/referee/worker.py` uses `cv2.CAP_DSHOW` on Windows to guarantee **1-to-1 index alignment** with `ffmpeg -list_devices true -f dshow`, while retaining manual index selection fallback. Execute discovery on demand (`GET /api/referee/cameras`) with a short `2.0s` subprocess timeout and fallback to `USB Webcam 0/1/2` if unavailable.
- **Rationale**: Completes in `~200–300 ms` without opening or locking any camera device, never blocks FastAPI startup or FPV driving, and eliminates guesswork between `"Integrated Camera"` (index 0) and `"USB Camera"` (index 1).
- **Alternatives considered**: Probing indices `0..5` via `cv2.VideoCapture` at startup (slow, triggers 8s MSMF hangs on IR/locked cameras); adding `pygrabber` / `comtypes` (extra Windows-only dependencies).

---

## 5. Isolated Low-Priority Video Recording & Race Artifact Export

- **Decision**: Implement `RaceArtifactRecorder` (`src/referee/exporter.py`) running strictly inside the `BELOW_NORMAL_PRIORITY_CLASS` referee worker process with a dedicated daemon writer thread fed by a bounded `queue.Queue(maxsize=30)`:
  - Explicitly **`.copy()` both `raw_frame` and `overlay_frame`** before enqueuing via `put_nowait()` when `record_race=True` (default ON) so `raw_overhead.mp4` is never mutated; if disk I/O stalls and the queue fills, drop the oldest/incoming recording frame and increment a dropped-frame counter rather than ever slowing the worker loop or FPV driving.
  - Align `cv2.VideoWriter` FPS cleanly to the measured/configured source frame rate, log the **actual recorded FPS** (`recorded_fps`) in `summary.json` so playback timing matches race telemetry, and guarantee clean writer flush/close on race finish (`FINISHED`), manual stop, or race restart.
  - Writes clean unwarped `raw_overhead.mp4` (replayable via Recorded Video mode) and aligned top-down `overlay_overhead.mp4`, plus `summary.json` and `summary.csv` into `runs/referee/<YYYYMMDD_HHMMSS>_<mode>/` (gitignored under `runs/`).
  - Surface worker `last_message` prominently in the UI after async actions (`auto_corners`, `auto_mask`, export completion) so the user immediately sees why auto-calibration succeeded or fell back to manual.
- **Rationale**: Guarantees zero GIL impact and zero disk-stall impact on both the `< 5 ms` FPV loop and the `20–25 FPS` overhead referee loop.
- **Alternatives considered**: Synchronous `cv2.VideoWriter.write()` in the main worker loop (risks FPS drops during disk spikes); recording inside `src/app.py` (violates process isolation and adds GIL pressure to FPV).

