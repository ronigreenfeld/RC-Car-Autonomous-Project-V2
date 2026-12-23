# Contracts: Overhead Autonomous Driving API & IPC

**Feature**: `specs/002-overhead-autonomous-driving` (GitHub Issue `#3`)  
**Date**: 2026-12-20

## 1. Main-Process ↔ Worker IPC Contract

- **Vision State Input (Read-Only, Non-Blocking)**:
  - `OverheadDriveService` reads `RefereeProcessManager.get_world_state()` (already exposed by Issue #2) containing `timestamp_s`, `frame_id`, `cars["Car A"]` (now including `axis_angle_rad`), and `track.centerline_waypoints`.
  - No duplicate `cv2.VideoCapture` is ever opened in the main process.
- **Diagnostic Overlay Hint (Optional Lightweight IPC)**:
  - When `mode == "live"` and Overhead Drive is active, `OverheadDriveService` sends a compact `set_drive_overlay` command (`~300 bytes`: `direction`, `fsm_state`, `heading_rad`, `lookahead_point`, `planned_arc`, `show_arrows=True`) to the referee worker at `<= 15 Hz` so the overhead stream renders pre-launch `CW`/`CCW` arrows and live steering diagnostics cleanly with zero extra video buffers. On `OverheadDrive.disconnect()`, `OverheadDriveService` MUST send `set_drive_overlay(None)` so arrows and arcs never linger on the `Overhead Referee` tab.
  - When `mode == "sim"`, `OverheadDriveService` renders the closed-loop tight-hairpin overhead simulator + full diagnostic overlay directly to `/overhead_drive/video_feed`.

## 2. REST API Endpoints (`src/overhead_drive/router.py`)

| Method | Path | Request Body | Response | Notes |
|--------|------|--------------|----------|-------|
| `GET` | `/api/overhead_drive/status` | — | `OverheadDriveState` + `config` | Polled at `250-300 ms` by `#tab-overhead-drive` |
| `POST` | `/api/overhead_drive/connect` | `{"mode": "sim" \| "live"}` | `{"ok": bool, "mode": str, "message": str}` | Connects closed-loop sim or attaches to shared live overhead vision (renders pre-launch `CW`/`CCW` arrows while `IDLE`) |
| `POST` | `/api/overhead_drive/disconnect` | `{}` | `{"ok": bool}` | Halts driving, releases `ControlAuthorityLock`, stops passive FPV recorder |
| `POST` | `/api/overhead_drive/start` | `{}` | `{"ok": bool, "fsm_state": str, "message": str}` | Validates calibration + acquires `ControlAuthorityLock("OVERHEAD_AUTO")`; enters `DRIVING` with instant `t = 0` heading lock |
| `POST` | `/api/overhead_drive/estop` | `{"reason": "Manual E-STOP"}` | `{"ok": bool, "fsm_state": "E_STOP"}` | Immediately latches `E_STOP` (`throttle=0, steer=50` in `<= 50 ms`) |
| `POST` | `/api/overhead_drive/clear_estop` | `{}` | `{"ok": bool, "fsm_state": "IDLE"}` | Explicitly clears latched `E_STOP` back to `IDLE` (never auto-called) |
| `POST` | `/api/overhead_drive/reset` | `{}` | `{"ok": bool}` | Resets closed-loop sim car onto track (or resets live telemetry) and returns to `IDLE` |
| `POST` | `/api/overhead_drive/config` | `{"config": {...}}` | `{"ok": bool, "config": {...}}` | Live-updates `speed_cap`, `lookahead_px`, `steering_gain`, `direction` (`cw`/`ccw`), `record_fpv_video`, `sim_latency_ms` |
| `GET` | `/overhead_drive/video_feed` | — | `multipart/x-mixed-replace` MJPEG | Streams closed-loop sim diagnostic view in `sim` mode, or proxies the shared overhead worker feed (with driving overlay) in `live` mode |

## 3. Exclusive Control Authority Contract

- Starting **FPV Autonomous** or **FPV Manual** in `src/app.py` (including `/api/start`, `/ws/manual`, and any manual drive REST/WS endpoint) calls `authority.acquire(FPV_AUTO | FPV_MANUAL)` or verifies ownership.
- Starting **Overhead Autonomous** calls `authority.acquire(OVERHEAD_AUTO)`.
- **Lock retention during `SAFETY_PAUSE`**: `OVERHEAD_AUTO` retains the lock while in `SAFETY_PAUSE` so FPV/Manual cannot hijack the car before auto-resume.
- **Lock release**: Released cleanly on `disconnect`, `IDLE`, or after sending `throttle=0, steer=50` on `E_STOP` (while `OverheadDrive` stays latched in `E_STOP` until explicitly cleared).
- **Universal E-STOP**: Emergency stop commands are always permitted from any tab/endpoint regardless of lock owner.
- If another controller holds the lock, conflicting start/drive requests return `{"ok": false, "error": "Control locked by <owner> — stop it first"}` and send **zero** UDP packets.

## 4. Synchronized Export Contract

- **Parallel Referee + Overhead Drive run**:
  - Referee exposes `active_export_dir` in `/api/referee/status` as soon as a race starts and writes `runs/referee/<race_id>/summary.json`, `summary.csv`, `raw_overhead.mp4`, `overlay_overhead.mp4`.
  - If `record_fpv_video == True` and RTSP is reachable, `PassiveFpvRecorder` targets `active_export_dir / "fpv_raw.mp4"`.
  - **Crash-safe finalization**: `PassiveFpvRecorder.stop_and_flush()` is called automatically when the referee race finishes AND invoked as a guard before ZIP assembly in `GET /api/referee/exports/{race_id}/download`, guaranteeing `fpv_raw.mp4` is cleanly flushed, closed, and playable inside the ZIP.
- **Standalone Overhead Drive run (no active Referee race)**:
  - Exports optional `fpv_raw.mp4` and run summary under gitignored `runs/overhead_drive/<run_id>/`.
