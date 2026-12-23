# Data Model: Overhead Autonomous Driving

**Feature**: `specs/002-overhead-autonomous-driving` (GitHub Issue `#3`)  
**Date**: 2026-12-20

## 1. Shared Vision Layer Extension (`src/referee/types.py`)

Additive, backward-compatible field on `CarDetection` and `CarPose`:

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `axis_angle_rad` | `Optional[float]` | `None` | Principal long-axis orientation `[0, pi)` of the elongated overhead car foreground contour (`cv2.minAreaRect` normalized to longer edge: `if w < h: angle += 90°`; `None` when contour is missing or nearly circular). Used for instant stationary heading lock at `t = 0`. |

## 2. `ControlOwner` & `ControlAuthorityLock` (`src/overhead_drive/authority.py`)

```python
class ControlOwner(str, Enum):
    NONE = "NONE"
    FPV_AUTO = "FPV_AUTO"
    FPV_MANUAL = "FPV_MANUAL"
    OVERHEAD_AUTO = "OVERHEAD_AUTO"
```

- Single thread-safe lock singleton (`get_control_authority()`):
  - `owner: ControlOwner`
  - `acquired_at_s: Optional[float]`
  - `acquire(owner: ControlOwner) -> tuple[bool, str]` — succeeds if `NONE` or already owned by `owner`; rejects with descriptive conflict message if held by another controller.
  - `release(owner: ControlOwner) -> None` — releases only if currently owned by `owner`.
- **Lock Lifecycle**:
  - Acquired on `OverheadDrive.start()` (`OVERHEAD_AUTO`) or FPV/Manual live start (`FPV_AUTO` / `FPV_MANUAL`).
  - **Retained during `SAFETY_PAUSE`** so no competing controller can hijack the vehicle right before auto-resume.
  - Released on `disconnect`, `IDLE`, or after transmitting `throttle=0, steer=50` on `E_STOP` (while `OverheadDrive` remains latched in `E_STOP` until explicitly cleared and re-acquired).
  - Manual `E-STOP` is always permitted from any source regardless of lock owner.

## 3. `OverheadDriveConfig` (`src/overhead_drive/types.py`)

| Field | Type | Default | Range / Notes |
|-------|------|---------|---------------|
| `speed_cap` | `float` | `18.0` | `[5.0 .. 45.0]` % throttle ceiling (clamped strictly) |
| `corner_speed_floor` | `float` | `11.0` | `[5.0 .. 25.0]` % minimum throttle in tight hairpins |
| `lookahead_px` | `float` | `46.0` | `[20.0 .. 110.0]` base lookahead in 640×360 top-down px |
| `min_lookahead_px` | `float` | `26.0` | `[16.0 .. 60.0]` hairpin lookahead floor |
| `steering_gain` | `float` | `1.15` | `[0.4 .. 2.5]` steering multiplier |
| `direction` | `str` | `"cw"` | `"cw"` (default) or `"ccw"` |
| `latency_comp_s` | `float` | `0.15` | `[0.0 .. 0.30]` kinematic forward prediction (s) |
| `watchdog_timeout_ms` | `int` | `280` | `[150 .. 400]` stale-feed timeout triggering `SAFETY_PAUSE` |
| `resume_debounce_frames` | `int` | `4` | `[2 .. 10]` consecutive valid frames to auto-resume from `SAFETY_PAUSE` |
| `backwards_guard_dist_px` | `float` | `10.0` | `[6.0 .. 18.0]` displacement noise floor before checking backwards placement |
| `record_fpv_video` | `bool` | `False` | Passive raw RTSP recording toggle (`fpv_raw.mp4`) |
| `sim_latency_ms` | `int` | `150` | `[0 .. 250]` simulated control delay in closed-loop simulator |
| `sim_lighting_perturb` | `bool` | `True` | Enable room-lighting/shadow perturbations in closed-loop simulator |

## 4. `OverheadDriveState` (`src/overhead_drive/types.py`)

| Field | Type | Description |
|-------|------|-------------|
| `running` | `bool` | Whether the overhead drive loop is active |
| `mode` | `str` | `"sim"` (closed-loop tight-hairpin sim) or `"live"` (physical RC car via shared USB camera) |
| `fsm_state` | `str` | `"IDLE"` \| `"DRIVING"` \| `"SAFETY_PAUSE"` \| `"E_STOP"` |
| `stop_reason` | `str` | Human-readable reason for `SAFETY_PAUSE` or `E_STOP` (empty when `DRIVING`) |
| `control_owner` | `str` | Active `ControlOwner` value |
| `direction` | `str` | `"cw"` or `"ccw"` |
| `heading_rad` | `Optional[float]` | Current fused vehicle heading in top-down radians |
| `heading_source` | `str` | `"none"` \| `"footprint_tangent"` \| `"velocity_fused"` |
| `commanded_wheel` | `float` | `[0.0 .. 100.0]` (`50.0` = straight) |
| `commanded_speed` | `float` | `[0.0 .. 100.0]` (clamped `<= speed_cap`, `0.0` in `IDLE`/`SAFETY_PAUSE`/`E_STOP`) |
| `lookahead_point` | `Optional[list[float]]` | `[x, y]` in top-down px |
| `planned_arc` | `list[list[float]]` | Compact polyline of `[x, y]` points for overlay rendering |
| `vision_latency_ms` | `float` | Age of latest `OverheadWorldState` snapshot (ms) |
| `last_processed_frame_id` | `int` | Distinct `frame_id` gating counter so 50 Hz ticks never double-count cached 20–25 FPS frames |
| `laps` | `int` | Laps completed (from simulator or parallel referee) |
| `lpm` | `float` | Stable LPM (from simulator or parallel referee) |
| `off_track_events` | `int` | Off-track count |
| `has_calibration` | `bool` | Whether valid track mask + closed centerline are available |
| `fpv_recording` | `bool` | Whether passive `fpv_raw.mp4` writer is currently capturing |
| `fpv_status` | `str` | Non-fatal FPV recorder status note |
| `last_message` | `str` | Latest user-facing status/warning message |

## 5. FSM State Transitions

```text
IDLE ──(Start + calibrated)──► DRIVING
  │                              │   ▲
  │ (missing calibration)        │   │ (>= 4 consecutive fresh TRACKED frames)
  ▼                              ▼   │
E_STOP ◄──(SPACE / button /   SAFETY_PAUSE
  ▲        backwards guard)     (LOST or feed > 250-300 ms;
  │                              throttle=0, steer=50 in <= 50 ms)
  └──(SPACE / button from any state)──┘

E_STOP ──(Explicit user Clear/Resume/Start)──► IDLE / DRIVING
```
