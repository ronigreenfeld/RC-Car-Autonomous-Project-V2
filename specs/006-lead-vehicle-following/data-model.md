# Data Model: Lead-Vehicle Detection & Adaptive Cruise Control (ACC)

**Feature**: `specs/006-lead-vehicle-following/spec.md`  
**Date**: 2026-12-27

---

## 1. Extended `DetectionSource` (`src/perception/types.py`)

Backward-compatible extension of `DetectionSource`:
```python
DetectionSource = Literal["yolo_person", "yolo_obj", "road_anomaly", "yolo_vehicle", "rear_marker"]
```
Existing `DetectedObject` fields (`kind="lead_vehicle"`, `bbox`, `mask_bottom_xy`, `in_corridor`, `corridor_depth_norm`, `source`) are reused cleanly without adding breaking fields.

---

## 2. `LeadVehicleDetectorConfig` (`src/perception/lead_vehicle_detector.py`)

| Field | Type | Default (`FPV Drive` / `OverheadSim`) | Purpose |
|-------|------|---------------------------------------|---------|
| `horizon_y` | `float` | `202.0` / `115.0` | Camera horizon row |
| `corridor_top_y_offset_px` | `float` | `6.0` / `8.0` | Stay below horizon background clutter |
| `corridor_top_half_w_frac` | `float` | `0.10` / `0.025` | Top half-width of forward following corridor |
| `corridor_bot_half_w_frac` | `float` | `0.42` / `0.155` | Bottom half-width of forward following corridor |
| `yolo_vehicle_min_conf` | `float` | `0.30` | Layer 1 COCO vehicle class threshold |
| `enable_rear_marker_fallback` | `bool` | `True` | Swappable Layer 2 fallback (disable/recalibrate for live hardware) |
| `person_pad_px` | `int` | `10` | Safety padding excluding YOLO `person` masks |
| `min_pair_sep_px` | `int` | `14` / `12` | Minimum horizontal separation between paired red taillights |
| `max_pair_sep_px` | `int` | `200` / `160` | Maximum horizontal separation between paired red taillights |
| `max_pair_dy_px` | `int` | `10` / `8` | Maximum vertical misalignment between paired taillights |
| `dedup_iou_thresh` | `float` | `0.35` | IoU deduplication threshold (Layer 1 takes precedence over Layer 2) |

---

## 3. `AccConfig` & `AccDecision` (`src/planning/acc_planner.py`)

### `AccState`
`Literal["CRUISE", "FOLLOW", "STOP_AND_GO", "BYPASSED_R"]`

### `AccConfig`
| Field | Type | Default (`FPV Drive` / `OverheadSim`) | Purpose |
|-------|------|---------------------------------------|---------|
| `enabled` | `bool` | `True` | Master toggle (`ACC: OFF` when `False`) |
| `entry_confirm_ticks` | `int` | `2` | Distinct frames required to leave `CRUISE` (`0` phantom activations) |
| `follow_depth_norm` | `float` | `0.12` / `0.58` | Corridor depth where proportional speed reduction (`FOLLOW`) starts |
| `stop_depth_norm` | `float` | `0.34` / `0.80` | Corridor depth where full `STOP_AND_GO` (`0%`) triggers |
| `resume_depth_norm` | `float` | `0.26` / `0.72` | Hysteresis depth to resume `FOLLOW` from `STOP_AND_GO` |
| `min_follow_speed_scale` | `float` | `0.25` / `0.22` | Minimum nonzero speed multiplier just before `STOP_AND_GO` |
| `stop_hold_s` | `float` | `0.45` | Minimum stop/clear hold duration to prevent stop-go chatter |
| `loss_ramp_s` | `float` | `0.60` | Smooth ramp duration back to `CRUISE` when lead disappears around curve |
| `max_scale_rate_per_s` | `float` | `2.0` | Smooth rate limit on `speed_scale` acceleration |

### `AccDecision`
| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `state` | `AccState` | `"CRUISE"` | Current ACC FSM state |
| `speed_scale` | `float` | `1.0` | Longitudinal throttle multiplier (`0.0` in `STOP_AND_GO`, `(0..1)` in `FOLLOW`, `1.0` in `CRUISE`/`BYPASSED_R`) |
| `gap_depth_norm` | `float` | `0.0` | Normalized corridor depth of primary lead vehicle |
| `lead_count` | `int` | `0` | Number of in-corridor lead vehicles detected |
| `active_lead` | `Optional[DetectedObject]` | `None` | Closest in-corridor lead vehicle driving the current decision |
| `detections` | `list[DetectedObject]` | `[]` | All lead-vehicle detections for overlay rendering |
| `reason` | `str` | `"Cruise clear"` | Concise diagnostic status string |
