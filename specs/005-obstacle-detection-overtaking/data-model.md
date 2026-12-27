# Data Model: Non-Pedestrian Obstacle Detection & Adaptive Overtaking

**Feature**: `specs/005-obstacle-detection-overtaking/spec.md`  
**Date**: 2026-12-26

---

## 1. Extended `DetectedObject` (`src/perception/types.py`)

Backward-compatible extension of the existing `DetectedObject` dataclass (all new fields have safe defaults so existing `P1–P12` pedestrian callers remain 100% untouched):

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `kind` | `Literal["pedestrian", "obstacle", "lead_vehicle"]` | required | Object class category (`"obstacle"` for Issue `#8`) |
| `label` | `str` | required | Human label (e.g., `"person"`, `"bottle"`, `"cone/anomaly"`, `"obstacle"`) |
| `confidence` | `float` | required | Detector confidence in `[0.0, 1.0]` |
| `bbox` | `tuple[int, int, int, int]` | required | `(x1, y1, x2, y2)` in `640×360` FPV pixels |
| `mask_bottom_xy` | `tuple[float, float]` | required | Ground-contact `(feet_x, feet_y)` in FPV pixels |
| `mask_contour` | `list[tuple[int, int]]` | `[]` | Optional polygon contour for diagnostic overlay |
| `in_corridor` | `bool` | `False` | Whether `mask_bottom_xy` lies inside the road corridor |
| `corridor_depth_norm` | `float` | `0.0` | Normalized depth `(feet_y - horizon_y) / (H - horizon_y)` |
| `source` | `Literal["yolo_person", "yolo_obj", "road_anomaly"]` | `"yolo_person"` | Origin layer (`"yolo_obj"` = Layer 1, `"road_anomaly"` = Layer 2) |
| `lateral_zone` | `Literal["left", "center", "right", "unknown"]` | `"unknown"` | Lateral placement inside corridor at `feet_y` |
| `left_clearance_frac` | `float` | `0.0` | Free corridor width fraction to the left of `bbox_x1` at `feet_y` (`[0.0, 1.0]`) |
| `right_clearance_frac` | `float` | `0.0` | Free corridor width fraction to the right of `bbox_x2` at `feet_y` (`[0.0, 1.0]`) |

---

## 2. `ObstacleDetectorConfig` (`src/perception/obstacle_detector.py`)

| Field | Type | Default (`FPV Drive` / `OverheadSim`) | Purpose |
|-------|------|---------------------------------------|---------|
| `horizon_y` | `float` | `202.0` / `115.0` | Camera horizon row |
| `corridor_top_y_offset_px` | `float` | `12.0` / `12.0` | Exclude horizon-level wall pillars |
| `corridor_top_half_w_frac` | `float` | `0.075` / `0.012` | Top half-width of road corridor |
| `corridor_bot_half_w_frac` | `float` | `0.400` / `0.142` | Bottom half-width of road corridor (inward of outer curbs) |
| `corridor_edge_margin_px` | `int` | `8` / `6` | Inward erosion margin to reject road borders on curves |
| `person_pad_px` | `int` | `10` | Padding around YOLO `person` masks/bboxes to exclude Playmobil |
| `lab_chroma_thresh` | `float` | `26.0` | Minimum Lab chroma deviation `dC` for color-agnostic foreign objects |
| `lab_luma_thresh` | `float` | `52.0` | Secondary Lab lightness deviation `dL` for upright achromatic objects |
| `min_area_px` | `int` | `180` / `140` | Minimum blob area to reject speck noise |
| `min_height_px` | `int` | `16` / `14` | Minimum blob height |
| `max_area_frac` | `float` | `0.28` | Reject full-frame lighting shifts |
| `yolo_obj_min_conf` | `float` | `0.30` | Minimum confidence for Layer 1 COCO non-person obstacle classes |

---

## 3. `OvertakeConfig` & `OvertakeDecision` (`src/planning/overtake_planner.py`)

### `OvertakeState`
`Literal["LANE_KEEP", "SHIFT_OUT", "PASS_HOLD", "RETURN_CENTER", "BLOCKED", "BYPASSED_R"]`

### `PassSide`
`Optional[Literal["left", "right"]]`

### `OvertakeConfig`
| Field | Type | Default (`FPV Drive` / `OverheadSim`) | Purpose |
|-------|------|---------------------------------------|---------|
| `enabled` | `bool` | `True` | Master toggle (`OVT: OFF` when `False`) |
| `entry_confirm_ticks` | `int` | `2` | Distinct frames required to leave `LANE_KEEP` (0 phantom swerves) |
| `trigger_depth_norm` | `float` | `0.10` / `0.72` | Minimum normalized corridor depth to start `SHIFT_OUT` |
| `min_pass_clearance_frac` | `float` | `0.34` | Minimum free side clearance fraction required to pass safely |
| `side_tie_margin` | `float` | `0.06` | Tie-break band preferring `"left"` when nearly centered |
| `fpv_steer_bias_pct` | `float` | `24.0` | Bounded steering offset (`wheel_pct` delta) during `SHIFT_OUT`/`PASS_HOLD` |
| `fpv_return_bias_pct` | `float` | `10.0` | Gentle counter-bias during `RETURN_CENTER` to recapture lane |
| `pass_speed_scale` | `float` | `0.72` | Passing speed multiplier (`< 1.0` for crisp clearance) |
| `overhead_offset_px` | `float` | `11.0` | Target Pure Pursuit lateral offset in `640×360` overhead pixels (`~32%` lane width) |
| `overhead_offset_rate_px_s` | `float` | `28.0` | Smooth ramp rate for `overhead_lateral_offset_px` |
| `shift_min_s` | `float` | `0.45` | Minimum `SHIFT_OUT` duration before `PASS_HOLD` |
| `pass_hold_s` | `float` | `0.85` / `0.95` | Blind-spot clearance hold duration after obstacle leaves FOV |
| `return_s` | `float` | `0.70` | Duration of `RETURN_CENTER` ramp back to `LANE_KEEP` |
| `blocked_clear_s` | `float` | `0.80` | Continuous clear duration required to exit `BLOCKED` |

### `OvertakeDecision`
| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `state` | `OvertakeState` | `"LANE_KEEP"` | Current FSM state |
| `pass_side` | `PassSide` | `None` | Active locked passing direction (`"left"` or `"right"`) |
| `fpv_steer_bias` | `float` | `0.0` | Signed `wheel_pct` delta (`< 0` left, `> 0` right) |
| `speed_cap_scale` | `float` | `1.0` | Throttle multiplier (`0.0` in `BLOCKED`, `0.72` during pass) |
| `overhead_lateral_offset_px` | `float` | `0.0` | Signed lateral offset along right-hand normal (`< 0` left, `> 0` right) |
| `obstacle_count` | `int` | `0` | Number of in-corridor non-pedestrian obstacles detected |
| `active_obstacle` | `Optional[DetectedObject]` | `None` | Closest threatening obstacle driving the current decision |
| `detections` | `list[DetectedObject]` | `[]` | All obstacle detections for overlay rendering |
| `reason` | `str` | `"Lane clear"` | Concise human-readable status note |
