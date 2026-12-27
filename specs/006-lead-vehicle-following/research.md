# Technical Research: Lead-Vehicle Detection & Adaptive Cruise Control (ACC)

**Feature**: `specs/006-lead-vehicle-following/spec.md` (Issue `#9`, verified under Issue `#6`)  
**Date**: 2026-12-27

---

## 1. Swappable 2-Layer Lead-Vehicle Detector Boundary

### Decision
Place lead-vehicle perception behind a clean, detector-agnostic contract (`LeadVehicleDetector.detect(frame_bgr, yolo_detections) -> list[DetectedObject]`) in `src/perception/lead_vehicle_detector.py` so `AccPlanner` depends ONLY on `DetectedObject(kind="lead_vehicle", bbox, mask_bottom_xy, in_corridor, corridor_depth_norm)`:
1. **Layer 1 — Zero-Extra-Cost YOLO-Seg Vehicle Classes (`source="yolo_vehicle"`):**
   - Reuse the single `yolo11n-seg-480.onnx` forward pass already executed for pedestrians and obstacles (`0 ms` extra ONNX runtime) by enabling `include_vehicles=True` in `YoloSegOnnxDetector.detect()`.
   - Decode COCO vehicle class IDs `{2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}` where the vehicle score exceeds `vehicle_conf_thresh` (`0.30`) and exceeds `person` score.
   - Filter strictly to the forward road corridor trapezoid and exclude padded `person` regions.
2. **Layer 2 — Temporary Simulator / Rear-Marker Visual Fallback (`source="rear_marker"`, `enable_rear_marker_fallback: bool = True`):**
   - **Why needed right now:** Empirical probing on `rc_lead_car.png` showed pretrained COCO `yolo11n-seg-480.onnx` scores only `0.02` on the vector-drawn rear RC sprite.
   - **Explicit Live-Hardware Note:** Layer 2 is explicitly structured as a **swappable, opt-out visual fallback** for simulator verification and miniature RC cars with symmetric red tail markers — NOT a permanent hardware requirement. Once live 2-car hardware photos are collected (or a fine-tuned `.onnx` RC-car model is dropped into `models/`), Layer 1 takes over seamlessly or Layer 2 can be recalibrated/disabled (`enable_rear_marker_fallback=False`) with **zero changes to `AccPlanner`**.
   - **How Layer 2 works (`< 2.0 ms/frame` CPU, zero ground truth):**
     - Crop strictly to the forward road corridor ROI (`y ∈ [y_top, H]`), masking out padded active YOLO `person` regions.
     - Extract high-saturation vivid red pixels (HSV `H ∈ [0..8] ∪ [172..180]`, `S >= 165`, `V >= 140` — cleanly rejecting pastel pink mat `S ≈ 40–105`, white/dark mats, and dark dashes).
     - Find **horizontally paired symmetric red taillight blobs** (two compact red components at nearly identical `y` centers `|cy1 - cy2| <= max(6, 0.35 * max(h1, h2))`, similar area ratio `0.40..2.50`, separated horizontally by `dx ∈ [14..180 px]`, centered inside the forward corridor).
     - **Why this produces `0` false triggers on orange cones (`static_obstacles`)**: A single orange cone is ONE connected blob (never two horizontally aligned symmetric red taillights with a non-red gap in between!).
     - Construct the rear-vehicle bounding box spanning the paired taillights + downward wheel/bumper extent (`by2 = cy + 0.65 * dx`, `by1 = cy - 0.35 * dx`, `bx1 = x_left - 0.18 * dx`, `bx2 = x_right + 0.18 * dx`) so `mask_bottom_xy` sits accurately on the rear tires' ground contact!
3. **Strict Mutual Exclusion With `HybridObstacleDetector`:**
   - Pass confirmed `lead_vehicle` detections (padded by `+8 px`) into `HybridObstacleDetector.detect(..., exclude_boxes=...)` so the blue/dark rear body of the lead car is NEVER misclassified as a static obstacle to overtake!

---

## 2. Longitudinal ACC / Stop-and-Go Control Law (`src/planning/acc_planner.py`)

### Decision
Keep `vision_core` as the sole steering/lane anchor in `FPV Drive` (and `OverheadPurePursuitController` in `Overhead Drive`), while `AccPlanner` modulates **longitudinal speed only** (`speed_scale ∈ [0.0..1.0]`):

```text
CRUISE ──(>=2 ticks lead in corridor, depth >= follow_depth)──► FOLLOW (smooth speed_scale in [min_follow..1.0])
  ▲                                                                │  ▲
  │ (lead lost for >= loss_ramp_s)                                 │  │ (depth <= resume_depth for >= stop_hold_s
  │                                  (depth >= stop_depth)         ▼  │  OR lead cleared)
  └────────────────────────────────────────────────────────── STOP_AND_GO (speed_scale = 0.0, cmd=algo=0%)
```

- **Smooth Proportional Speed Scaling in `FOLLOW`:**
  - Normalize gap closeness `u = clip((depth - follow_depth) / max(0.05, stop_depth - follow_depth), 0.0, 1.0)`.
  - Compute `target_scale = 1.0 - u * (1.0 - min_follow_speed_scale)` (with `min_follow_speed_scale = 0.25` in sim / `0.55` on live hardware if needed, smoothly slewed to prevent jerky PWM transitions).
- **Hysteresis Between `FOLLOW` and `STOP_AND_GO`:**
  - Enter `STOP_AND_GO` when `depth >= stop_depth_norm` (e.g., `0.36` in `FPV Drive`, `0.80` in `OverheadSim`).
  - Exit `STOP_AND_GO` back to `FOLLOW`/`CRUISE` ONLY when `depth <= resume_depth_norm` (`stop_depth_norm - 0.08`) OR no lead is seen for `stop_hold_s` (`0.45 s`), eliminating `0% <-> 12%` stop/go chatter.
- **Stop-and-Go HUD Parity:**
  - On `STOP_AND_GO`, enforce BOTH `cmd_speed = 0.0` AND `algo_spd = 0.0` and paint an opaque bottom-center HUD override card (`Speed: 0% (ACC)`) whenever `PedestrianAebGate` is `CLEAR` so the video HUD never contradicts the `0%` speedometer.

---

## 3. Pit-Wall `100vh` Zero-Scroll Safety Strip

### Decision
With 3 safety rows (`Pedestrian AEB`, `Obstacle Overtake`, `Lead ACC`) in the right column of both `FPV Drive` and `Overhead Drive`, group them inside a tight `.v2-safety-stack` (`gap: 4px`, compact `26px` pill height in `src/static/v2_tabs.css`, `0` diff in `src/static/styles.css`) so the entire right column stays well inside `100vh` with zero vertical scrollbar on `1280×720`+ laptop screens.
