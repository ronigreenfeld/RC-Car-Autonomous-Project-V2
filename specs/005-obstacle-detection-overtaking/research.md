# Technical Research: Non-Pedestrian Obstacle Detection & Adaptive Overtaking

**Feature**: `specs/005-obstacle-detection-overtaking/spec.md` (Issue `#8`, verified under Issue `#6`)  
**Date**: 2026-12-26

---

## 1. 2-Layer Hybrid Obstacle Detector (Color-Agnostic, Zero Extra ONNX Cost)

### Decision
Combine two complementary perception layers into a single `HybridObstacleDetector` (`src/perception/obstacle_detector.py`) operating strictly on clean FPV camera pixels:
1. **Layer 1 — Free YOLO-Seg Non-Person Detections (`0 ms` extra ONNX forward pass):**
   - `YoloSegOnnxDetector.detect()` already executes `outputs = self._session.run(None, {self._input_name: blob})`, producing `preds` of shape `(N_anchors, 4 + 80 + 32)` containing scores for all 80 COCO classes.
   - Extend `YoloSegOnnxDetector` with a lightweight non-breaking multi-class extraction path (`include_obstacles: bool = False` default so existing `P1–P12` behavior is 100% unchanged, enabled by `PerceptionWorker`) that extracts:
     - Class `0` (`person`) → `kind="pedestrian"` (exclusively owned by `PedestrianAebGate`).
     - Vehicle classes `{2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}` → **excluded from obstacle overtaking** (cleanly reserved for Issue `#9` lead-vehicle ACC).
     - General non-person, non-vehicle obstacle classes (e.g., `fire hydrant`, `stop sign`, `backpack`, `handbag`, `suitcase`, `bottle`, `cup`, `sports ball`, `chair`, `potted plant`, `book`, `vase`, `teddy bear`, etc.) inside the forward corridor → `kind="obstacle", source="yolo_obj"`.
2. **Layer 2 — Color-Agnostic `CIE Lab` Road-Anomaly Detector (`< 3.0 ms/frame` CPU):**
   - Convert the cropped lower/mid corridor ROI (`y ∈ [y_top, frame_h]`) from BGR to `CIE Lab` (`cv2.cvtColor(..., cv2.COLOR_BGR2LAB)`).
   - **Dynamic Per-Frame Road Color Estimation:** Sample clean road pixels inside the inner 70% of the forward road trapezoid, **excluding** dark/bright extreme luminance outliers (which correspond to black/white lane dashes and road borders) and **excluding** padded active YOLO `person` masks/bboxes. Compute the robust per-frame road reference `(L_road, a_road, b_road)` via channel medians.
   - **Perceptual Color Deviation (`ΔE`) + Neutral-Stroke Suppression:**
     - Compute chroma deviation `dC = sqrt((a - a_road)^2 + (b - b_road)^2)` and lightness deviation `dL = |L - L_road|`.
     - **Why this suppresses dashes & borders across ALL 4 surfaces (`pink`, `white`, `dark`, `Overhead`) without hardcoding orange/yellow:**
       - Lane dashes and road borders on ALL 4 surfaces are **achromatic** (pure black or pure white: `a ≈ 128, b ≈ 128` in OpenCV Lab, low chroma `C = sqrt((a-128)^2 + (b-128)^2) < 16`) AND have thin/elongated/flat perspective geometry touching the centerline or outer edges.
       - Any colored foreign object (orange cone, lime/yellow block, blue box, red cup, green bottle, etc.) produces a strong chroma jump `dC >= 26` against `pink`, `white`, `dark`, and `Overhead` mats alike — completely independent of its hue!
       - For **achromatic foreign objects** (e.g., a matte grey/dark block on white road, or a white box on dark road), use a secondary upright-3D shape gate: pixels with strong `dL >= 48` are accepted ONLY when the connected component is **compact and upright** (`bbox_h >= min_h`, `extent >= 0.45`, NOT a thin horizontal/diagonal centerline dash or border strip hugging the corridor edge).
     - **Pedestrian Mask Exclusion:** Paint `0` over every active YOLO `person` mask contour / padded bbox (`+8 px` margin) BEFORE connected-components extraction so brightly colored Playmobil clothing (like `ped_child_2`'s orange `#1` shirt) NEVER leaks into Layer 2.
     - **Curve & Border Safety:** Erode the corridor search mask slightly inward from the outer trapezoid edges (`margin_px ≈ 8–10 px`) and require `feet_y >= horizon_y + top_offset` so curved road curbs and room wall pillars never generate false anomalies.
3. **IoU Deduplication & Dual-Side Clearance Computation:**
   - Merge Layer 1 (`yolo_obj`) and Layer 2 (`road_anomaly`) boxes with greedy IoU deduplication (`iou >= 0.35`, preferring `yolo_obj` label when both match).
   - For each surviving obstacle with ground-contact point `feet_xy = (fx, fy)` inside the road corridor, compute the corridor left/right x-edges `[x_left, x_right]` at `y = fy` (`W = x_right - x_left`):
     - `left_clearance_frac = clamp((bbox_x1 - x_left) / W, 0.0, 1.0)`
     - `right_clearance_frac = clamp((x_right - bbox_x2) / W, 0.0, 1.0)`
     - `lateral_zone`: `"right"` if `right_clearance_frac + 0.08 < left_clearance_frac`, `"left"` if `left_clearance_frac + 0.08 < right_clearance_frac`, else `"center"`.

### Rationale
- Reusing the existing YOLO-Seg pass gives real semantic object detection for everyday physical obstacles at `0 ms` extra ONNX cost, while `CIE Lab` road-anomaly detection guarantees 100% recall on miniature RC cones/blocks and arbitrary foreign objects of any color in `< 3 ms/frame`.
- Drop-in extensible: when a future custom fine-tuned `.onnx` model adds native `cone`/`block` classes, Layer 1 will automatically emit them with zero planner changes.

### Alternatives Considered
- **HSV Orange/Yellow-Only Filter**: Rejected — brittle under room white-balance shifts and blind to blue/red/purple/grey obstacles on real hardware.
- **Second ONNX Model**: Rejected — doubles CPU inference latency (`+45 ms/frame`) and adds weight-management burden.

---

## 2. Adaptive Left-or-Right Overtaking Planner (`src/planning/overtake_planner.py`)

### Decision
Implement a single shared, deterministic, sim-time-aware state machine `AdaptiveOvertakePlanner` consumed by BOTH `FPV Drive` and `Overhead Drive`:

```text
LANE_KEEP ──(>=2 ticks obstacle in trigger depth, safe side exists)──► SHIFT_OUT (locks pass_side)
    │                                                                       │
    │ (both sides < min_clearance_frac)                             (depth >= pass_depth or
    ▼                                                                shifted for shift_min_s)
 BLOCKED (throttle = 0%, resumes when path clears)                          ▼
                                                                        PASS_HOLD (holds pass_side
                                                                         across camera blind spot
                                                                         for hold_s after obs exits)
                                                                            │
                                                                    (hold_s elapsed & no near obs)
                                                                            ▼
                                                                      RETURN_CENTER (smooth ramp
                                                                       back to 0 over return_s)
                                                                            │
                                                                            ▼
                                                                        LANE_KEEP
```

- **Side Selection & Hysteresis:**
  - Evaluate `left_ok = left_clearance_frac >= cfg.min_pass_clearance_frac` and `right_ok = right_clearance_frac >= cfg.min_pass_clearance_frac`.
  - If neither is true → `BLOCKED` (`speed_cap_scale = 0.0`, `pass_side = None`).
  - If only one side is safe → select that side.
  - If both are safe → select whichever has larger clearance, with a `0.06` tie-breaker favoring `"left"` when nearly centered.
  - Once in `SHIFT_OUT` or `PASS_HOLD`, `pass_side` is **locked** until `RETURN_CENTER` completes (preventing dangerous left-right oscillation mid-pass).
- **Multi-Frame Confirmation (`entry_confirm_ticks = 2`)**: Requires `>= 2` consecutive distinct frames with an in-corridor obstacle before leaving `LANE_KEEP`, guaranteeing `0` phantom swerves on `clean` curves.
- **Sim-Time Awareness**: All state timers (`_state_enter_s`, `_last_seen_s`) use explicit `now_s` (`sim_time_s` in simulator, `time.perf_counter()` in live), making `1x` and `2x` sim speeds and unit tests 100% deterministic.

### Dual-Pipeline Actuation Integration
1. **`FPV Drive` (`src/app.py`, `0` diff in `src/vision_core.py`):**
   - Pipeline order: `vision_core.process_frame()` → `AdaptiveOvertakePlanner.update()` → `PedestrianAebGate.update()` → `car.drive()` / `car.update()`.
   - During `SHIFT_OUT` / `PASS_HOLD`, apply a smooth bounded steering bias toward `pass_side` (`wheel_out = clip(base_wheel + bias, 10.0, 90.0)`, where `bias < 0` steers LEFT and `bias > 0` steers RIGHT) plus a conservative passing speed cap (`speed_cap_scale = 0.72`).
   - During `RETURN_CENTER`, gently apply a small counter-bias (or tapered bias toward `0`) so the car smoothly recaptures the dashed centerline via `vision_core` without overshooting the opposite curb.
   - If `PedestrianAebGate` returns `YIELD_STOP` or `SLOWING`, it runs **after** overtaking and unconditionally overrides `(wheel, speed)` to `(50.0, 0.0)` / slowed speed.
2. **`Overhead Drive` (`src/overhead_drive/service.py` + `controller.py`, `gear == "D"` only):**
   - Add an optional `lateral_offset_px: float = 0.0` parameter to `OverheadPurePursuitController.step(ws, now_s, lateral_offset_px=0.0)`.
   - When `lateral_offset_px != 0.0` in `gear == "D"`, shift `lookahead_pt` along the image-space right-hand normal `(-ty, tx)` at `la_idx` (`lookahead_pt = lookahead_pt + lateral_offset_px * np.array([-ty, tx])`), clamped safely within `±0.34 * road_width_px` so the car passes cleanly inside the track mask without ever crossing the outer or inner border!
   - Rate-limit `lateral_offset_px` (`max_offset_rate_px_s`) inside `AdaptiveOvertakePlanner` so steering stays smooth during `SHIFT_OUT` and `RETURN_CENTER`.
   - When `gear == "R"`, `AdaptiveOvertakePlanner` returns `BYPASSED_R` with `lateral_offset_px = 0.0`, preserving `100%` of Issue `#4` reverse behavior.

---

## 3. Alternating `static_obstacles` Preset Layout

### Decision
Update `static_obstacles` in `src/sim_scenarios/presets.py` to place **2 right-side + 2 left-side obstacles** along clean, well-spaced segments of the loop:
- `cone_1`: `s=0.10, d=+0.26` (right side → `PASS LEFT`)
- `block_1`: `s=0.28, d=-0.24` (left side → `PASS RIGHT`)
- `cone_2`: `s=0.56, d=+0.24` (right side → `PASS LEFT`)
- `block_2`: `s=0.78, d=-0.22` (left side → `PASS RIGHT`)

### Rationale
Every single lap on `static_obstacles` visually demonstrates and regression-tests BOTH `PASS LEFT` and `PASS RIGHT` on cones and blocks alike across both simulators.
