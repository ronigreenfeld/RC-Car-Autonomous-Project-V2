# Interface Contracts: Obstacle Detection & Adaptive Overtaking

**Feature**: `specs/005-obstacle-detection-overtaking/spec.md`  
**Date**: 2026-12-26

---

## 1. Python Module Contracts

### `src/perception/yolo_seg_onnx.py`
- Existing `detect(frame_bgr, conf_thresh=None) -> list[DetectedObject]` signature and default return (`pedestrian` only) remain **100% backward-compatible**.
- New optional parameter `include_obstacles: bool = False` (or helper `detect_multi(frame_bgr)`):
  - Returns `pedestrian` (`COCO class 0`) AND non-person, non-vehicle COCO obstacle classes (`kind="obstacle", source="yolo_obj"`) from the **single** ONNX forward pass (`0 ms` extra ONNX runtime).
  - Strictly excludes COCO vehicle classes (`car=2, motorcycle=3, bus=5, truck=7`) so Issue `#9` lead-vehicle detection stays cleanly separated.

### `src/perception/obstacle_detector.py`
```python
class HybridObstacleDetector:
    def __init__(self, config: Optional[ObstacleDetectorConfig] = None) -> None: ...
    def detect(
        self,
        frame_bgr: np.ndarray,
        yolo_detections: Sequence[DetectedObject] = (),
    ) -> list[DetectedObject]:
        """Return deduplicated in-corridor obstacle DetectedObjects with left/right clearance.
        Strictly masks out all yolo_detections where kind == 'pedestrian'.
        """
```

### `src/planning/overtake_planner.py`
```python
class AdaptiveOvertakePlanner:
    def __init__(self, config: Optional[OvertakeConfig] = None) -> None: ...
    def reset(self) -> None: ...
    def update(
        self,
        obstacles: Sequence[DetectedObject],
        now_s: float,
        gear: str = "D",
        is_new_frame: bool = True,
    ) -> OvertakeDecision:
        """Advance overtake FSM using explicit now_s (sim clock or monotonic clock)."""

def render_obstacle_overtake_overlay(
    frame_bgr: np.ndarray,
    decision: OvertakeDecision,
    aeb_state: str = "CLEAR",
) -> np.ndarray:
    """Draw amber/cyan OBS boxes (OBS R / OBS L / OBS C) and compact overtake badge
    positioned cleanly below any active AEB banner and above bottom-center HUD."""
```

### `src/overhead_drive/controller.py`
- Backward-compatible extension of `OverheadPurePursuitController.step()`:
```python
def step(
    self,
    ws: OverheadWorldState,
    now_s: Optional[float] = None,
    lateral_offset_px: float = 0.0,
) -> DriveControlOutput: ...
```
- Default `lateral_offset_px=0.0` preserves **bit-identical** behavior for all existing `D1–D42` tests.

---

## 2. REST API Contracts (Additive, 100% Backward-Compatible)

### `FPV Drive` (`src/app.py`)
- **`POST /api/options`**: accepts optional `"overtake_enabled": bool` (default `True`).
- **`GET /api/status`**: adds:
  - `"overtake_enabled": bool`
  - `"overtake_state": "LANE_KEEP" | "SHIFT_OUT" | "PASS_HOLD" | "RETURN_CENTER" | "BLOCKED"`
  - `"overtake_side": "left" | "right" | None`

### `Overhead Drive` (`src/overhead_drive/service.py`, `types.py`, `router.py`)
- **`OverheadDriveConfig`** / **`POST /api/overhead_drive/config`**: accepts optional `"overtake_enabled": bool` (default `True`).
- **`GET /api/overhead_drive/status`**: adds:
  - `"overtake_enabled": bool`
  - `"overtake_state": "LANE_KEEP" | "SHIFT_OUT" | "PASS_HOLD" | "RETURN_CENTER" | "BLOCKED" | "BYPASSED_R"`
  - `"overtake_side": "left" | "right" | None`

---

## 3. Pit-Wall UI Contract (`src/static/index.html`, `v2_tabs.css`, `v2_tabs.js`)

| Tab | Toggle DOM ID | Status Pill DOM ID | Pill Labels |
|-----|---------------|--------------------|-------------|
| `FPV Drive` | `chkFpvOvt` | `fpvOvtPill` | `OVT: CLEAR`, `OVT: LEFT`, `OVT: RIGHT`, `OVT: RETURN`, `OVT: BLOCKED`, `OVT: OFF` |
| `Overhead Drive` | `odChkOvt` | `odOvtPill` | `OVT: CLEAR`, `OVT: LEFT`, `OVT: RIGHT`, `OVT: RETURN`, `OVT: BLOCKED`, `OVT: BYPASSED (R)`, `OVT: OFF` |

- Strictly `100vh` zero vertical scroll on both tabs at `1280×720`+, zero overlap with top header or AEB pills, `0` diff in `src/static/styles.css`.
