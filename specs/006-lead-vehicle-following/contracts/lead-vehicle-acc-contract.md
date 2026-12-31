# Interface Contracts: Lead-Vehicle Detection & Adaptive Cruise Control (ACC)

**Feature**: `specs/006-lead-vehicle-following/spec.md`  
**Date**: 2026-12-27

> **Post-Implementation Scope Update (2026-12-28):** `Lead ACC` (`chkFpvAcc`, `fpvAccPill`, and the `lead_vehicle` scenario) was finalized exclusively for **`FPV Drive`** (`SIM · FPV ONLY` and Live FPV). All `Overhead Drive` ACC fields (`OverheadDriveConfig.acc_enabled`, `acc_state`, `acc_gap_depth`, `odChkAcc`, `odAccPill`, and `ACC: BYPASSED (R)`) were intentionally removed from the codebase (`492fd89`); Overhead rows in Sections 2–3 below are retained for historical design traceability only.

---

## 1. Python Module Contracts

### `src/perception/yolo_seg_onnx.py`
- Extend `detect()` with optional `include_vehicles: bool = False` (default `False` for 100% backward compatibility):
  - Decodes COCO `{2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}` from the **same** forward pass (`0 ms` extra ONNX cost) as `DetectedObject(kind="lead_vehicle", source="yolo_vehicle")`.
  - Strictly excludes `person` (`class 0`) and non-vehicle obstacle classes.

### `src/perception/lead_vehicle_detector.py` (Swappable Detector Boundary)
```python
class LeadVehicleDetectorProtocol(Protocol):
    def detect(
        self,
        frame_bgr: np.ndarray,
        yolo_detections: Sequence[DetectedObject] = (),
    ) -> list[DetectedObject]: ...

class LeadVehicleDetector:
    """2-layer swappable lead-vehicle detector (Layer 1 YOLO vehicle + Layer 2 rear-marker fallback)."""
    def __init__(self, config: Optional[LeadVehicleDetectorConfig] = None) -> None: ...
    def detect(
        self,
        frame_bgr: np.ndarray,
        yolo_detections: Sequence[DetectedObject] = (),
    ) -> list[DetectedObject]: ...
```

### `src/perception/obstacle_detector.py`
- Extend `HybridObstacleDetector.detect()` with optional `exclude_detections: Sequence[DetectedObject] = ()` (or automatically mask out any `yolo_detections` / `exclude_detections` with `kind == "lead_vehicle"` padded by `+8 px`) so confirmed lead vehicles are never overtaken as static obstacles.

### `src/planning/acc_planner.py`
```python
class AccPlanner:
    def __init__(self, config: Optional[AccConfig] = None) -> None: ...
    def reset(self) -> None: ...
    def update(
        self,
        leads: Sequence[DetectedObject],
        now_s: float,
        gear: str = "D",
        is_new_frame: bool = True,
    ) -> AccDecision: ...

def render_acc_overlay(
    frame_bgr: np.ndarray,
    decision: AccDecision,
    aeb_state: str = "CLEAR",
    overtake_state: str = "LANE_KEEP",
    override_hud_cmd: Optional[tuple[float, float]] = None,
) -> np.ndarray:
    """Draw teal/cyan LEAD box, compact ACC badge (non-overlapping with AEB/OVT),
    and opaque bottom-center Speed: 0% (ACC) HUD card on STOP_AND_GO."""
```

---

## 2. REST API Contracts (Additive, 100% Backward-Compatible)

### `FPV Drive` (`src/app.py`)
- **`POST /api/options`**: accepts optional `"acc_enabled": bool` (default `True`).
- **`GET /api/status`**: adds:
  - `"acc_enabled": bool`
  - `"acc_state": "CRUISE" | "FOLLOW" | "STOP_AND_GO"`
  - `"acc_gap_depth": float`

### `Overhead Drive` (`src/overhead_drive/service.py`, `types.py`)
- **`OverheadDriveConfig`** / **`POST /api/overhead_drive/config`**: accepts optional `"acc_enabled": bool` (default `True`).
- **`GET /api/overhead_drive/status`**: adds:
  - `"acc_enabled": bool`
  - `"acc_state": "CRUISE" | "FOLLOW" | "STOP_AND_GO" | "BYPASSED_R"`
  - `"acc_gap_depth": float`

---

## 3. Pit-Wall UI Contract (`src/static/index.html`, `v2_tabs.css`, `v2_tabs.js`)

| Tab | Toggle DOM ID | Status Pill DOM ID | Pill Labels |
|-----|---------------|--------------------|-------------|
| `FPV Drive` | `chkFpvAcc` | `fpvAccPill` | `ACC: CRUISE`, `ACC: FOLLOW`, `ACC: STOP`, `ACC: OFF` |
| `Overhead Drive` | `odChkAcc` | `odAccPill` | `ACC: CRUISE`, `ACC: FOLLOW`, `ACC: STOP`, `ACC: BYPASSED (R)`, `ACC: OFF` |

- Strictly `100vh` zero vertical scroll on both tabs at `1280×720`+ (`0` diff in `src/static/styles.css`).
