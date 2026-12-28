"""Real-time CPU perception, Pedestrian AEB & Hybrid Obstacle Detection package."""

from src.perception.aeb_gate import PedestrianAebGate, corridor_polygon, evaluate_feet_in_corridor, render_pedestrian_overlay
from src.perception.lead_vehicle_detector import (
    LeadVehicleDetector,
    LeadVehicleDetectorConfig,
    LeadVehicleDetectorProtocol,
)
from src.perception.obstacle_detector import HybridObstacleDetector, ObstacleDetectorConfig, extract_fpv_road_bounds
from src.perception.types import (
    AebConfig,
    AebDecision,
    AebState,
    DetectedKind,
    DetectedObject,
    DetectionSource,
    LateralZone,
)
from src.perception.worker import PerceptionWorker
from src.perception.yolo_seg_onnx import DEFAULT_ONNX_MODEL_PATH, YoloSegOnnxDetector

__all__ = [
    "AebConfig",
    "AebDecision",
    "AebState",
    "DEFAULT_ONNX_MODEL_PATH",
    "DetectedKind",
    "DetectedObject",
    "DetectionSource",
    "HybridObstacleDetector",
    "LateralZone",
    "LeadVehicleDetector",
    "LeadVehicleDetectorConfig",
    "LeadVehicleDetectorProtocol",
    "ObstacleDetectorConfig",
    "PedestrianAebGate",
    "PerceptionWorker",
    "YoloSegOnnxDetector",
    "corridor_polygon",
    "evaluate_feet_in_corridor",
    "extract_fpv_road_bounds",
    "render_pedestrian_overlay",
]
