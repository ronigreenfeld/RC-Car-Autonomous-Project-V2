"""Real-time CPU perception & Pedestrian AEB package (Issue #6 Wave 3)."""

from src.perception.aeb_gate import PedestrianAebGate, corridor_polygon, evaluate_feet_in_corridor, render_pedestrian_overlay
from src.perception.types import AebConfig, AebDecision, AebState, DetectedKind, DetectedObject
from src.perception.worker import PerceptionWorker
from src.perception.yolo_seg_onnx import DEFAULT_ONNX_MODEL_PATH, YoloSegOnnxDetector

__all__ = [
    "AebConfig",
    "AebDecision",
    "AebState",
    "DEFAULT_ONNX_MODEL_PATH",
    "DetectedKind",
    "DetectedObject",
    "PedestrianAebGate",
    "PerceptionWorker",
    "YoloSegOnnxDetector",
    "corridor_polygon",
    "evaluate_feet_in_corridor",
    "render_pedestrian_overlay",
]
