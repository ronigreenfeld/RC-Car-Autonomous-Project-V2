"""Helper utility to export or locate local models/yolo11n-seg-480.onnx (gitignored).

Runtime inference uses onnxruntime only (zero PyTorch/Ultralytics dependency).
Run this script once if models/yolo11n-seg-480.onnx is missing on a fresh machine.
"""

from __future__ import annotations

import importlib
import shutil
from pathlib import Path

DEFAULT_MODEL_PATH = Path("models/yolo11n-seg-480.onnx")


def ensure_yolo11n_seg_onnx(target_path: Path = DEFAULT_MODEL_PATH, imgsz: int = 480) -> Path:
    """Export pretrained yolo11n-seg to ONNX at imgsz x imgsz (requires ultralytics in setup env)."""
    target_path = Path(target_path)
    if target_path.is_file():
        return target_path
    target_path.parent.mkdir(parents=True, exist_ok=True)
    ultralytics_mod = importlib.import_module("ultralytics")
    model = ultralytics_mod.YOLO("yolo11n-seg.pt")
    exported = Path(model.export(format="onnx", imgsz=int(imgsz), simplify=False, dynamic=False))
    if exported.resolve() != target_path.resolve():
        shutil.move(str(exported), str(target_path))
    return target_path


if __name__ == "__main__":
    out = ensure_yolo11n_seg_onnx()
    print(f"Ready: {out.resolve()} ({out.stat().st_size / (1024 * 1024):.2f} MB)")
