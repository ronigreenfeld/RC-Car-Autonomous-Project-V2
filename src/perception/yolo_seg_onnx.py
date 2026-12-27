"""Pure ONNX Runtime (CPU) + OpenCV/NumPy wrapper for pretrained yolo11n-seg (480x480).

Zero PyTorch or Ultralytics imports at runtime. Degrades gracefully (available=False)
if onnxruntime or models/yolo11n-seg-480.onnx is absent.
"""

from __future__ import annotations

from pathlib import Path
import time
from typing import Optional

import cv2
import numpy as np

from src.perception.types import DetectedObject

DEFAULT_ONNX_MODEL_PATH = Path("models/yolo11n-seg-480.onnx")
COCO_PERSON_CLASS_ID = 0
# Vehicle classes decoded at 0 ms extra ONNX cost for Issue #9 (Lead-Vehicle ACC) — NEVER emitted as passable obstacles
COCO_VEHICLE_CLASS_NAMES: dict[int, str] = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}
COCO_VEHICLE_CLASS_IDS: frozenset[int] = frozenset(COCO_VEHICLE_CLASS_NAMES.keys())
# Common non-person, non-vehicle COCO obstacle classes extracted at 0 ms extra ONNX cost
COCO_OBSTACLE_CLASS_NAMES: dict[int, str] = {
    10: "fire_hydrant",
    11: "stop_sign",
    24: "backpack",
    26: "handbag",
    28: "suitcase",
    32: "sports_ball",
    39: "bottle",
    41: "cup",
    56: "chair",
    58: "potted_plant",
    73: "book",
    75: "vase",
    77: "teddy_bear",
}


class YoloSegOnnxDetector:
    """CPU-only YOLO11n-seg ONNX pedestrian detector with mask bottom-edge extraction."""

    def __init__(
        self,
        model_path: Optional[Path | str] = None,
        conf_thresh: float = 0.22,
        iou_thresh: float = 0.45,
        imgsz: int = 480,
    ) -> None:
        self.model_path = Path(model_path) if model_path is not None else DEFAULT_ONNX_MODEL_PATH
        self.conf_thresh = float(conf_thresh)
        self.iou_thresh = float(iou_thresh)
        self.imgsz = int(imgsz)
        self._session = None
        self._input_name: str = "images"
        self._available: bool = False
        self._status_note: str = "uninitialized"
        self.last_infer_ms: float = 0.0
        self._init_session()

    def _init_session(self) -> None:
        if not self.model_path.is_file():
            self._available = False
            self._status_note = f"model missing: {self.model_path}"
            return
        try:
            import onnxruntime as ort  # type: ignore

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            self._session = ort.InferenceSession(
                str(self.model_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            inp = self._session.get_inputs()[0]
            self._input_name = inp.name
            if len(inp.shape) == 4 and isinstance(inp.shape[2], int) and inp.shape[2] > 0:
                self.imgsz = int(inp.shape[2])
            self._available = True
            self._status_note = f"ready ({self.model_path.name}, {self.imgsz}px)"
        except Exception as exc:
            self._session = None
            self._available = False
            self._status_note = f"onnxruntime unavailable: {exc}"

    @property
    def available(self) -> bool:
        return self._available

    @property
    def status_note(self) -> str:
        return self._status_note

    def _letterbox(self, bgr: np.ndarray) -> tuple[np.ndarray, float, int, int]:
        h, w = bgr.shape[:2]
        sz = self.imgsz
        scale = min(float(sz) / max(1.0, float(w)), float(sz) / max(1.0, float(h)))
        nw = int(round(w * scale))
        nh = int(round(h * scale))
        resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((sz, sz, 3), 114, dtype=np.uint8)
        pad_x = (sz - nw) // 2
        pad_y = (sz - nh) // 2
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        blob = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, :, :, :]
        return np.ascontiguousarray(blob), scale, pad_x, pad_y

    def detect(
        self,
        frame_bgr: np.ndarray,
        conf_thresh: Optional[float] = None,
        include_obstacles: bool = False,
        obstacle_conf_thresh: float = 0.30,
        include_vehicles: bool = False,
        vehicle_conf_thresh: float = 0.30,
    ) -> list[DetectedObject]:
        """Run synchronous CPU ONNX inference and return pedestrian (and optional obstacle/vehicle) detections."""
        if not self._available or self._session is None or frame_bgr is None or frame_bgr.size == 0:
            return []

        t0 = time.perf_counter()
        orig_h, orig_w = frame_bgr.shape[:2]
        thr = self.conf_thresh if conf_thresh is None else float(conf_thresh)
        blob, scale, pad_x, pad_y = self._letterbox(frame_bgr)

        outputs = self._session.run(None, {self._input_name: blob})
        preds = outputs[0][0].T  # (N_anchors, 4 + 80 + 32)
        protos = outputs[1][0]  # (32, ph, pw)

        proto_h, proto_w = protos.shape[1], protos.shape[2]
        proto_scale_x = float(proto_w) / float(self.imgsz)
        proto_scale_y = float(proto_h) / float(self.imgsz)

        def _decode_class_candidates(
            cand_arr: np.ndarray,
            score_arr: np.ndarray,
            cls_ids: np.ndarray,
            min_thr: float,
            kind_str: str,
            source_str: str,
        ) -> list[DetectedObject]:
            if len(cand_arr) == 0:
                return []
            cx, cy, bw, bh = cand_arr[:, 0], cand_arr[:, 1], cand_arr[:, 2], cand_arr[:, 3]
            x1_lb = cx - 0.5 * bw
            y1_lb = cy - 0.5 * bh
            x2_lb = cx + 0.5 * bw
            y2_lb = cy + 0.5 * bh
            nms_boxes = np.stack([x1_lb, y1_lb, bw, bh], axis=1).tolist()
            nms_indices = cv2.dnn.NMSBoxes(nms_boxes, score_arr.tolist(), min_thr, self.iou_thresh)
            if len(nms_indices) == 0:
                return []
            flat_idx = np.asarray(nms_indices).reshape(-1)
            out_list: list[DetectedObject] = []
            for idx in flat_idx:
                conf = float(score_arr[idx])
                bx1 = int(np.clip(round((float(x1_lb[idx]) - pad_x) / scale), 0, orig_w - 1))
                by1 = int(np.clip(round((float(y1_lb[idx]) - pad_y) / scale), 0, orig_h - 1))
                bx2 = int(np.clip(round((float(x2_lb[idx]) - pad_x) / scale), 0, orig_w - 1))
                by2 = int(np.clip(round((float(y2_lb[idx]) - pad_y) / scale), 0, orig_h - 1))
                if bx2 <= bx1 + 2 or by2 <= by1 + 2:
                    continue

                mc = cand_arr[idx, 84:116]
                px1 = int(np.clip(np.floor(float(x1_lb[idx]) * proto_scale_x), 0, proto_w - 1))
                py1 = int(np.clip(np.floor(float(y1_lb[idx]) * proto_scale_y), 0, proto_h - 1))
                px2 = int(np.clip(np.ceil(float(x2_lb[idx]) * proto_scale_x), px1 + 1, proto_w))
                py2 = int(np.clip(np.ceil(float(y2_lb[idx]) * proto_scale_y), py1 + 1, proto_h))

                sub_protos = protos[:, py1:py2, px1:px2]
                mask_logit = np.tensordot(mc, sub_protos, axes=([0], [0]))
                mask_prob = 1.0 / (1.0 + np.exp(-np.clip(mask_logit, -20.0, 20.0)))

                box_w = max(1, bx2 - bx1)
                box_h = max(1, by2 - by1)
                mask_box = cv2.resize(mask_prob.astype(np.float32), (box_w, box_h), interpolation=cv2.INTER_LINEAR)
                mask_bin = (mask_box > 0.50).astype(np.uint8) * 255

                ys, xs = np.where(mask_bin > 0)
                if len(ys) >= 8:
                    max_y = int(ys.max())
                    bot_xs = xs[ys >= max(0, max_y - 2)]
                    feet_x = float(bx1) + float(np.mean(bot_xs))
                    feet_y = float(by1) + float(max_y)
                    contours, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    contour_pts: list[tuple[int, int]] = []
                    if contours:
                        best_c = max(contours, key=cv2.contourArea)
                        approx = cv2.approxPolyDP(best_c, 2.0, True)
                        contour_pts = [(int(bx1 + p[0][0]), int(by1 + p[0][1])) for p in approx]
                else:
                    feet_x = 0.5 * (bx1 + bx2)
                    feet_y = float(by2)
                    contour_pts = []

                cid = int(cls_ids[idx])
                if cid == COCO_PERSON_CLASS_ID:
                    lbl = "person"
                elif cid in COCO_VEHICLE_CLASS_NAMES:
                    lbl = COCO_VEHICLE_CLASS_NAMES[cid]
                else:
                    lbl = COCO_OBSTACLE_CLASS_NAMES.get(cid, f"obj_{cid}")
                out_list.append(
                    DetectedObject(
                        kind=kind_str,  # type: ignore[arg-type]
                        label=lbl,
                        confidence=conf,
                        bbox=(bx1, by1, bx2, by2),
                        mask_bottom_xy=(feet_x, feet_y),
                        mask_contour=contour_pts,
                        source=source_str,  # type: ignore[arg-type]
                    )
                )
            return out_list

        results: list[DetectedObject] = []

        # 1. COCO class 0 = person (always decoded)
        person_scores = preds[:, 4 + COCO_PERSON_CLASS_ID]
        p_mask = person_scores >= thr
        if np.any(p_mask):
            results.extend(
                _decode_class_candidates(
                    preds[p_mask],
                    person_scores[p_mask],
                    np.zeros(int(np.sum(p_mask)), dtype=np.int32),
                    thr,
                    "pedestrian",
                    "yolo_person",
                )
            )

        # 2. Optional zero-cost non-person, non-vehicle COCO obstacle extraction (Layer 1)
        if include_obstacles:
            obs_ids = sorted(COCO_OBSTACLE_CLASS_NAMES.keys())
            obs_cols = [4 + cid for cid in obs_ids]
            obs_mat = preds[:, obs_cols]
            best_local = np.argmax(obs_mat, axis=1)
            best_scores = obs_mat[np.arange(len(preds)), best_local]
            # Exclude anchors where person or vehicle classes score higher
            veh_cols = [4 + cid for cid in COCO_VEHICLE_CLASS_IDS]
            veh_max = np.max(preds[:, veh_cols], axis=1)
            o_mask = (
                (best_scores >= float(obstacle_conf_thresh))
                & (best_scores > person_scores)
                & (best_scores > veh_max)
            )
            if np.any(o_mask):
                chosen_ids = np.array([obs_ids[i] for i in best_local[o_mask]], dtype=np.int32)
                results.extend(
                    _decode_class_candidates(
                        preds[o_mask],
                        best_scores[o_mask],
                        chosen_ids,
                        float(obstacle_conf_thresh),
                        "obstacle",
                        "yolo_obj",
                    )
                )

        # 3. Optional zero-cost COCO vehicle extraction (Layer 1 for Lead-Vehicle ACC)
        if include_vehicles:
            veh_ids = sorted(COCO_VEHICLE_CLASS_NAMES.keys())
            veh_cols = [4 + cid for cid in veh_ids]
            veh_mat = preds[:, veh_cols]
            best_v_local = np.argmax(veh_mat, axis=1)
            best_v_scores = veh_mat[np.arange(len(preds)), best_v_local]
            v_mask = (best_v_scores >= float(vehicle_conf_thresh)) & (best_v_scores > person_scores)
            if np.any(v_mask):
                chosen_v_ids = np.array([veh_ids[i] for i in best_v_local[v_mask]], dtype=np.int32)
                results.extend(
                    _decode_class_candidates(
                        preds[v_mask],
                        best_v_scores[v_mask],
                        chosen_v_ids,
                        float(vehicle_conf_thresh),
                        "lead_vehicle",
                        "yolo_vehicle",
                    )
                )

        results.sort(key=lambda d: d.confidence, reverse=True)
        self.last_infer_ms = (time.perf_counter() - t0) * 1000.0
        return results
