"""2-Layer Hybrid Non-Pedestrian Obstacle Detector (YOLO obj + Color-Agnostic CIE Lab).

Strictly pixel-derived (zero simulator ground truth) and CPU-real-time (< 3.0 ms/frame):
  - Layer 1: Free non-person, non-vehicle COCO detections from existing yolo11n-seg-480.onnx pass.
  - Layer 2: Color-agnostic CIE Lab road-surface anomaly detector with robust median sampling
    (ignoring large foreground blobs & padded YOLO person masks) and achromatic dash suppression.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Optional, Sequence

import cv2
import numpy as np

from src.perception.types import DetectedObject, LateralZone


@dataclass
class ObstacleDetectorConfig:
    """Camera-aware corridor & CIE Lab road-anomaly thresholds."""

    horizon_y: float = 202.0  # 202.0 for FPV Drive / live camera; 115.0 for Overhead FPV PiP
    corridor_top_y_offset_px: float = 12.0  # Stay below horizon wall pillars
    corridor_top_half_w_frac: float = 0.11
    corridor_bot_half_w_frac: float = 0.440
    corridor_edge_margin_px: int = 8  # Inward margin to suppress outer road curbs on curves
    person_pad_px: int = 10  # Safety padding around YOLO person masks/bboxes
    lab_chroma_thresh: float = 26.0  # Minimum Lab chroma delta vs sampled road (color-agnostic)
    min_chroma_from_neutral: float = 22.0  # Reject achromatic dashes & neutral glare reflections (cones/blocks >= 45)
    lab_luma_thresh: float = 56.0  # Secondary lightness delta for upright achromatic 3D blocks
    enable_achromatic_blocks: bool = False  # Opt-in for solid neutral blocks; False avoids dash FPs on curves
    min_area_px: int = 125
    min_width_px: int = 11
    min_height_px: int = 14
    min_aspect_ratio: float = 0.56  # Reject flat horizontal floor-edge / racing-curb strips on curves
    min_extent: float = 0.34  # Reject thin diagonal curved road-edge ribbons
    max_area_frac: float = 0.30
    yolo_obj_min_conf: float = 0.30
    max_yolo_obj_width_frac: float = 0.50  # Reject wide room walls/baseboards (e.g., 412px wood wall)
    dedup_iou_thresh: float = 0.35
    person_grace_s: float = 1.0  # Hold last YOLO person mask briefly so close-range dropout never reclassifies legs as OBS

    @classmethod
    def for_overhead_sim(cls) -> "ObstacleDetectorConfig":
        """Matched to ClosedLoopOverheadSim nose FPV PiP (horizon_y=115)."""
        return cls(
            horizon_y=115.0,
            corridor_top_y_offset_px=12.0,
            corridor_top_half_w_frac=0.012,
            corridor_bot_half_w_frac=0.142,
            corridor_edge_margin_px=5,
            min_area_px=110,
            min_width_px=10,
            min_height_px=12,
        )


def _corridor_x_bounds(y: float, frame_w: int, frame_h: int, cfg: ObstacleDetectorConfig) -> tuple[float, float]:
    y_top = float(cfg.horizon_y) + float(cfg.corridor_top_y_offset_px)
    denom = max(1.0, float(frame_h - 1) - y_top)
    t = float(np.clip((y - y_top) / denom, 0.0, 1.0))
    cx = 0.5 * float(frame_w)
    hw = (cfg.corridor_top_half_w_frac * (1.0 - t) + cfg.corridor_bot_half_w_frac * t) * float(frame_w)
    return cx - hw, cx + hw


def _bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return float(inter) / float(area_a + area_b - inter)


def _bbox_overlaps_excl(cand: tuple[int, int, int, int], excl: tuple[int, int, int, int]) -> bool:
    """True if candidate significantly overlaps OR is mostly contained inside an excluded ped/lead box."""
    ix1, iy1 = max(cand[0], excl[0]), max(cand[1], excl[1])
    ix2, iy2 = min(cand[2], excl[2]), min(cand[3], excl[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return False
    area_c = max(1, (cand[2] - cand[0]) * (cand[3] - cand[1]))
    area_e = max(1, (excl[2] - excl[0]) * (excl[3] - excl[1]))
    iou = float(inter) / float(area_c + area_e - inter)
    contain = float(inter) / float(area_c)
    return (iou > 0.15) or (contain >= 0.45)


def _interp_x_at_y(pts: Sequence[tuple[float, float]], fy: float) -> Optional[float]:
    """Interpolate (or gently extrapolate near top/bottom) polyline x at image row fy."""
    if not pts or len(pts) < 2:
        return None
    # Sort ascending by y
    ordered = sorted(pts, key=lambda p: p[1])
    y0, y1 = ordered[0][1], ordered[-1][1]
    if fy < y0 - 24.0 or fy > y1 + 30.0:
        return None
    if fy <= y0:
        # Gentle linear extrapolation from top two distinct points
        p0, p1 = ordered[0], ordered[1]
        dy = p1[1] - p0[1]
        if abs(dy) < 1e-3:
            return float(p0[0])
        return float(p0[0] + (p1[0] - p0[0]) * ((fy - p0[1]) / dy))
    if fy >= y1:
        p0, p1 = ordered[-2], ordered[-1]
        dy = p1[1] - p0[1]
        if abs(dy) < 1e-3:
            return float(p1[0])
        return float(p1[0] + (p1[0] - p0[0]) * ((fy - p1[1]) / dy))
    for i in range(len(ordered) - 1):
        ya, yb = ordered[i][1], ordered[i + 1][1]
        if ya <= fy <= yb:
            dy = yb - ya
            t = 0.0 if abs(dy) < 1e-3 else (fy - ya) / dy
            return float(ordered[i][0] + t * (ordered[i + 1][0] - ordered[i][0]))
    return None


def extract_fpv_road_bounds(
    vision_controller: Any,
    frame_w: int,
    frame_h: int,
) -> Optional[dict[str, list[tuple[float, float]]]]:
    """Read-only extraction of projected FPV left/right road border polylines from VisionCore.

    Uses VisionCore's already-computed BEV road geometry (`_last_overlay_ctx`) without modifying
    `src/vision_core.py`. Returns `{"left": [(x, y), ...], "right": [(x, y), ...]}` in FPV pixels,
    or `None` when track is lost or unavailable.
    """
    ctx = getattr(vision_controller, "_last_overlay_ctx", None)
    proj_fn = getattr(vision_controller, "_project_bev_to_orig", None)
    if not isinstance(ctx, dict) or proj_fn is None or bool(ctx.get("track_lost", False)):
        return None

    left_bev = ctx.get("left_edge_bev")
    right_bev = ctx.get("right_edge_bev")
    poly = ctx.get("poly_coeffs")

    if (not left_bev or not right_bev) and poly is not None:
        hw = float(getattr(vision_controller, "_lane_half_width_ema", 68.0))
        cfg_vc = getattr(vision_controller, "cfg", None)
        bev_h = int(getattr(cfg_vc, "bev_height", 251))
        ys = np.linspace(18.0, float(bev_h - 10), 14)
        cxs = np.polyval(poly, ys)
        if not left_bev:
            left_bev = [(float(cx - hw), float(y)) for cx, y in zip(cxs, ys)]
        if not right_bev:
            right_bev = [(float(cx + hw), float(y)) for cx, y in zip(cxs, ys)]

    if not left_bev or not right_bev:
        return None

    try:
        left_fpv = [(float(p[0]), float(p[1])) for p in proj_fn(left_bev, frame_w, frame_h)]
        right_fpv = [(float(p[0]), float(p[1])) for p in proj_fn(right_bev, frame_w, frame_h)]
    except Exception:
        return None

    if len(left_fpv) < 2 or len(right_fpv) < 2:
        return None
    return {"left": left_fpv, "right": right_fpv}


class HybridObstacleDetector:
    """CPU-only 2-layer hybrid obstacle detector returning dual-side clearance metrics."""

    def __init__(self, config: Optional[ObstacleDetectorConfig] = None) -> None:
        self.cfg = config or ObstacleDetectorConfig()
        self.last_detect_ms: float = 0.0
        self._cached_shape: tuple[int, int] = (0, 0)
        self._roi_bounds: tuple[int, int, int, int] = (0, 0, 0, 0)
        self._corridor_mask_roi: Optional[np.ndarray] = None
        self._sample_mask_roi: Optional[np.ndarray] = None
        self._corridor_area: int = 1
        self._k_open = np.ones((3, 3), np.uint8)
        self._k_close = np.ones((5, 5), np.uint8)
        self._last_ped_dets: list[DetectedObject] = []
        self._last_ped_s: float = -1e9

    def reset(self) -> None:
        """Clear cached person-exclusion grace history."""
        self._last_ped_dets = []
        self._last_ped_s = -1e9

    def _ensure_masks(self, frame_h: int, frame_w: int) -> None:
        if self._cached_shape == (frame_h, frame_w) and self._corridor_mask_roi is not None:
            return
        cfg = self.cfg
        y_top = int(np.clip(round(cfg.horizon_y + cfg.corridor_top_y_offset_px), 0, frame_h - 10))
        y_bot = frame_h - 1
        xl_t, xr_t = _corridor_x_bounds(float(y_top), frame_w, frame_h, cfg)
        xl_b, xr_b = _corridor_x_bounds(float(y_bot), frame_w, frame_h, cfg)

        x0 = int(np.clip(math.floor(min(xl_t, xl_b)) - 4, 0, frame_w - 1))
        x1 = int(np.clip(math.ceil(max(xr_t, xr_b)) + 4, x0 + 4, frame_w))
        roi_w = x1 - x0
        roi_h = frame_h - y_top

        m_edge = float(cfg.corridor_edge_margin_px)
        poly = np.array(
            [
                [xl_t + m_edge * 0.5 - x0, 0.0],
                [xr_t - m_edge * 0.5 - x0, 0.0],
                [xr_b - m_edge - x0, float(roi_h - 1)],
                [xl_b + m_edge - x0, float(roi_h - 1)],
            ],
            dtype=np.int32,
        )
        corr = np.zeros((roi_h, roi_w), dtype=np.uint8)
        cv2.fillConvexPoly(corr, poly, 255)

        # Inner 70% corridor mask for clean road-surface Lab sampling
        cx_roi = 0.5 * float(frame_w) - x0
        hw_t_in = 0.35 * (xr_t - xl_t)
        hw_b_in = 0.35 * (xr_b - xl_b)
        poly_in = np.array(
            [
                [cx_roi - hw_t_in, float(int(roi_h * 0.12))],
                [cx_roi + hw_t_in, float(int(roi_h * 0.12))],
                [cx_roi + hw_b_in, float(roi_h - 1)],
                [cx_roi - hw_b_in, float(roi_h - 1)],
            ],
            dtype=np.int32,
        )
        samp = np.zeros((roi_h, roi_w), dtype=np.uint8)
        cv2.fillConvexPoly(samp, poly_in, 255)

        self._cached_shape = (frame_h, frame_w)
        self._roi_bounds = (x0, y_top, x1, frame_h)
        self._corridor_mask_roi = corr
        self._sample_mask_roi = samp
        self._corridor_area = max(1, int(np.count_nonzero(corr)))

    def _annotate_clearance(
        self,
        bbox: tuple[int, int, int, int],
        feet_xy: tuple[float, float],
        frame_w: int,
        frame_h: int,
        road_bounds: Optional[dict[str, list[tuple[float, float]]]] = None,
    ) -> tuple[bool, float, LateralZone, float, float]:
        cfg = self.cfg
        fx, fy = float(feet_xy[0]), float(feet_xy[1])
        y_top = float(cfg.horizon_y) + float(cfg.corridor_top_y_offset_px)
        depth_norm = (fy - float(cfg.horizon_y)) / max(1.0, float(frame_h) - float(cfg.horizon_y))
        if fy < y_top or depth_norm < 0.0:
            return False, depth_norm, "unknown", 0.0, 0.0

        x_l, x_r = _corridor_x_bounds(fy, frame_w, frame_h, cfg)
        in_corr = (x_l <= fx <= x_r)

        # Anchor lateral clearance to the real detected road borders when available
        # so off-track floor outside a curve border is NEVER counted as passing space.
        ref_l, ref_r = x_l, x_r
        if road_bounds is not None:
            rx_l = _interp_x_at_y(road_bounds.get("left", ()), fy)
            rx_r = _interp_x_at_y(road_bounds.get("right", ()), fy)
            if rx_l is not None and rx_r is not None and (rx_r - rx_l) >= 32.0:
                ref_l, ref_r = rx_l, rx_r
                # Require obstacle ground-contact to actually sit inside the detected road lane
                if fx < (rx_l - 8.0) or fx > (rx_r + 8.0):
                    in_corr = False

        corr_w = max(8.0, ref_r - ref_l)
        left_cl = float(np.clip((float(bbox[0]) - ref_l) / corr_w, 0.0, 1.0))
        right_cl = float(np.clip((ref_r - float(bbox[2])) / corr_w, 0.0, 1.0))

        if right_cl + 0.08 < left_cl:
            zone: LateralZone = "right"
        elif left_cl + 0.08 < right_cl:
            zone = "left"
        else:
            zone = "center"
        return in_corr, depth_norm, zone, left_cl, right_cl

    def detect(
        self,
        frame_bgr: np.ndarray,
        yolo_detections: Sequence[DetectedObject] = (),
        exclude_detections: Sequence[DetectedObject] = (),
        now_s: Optional[float] = None,
        road_bounds: Optional[dict[str, list[tuple[float, float]]]] = None,
    ) -> list[DetectedObject]:
        """Run 2-layer hybrid obstacle detection strictly from pixels + optional YOLO/exclusion output."""
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        t0 = time.perf_counter()
        cur_s = t0 if now_s is None else float(now_s)
        frame_h, frame_w = frame_bgr.shape[:2]
        self._ensure_masks(frame_h, frame_w)
        assert self._corridor_mask_roi is not None and self._sample_mask_roi is not None

        cfg = self.cfg
        x0, y0, x1, y1 = self._roi_bounds
        roi_w, roi_h = x1 - x0, y1 - y0

        # Refresh or retain recent YOLO person detections across brief close-range dropouts (~1.0s)
        live_peds = [yd for yd in yolo_detections if yd.kind == "pedestrian"]
        if live_peds:
            self._last_ped_dets = list(live_peds)
            self._last_ped_s = cur_s
            grace_peds: list[DetectedObject] = []
        elif self._last_ped_dets and (cur_s - self._last_ped_s) <= float(cfg.person_grace_s):
            grace_peds = list(self._last_ped_dets)
        else:
            self._last_ped_dets = []
            grace_peds = []

        # Build padded exclusion mask inside ROI for pedestrians (PedestrianAebGate) and lead vehicles (AccPlanner)
        excl_boxes: list[tuple[int, int, int, int]] = []
        person_excl = np.zeros((roi_h, roi_w), dtype=np.uint8)
        pad = int(cfg.person_pad_px)
        for yd in list(yolo_detections) + grace_peds + list(exclude_detections):
            if yd.kind not in ("pedestrian", "lead_vehicle"):
                continue
            if yd.kind == "pedestrian":
                px_pad, py_pad = pad, pad
            else:
                bw = max(1, yd.bbox[2] - yd.bbox[0])
                bh = max(1, yd.bbox[3] - yd.bbox[1])
                px_pad = max(18, int(round(0.25 * bw)))
                py_pad = max(18, int(round(0.28 * bh)))
            px1 = max(0, yd.bbox[0] - px_pad)
            py1 = max(0, yd.bbox[1] - py_pad)
            px2 = min(frame_w, yd.bbox[2] + px_pad)
            py2 = min(frame_h, yd.bbox[3] + py_pad)
            excl_boxes.append((px1, py1, px2, py2))
            rx1 = max(0, px1 - x0)
            ry1 = max(0, py1 - y0)
            rx2 = min(roi_w, px2 - x0)
            ry2 = min(roi_h, py2 - y0)
            if rx2 > rx1 and ry2 > ry1:
                person_excl[ry1:ry2, rx1:rx2] = 255
            if len(yd.mask_contour) >= 3:
                pts = np.array([[pt[0] - x0, pt[1] - y0] for pt in yd.mask_contour], dtype=np.int32)
                cv2.fillPoly(person_excl, [pts], 255)

        # Layer 1: Retain in-corridor non-person YOLO obstacle detections (0 ms extra ONNX cost)
        merged: list[DetectedObject] = []
        for yd in yolo_detections:
            if yd.kind != "obstacle" or yd.confidence < cfg.yolo_obj_min_conf:
                continue
            # Double-check zero overlap or containment inside any padded pedestrian or lead_vehicle box
            if any(_bbox_overlaps_excl(yd.bbox, pb) for pb in excl_boxes):
                continue
            yw = yd.bbox[2] - yd.bbox[0]
            # Reject wide background walls/baseboards or room furniture touching outer frame edges near horizon
            if float(yw) > float(cfg.max_yolo_obj_width_frac) * float(frame_w):
                continue
            if (yd.bbox[0] <= 2 or yd.bbox[2] >= frame_w - 2) and yd.mask_bottom_xy[1] <= cfg.horizon_y + 40.0:
                continue
            in_c, depth, zone, l_cl, r_cl = self._annotate_clearance(
                yd.bbox, yd.mask_bottom_xy, frame_w, frame_h, road_bounds=road_bounds
            )
            if not in_c or depth < 0.14:
                continue
            merged.append(
                DetectedObject(
                    kind="obstacle",
                    label=yd.label,
                    confidence=yd.confidence,
                    bbox=yd.bbox,
                    mask_bottom_xy=yd.mask_bottom_xy,
                    mask_contour=yd.mask_contour,
                    in_corridor=True,
                    corridor_depth_norm=depth,
                    source="yolo_obj",
                    lateral_zone=zone,
                    left_clearance_frac=l_cl,
                    right_clearance_frac=r_cl,
                )
            )

        # Layer 2: Color-Agnostic CIE Lab Road-Anomaly Detection
        roi_bgr = frame_bgr[y0:y1, x0:x1]
        roi_lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)
        L_ch = roi_lab[:, :, 0].astype(np.float32)
        a_ch = roi_lab[:, :, 1].astype(np.float32)
        b_ch = roi_lab[:, :, 2].astype(np.float32)

        # Robust road-surface median sampling: exclude person masks, extreme dark/bright dashes, and large chroma blobs
        valid_sample = (self._sample_mask_roi > 0) & (person_excl == 0)
        # Subsample every 2nd pixel for < 1.5 ms speed
        s_mask = valid_sample[::2, ::2]
        if int(np.count_nonzero(s_mask)) >= 40:
            s_L = L_ch[::2, ::2][s_mask]
            s_a = a_ch[::2, ::2][s_mask]
            s_b = b_ch[::2, ::2][s_mask]

            # Step 1: Reject dark/bright outlier stripes (black dashes / white curbs) via trimmed L band
            l_med0 = float(np.median(s_L))
            c_raw = np.hypot(s_a - 128.0, s_b - 128.0)
            c_p60 = float(np.percentile(c_raw, 60.0))
            inlier = (np.abs(s_L - l_med0) <= 28.0) & (c_raw <= c_p60 + 18.0)
            if int(np.count_nonzero(inlier)) >= 25:
                road_L = float(np.median(s_L[inlier]))
                road_a = float(np.median(s_a[inlier]))
                road_b = float(np.median(s_b[inlier]))
            else:
                road_L = l_med0
                road_a = float(np.median(s_a))
                road_b = float(np.median(s_b))

            dC = np.hypot(a_ch - road_a, b_ch - road_b)
            C_abs = np.hypot(a_ch - 128.0, b_ch - 128.0)

            # Suppress dark/low-luminance ink dashes & lane borders under warm room lighting on bright mats
            # (black ink on warm-lit pink/white mat has L << road_L and mild brownish tint C_abs < 42)
            dark_ink_line = (road_L >= 115.0) & (L_ch < (road_L - 42.0)) & (C_abs < 42.0)

            # Chromatic foreign objects of ANY hue (cones, blocks, cups, boxes) — suppresses black/white dashes cleanly
            anom = (
                (self._corridor_mask_roi > 0)
                & (person_excl == 0)
                & (~dark_ink_line)
                & (dC >= float(cfg.lab_chroma_thresh))
                & (C_abs >= float(cfg.min_chroma_from_neutral))
            )
            anom_u8 = anom.astype(np.uint8) * 255
            anom_u8 = cv2.morphologyEx(anom_u8, cv2.MORPH_OPEN, self._k_open)
            anom_u8 = cv2.morphologyEx(anom_u8, cv2.MORPH_CLOSE, self._k_close)

            contours, _ = cv2.findContours(anom_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            max_area = int(round(self._corridor_area * float(cfg.max_area_frac)))

            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < cfg.min_area_px or area > max_area:
                    continue
                rx, ry, rw, rh = cv2.boundingRect(cnt)
                if rw < cfg.min_width_px or rh < cfg.min_height_px:
                    continue
                if (float(rh) / max(1.0, float(rw))) < float(cfg.min_aspect_ratio):
                    continue
                if (float(area) / max(1.0, float(rw * rh))) < float(cfg.min_extent):
                    continue
                bx1, by1 = x0 + rx, y0 + ry
                bx2, by2 = bx1 + rw, by1 + rh
                bbox = (bx1, by1, bx2, by2)
                if any(_bbox_overlaps_excl(bbox, pb) for pb in excl_boxes):
                    continue
                # Deduplicate against Layer 1 YOLO detections
                if any(_bbox_iou(bbox, m.bbox) >= cfg.dedup_iou_thresh for m in merged):
                    continue

                # Accurate ground-contact feet from bottom-most contour points
                pts_flat = cnt.reshape(-1, 2)
                max_ry = int(pts_flat[:, 1].max())
                bot_xs = pts_flat[pts_flat[:, 1] >= max_ry - 2, 0]
                feet_xy = (float(x0) + float(np.mean(bot_xs)), float(y0 + max_ry))

                in_c, depth, zone, l_cl, r_cl = self._annotate_clearance(
                    bbox, feet_xy, frame_w, frame_h, road_bounds=road_bounds
                )
                if not in_c:
                    continue
                # Reject off-road floor wedges sliced by the bottom/outer trapezoid corner on sharp curves
                touches_outer_edge = (l_cl < 0.05) or (r_cl < 0.05)
                touches_roi_bot = by2 >= frame_h - 2
                if touches_outer_edge and (touches_roi_bot or rw >= 60):
                    continue

                # Confidence scaled from mean chroma separation inside blob
                sub_dc = dC[ry : ry + rh, rx : rx + rw]
                mean_dc = float(np.mean(sub_dc)) if sub_dc.size > 0 else cfg.lab_chroma_thresh
                conf = float(np.clip(0.45 + (mean_dc - cfg.lab_chroma_thresh) / 90.0, 0.45, 0.96))

                approx = cv2.approxPolyDP(cnt, 2.0, True)
                contour_pts = [(int(x0 + p[0][0]), int(y0 + p[0][1])) for p in approx]

                merged.append(
                    DetectedObject(
                        kind="obstacle",
                        label="obstacle",
                        confidence=conf,
                        bbox=bbox,
                        mask_bottom_xy=feet_xy,
                        mask_contour=contour_pts,
                        in_corridor=True,
                        corridor_depth_norm=depth,
                        source="road_anomaly",
                        lateral_zone=zone,
                        left_clearance_frac=l_cl,
                        right_clearance_frac=r_cl,
                    )
                )

        # Closest obstacles (highest corridor depth) first
        merged.sort(key=lambda d: d.corridor_depth_norm, reverse=True)
        self.last_detect_ms = (time.perf_counter() - t0) * 1000.0
        return merged
