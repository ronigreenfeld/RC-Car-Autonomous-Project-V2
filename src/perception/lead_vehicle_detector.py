"""Swappable 2-Layer Lead-Vehicle Detector (Layer 1 YOLO Vehicle + Layer 2 Rear-Marker Fallback).

Strictly pixel-derived (zero simulator ground truth) and CPU-real-time (< 2.5 ms/frame):
  - Layer 1 (`source="yolo_vehicle"`): Free COCO vehicle classes ({car, motorcycle, bus, truck})
    extracted from the existing yolo11n-seg-480.onnx pass at 0 ms extra ONNX cost.
  - Layer 2 (`source="rear_marker"`, opt-out via `enable_rear_marker_fallback=True`):
    Temporary simulator/miniature-RC visual fallback detecting paired horizontal symmetric red
    taillights inside the forward road corridor. Explicitly isolated behind
    `LeadVehicleDetectorProtocol` so it can be recalibrated, disabled, or replaced with a
    fine-tuned ONNX model on live hardware without touching `AccPlanner`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Optional, Protocol, Sequence

import cv2
import numpy as np

from src.perception.types import DetectedObject


class LeadVehicleDetectorProtocol(Protocol):
    """Clean swap boundary consumed by pipelines and tests without coupling to AccPlanner."""

    def detect(
        self,
        frame_bgr: np.ndarray,
        yolo_detections: Sequence[DetectedObject] = (),
        now_s: Optional[float] = None,
    ) -> list[DetectedObject]: ...


@dataclass
class LeadVehicleDetectorConfig:
    """Camera-aware corridor & 2-layer lead-vehicle detector parameters."""

    horizon_y: float = 202.0  # 202.0 for FPV Drive / live camera; 115.0 for Overhead FPV PiP
    corridor_top_y_offset_px: float = -2.0  # Allow far-range lead detections near horizon while staying on-road
    corridor_top_half_w_frac: float = 0.44  # Wide enough to track a lead car around 90-deg left/right hairpins
    corridor_bot_half_w_frac: float = 0.50  # Full lower-frame width for close-range bumper & curve continuity
    yolo_vehicle_min_conf: float = 0.30
    max_yolo_vehicle_width_frac: float = 0.65  # Reject full-frame wall/mat false positives (e.g., 636px wide)
    enable_rear_marker_fallback: bool = True  # Temporary sim/miniature fallback; toggle off for pure Layer 1
    enable_red_taillights: bool = True  # Keep True in sim; False in Live FPV so red/orange cones never trigger ACC
    person_pad_px: int = 10  # Safety padding excluding YOLO person masks/bboxes
    min_pair_sep_px: int = 8  # Far-range paired taillight separation
    max_pair_sep_px: int = 480  # Generous close-range separation (~0.75 * 640) right before bumper contact
    max_pair_dy_px: int = 16
    dedup_iou_thresh: float = 0.35
    exclusion_grace_s: float = 0.35  # Hold last confirmed lead bbox briefly to prevent flicker swerves
    exclusion_grace_ticks: int = 4

    @classmethod
    def for_live_fpv(cls) -> "LeadVehicleDetectorConfig":
        """Live physical FPV profile: YOLO vehicle + royal-blue underglow LEDs (red taillights disabled)."""
        return cls(
            horizon_y=202.0,
            enable_red_taillights=False,
        )

    @classmethod
    def for_overhead_sim(cls) -> "LeadVehicleDetectorConfig":
        """Calibrated to ClosedLoopOverheadSim nose FPV PiP (horizon_y=115)."""
        return cls(
            horizon_y=115.0,
            corridor_top_y_offset_px=-2.0,
            corridor_top_half_w_frac=0.08,
            corridor_bot_half_w_frac=0.34,
            min_pair_sep_px=7,
            max_pair_sep_px=360,
            max_pair_dy_px=12,
        )


def _corridor_x_bounds(y: float, frame_w: int, frame_h: int, cfg: LeadVehicleDetectorConfig) -> tuple[float, float]:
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


class LeadVehicleDetector:
    """CPU-only 2-layer swappable lead-vehicle detector with flicker-grace obstacle exclusions."""

    def __init__(self, config: Optional[LeadVehicleDetectorConfig] = None) -> None:
        self.cfg = config or LeadVehicleDetectorConfig()
        self.last_detect_ms: float = 0.0
        self._last_confirmed: list[DetectedObject] = []
        self._last_confirmed_s: float = -1e9
        self._missed_ticks: int = 0
        self._k_close = np.ones((3, 3), np.uint8)

    def reset(self) -> None:
        """Clear cached exclusion grace history (call on IDLE / E-STOP / gear shift)."""
        self._last_confirmed = []
        self._last_confirmed_s = -1e9
        self._missed_ticks = 0

    def get_obstacle_exclusions(self, now_s: Optional[float] = None) -> list[DetectedObject]:
        """Return confirmed lead_vehicle detections held across a brief grace window (~2 ticks / 0.2s).

        Pass this list into `HybridObstacleDetector.detect(..., exclude_detections=...)` so a
        1-frame detector flicker never causes `AdaptiveOvertakePlanner` to swerve around the lead car.
        """
        if not self._last_confirmed:
            return []
        if self._missed_ticks > int(self.cfg.exclusion_grace_ticks):
            return []
        if now_s is not None and (float(now_s) - self._last_confirmed_s) > float(self.cfg.exclusion_grace_s):
            return []
        return list(self._last_confirmed)

    def _eval_corridor(
        self,
        feet_xy: tuple[float, float],
        frame_w: int,
        frame_h: int,
    ) -> tuple[bool, float, str]:
        cfg = self.cfg
        fx, fy = float(feet_xy[0]), float(feet_xy[1])
        y_top = float(cfg.horizon_y) + float(cfg.corridor_top_y_offset_px)
        depth_norm = (fy - float(cfg.horizon_y)) / max(1.0, float(frame_h) - float(cfg.horizon_y))
        if fy < y_top or depth_norm < -0.03:
            return False, depth_norm, "unknown"
        x_l, x_r = _corridor_x_bounds(fy, frame_w, frame_h, cfg)
        in_c = x_l <= fx <= x_r
        corr_w = max(12.0, x_r - x_l)
        rel_x = (fx - x_l) / corr_w
        if rel_x < 0.28:
            zone = "left"
        elif rel_x > 0.72:
            zone = "right"
        else:
            zone = "center"
        return in_c, max(0.0, depth_norm), zone

    def _detect_rear_markers(
        self,
        frame_bgr: np.ndarray,
        ped_boxes: list[tuple[int, int, int, int]],
        person_contours: list[list[tuple[int, int]]],
    ) -> list[DetectedObject]:
        """Layer 2 temporary simulator/miniature-RC fallback: paired horizontal red taillights."""
        cfg = self.cfg
        frame_h, frame_w = frame_bgr.shape[:2]

        # Taillights sit above the ground-contact tires (~0.45 * car_h), so search slightly above horizon_y
        y0 = int(np.clip(round(cfg.horizon_y - 48.0), 0, frame_h - 10))
        y1 = frame_h
        xl_b, xr_b = _corridor_x_bounds(float(frame_h - 1), frame_w, frame_h, cfg)
        x0 = int(np.clip(math.floor(xl_b) - 12, 0, frame_w - 10))
        x1 = int(np.clip(math.ceil(xr_b) + 12, x0 + 10, frame_w))
        roi_bgr = frame_bgr[y0:y1, x0:x1]
        roi_h, roi_w = roi_bgr.shape[:2]
        if roi_h < 8 or roi_w < 8:
            return []

        # Fast vectorized crimson-red taillight mask in BGR:
        # Strict crimson thresholds reject warm-lit pink mat reflections (B~90-104, R-B~70), orange cones & yellow blocks
        # while cleanly matching simulated crimson taillights (R>=180, G<=65, B<=65, R-max>=115).
        b_ch = roi_bgr[:, :, 0].astype(np.int16)
        g_ch = roi_bgr[:, :, 1].astype(np.int16)
        r_ch = roi_bgr[:, :, 2].astype(np.int16)
        candidates: list[DetectedObject] = []

        if cfg.enable_red_taillights:
            red_mask = (
                (r_ch >= 145)
                & (g_ch <= 95)
                & (b_ch <= 85)
                & ((r_ch - np.maximum(g_ch, b_ch)) >= 75)
                & (r_ch * 10 >= g_ch * 19)
            )

            # Strictly exclude padded YOLO person regions
            if ped_boxes or person_contours:
                for px1, py1, px2, py2 in ped_boxes:
                    rx1 = max(0, px1 - x0)
                    ry1 = max(0, py1 - y0)
                    rx2 = min(roi_w, px2 - x0)
                    ry2 = min(roi_h, py2 - y0)
                    if rx2 > rx1 and ry2 > ry1:
                        red_mask[ry1:ry2, rx1:rx2] = False
                for contour in person_contours:
                    if len(contour) >= 3:
                        pts = np.array([[p[0] - x0, p[1] - y0] for p in contour], dtype=np.int32)
                        p_u8 = np.zeros((roi_h, roi_w), dtype=np.uint8)
                        cv2.fillPoly(p_u8, [pts], 255)
                        red_mask[p_u8 > 0] = False

            # Collect compact candidate taillight blobs (down to 2px far-range, up to large close-range lights)
            candidates = self._pair_marker_mask(
                red_mask=red_mask,
                x0=x0,
                y0=y0,
                frame_w=frame_w,
                frame_h=frame_h,
                ped_boxes=ped_boxes,
                is_ground_underglow=False,
            )

        # Secondary physical-RC signature: paired royal-blue underglow LEDs strictly on the track mat (below horizon)
        # (B >= 175, B - R >= 75, B - G >= 65, G <= 165 -> cleanly rejects cyan lines & pink/white/dark mats)
        y_ug0 = int(np.clip(round(cfg.horizon_y + 4.0), y0, frame_h - 8))
        ug_off = y_ug0 - y0
        b_ug = b_ch[ug_off:, :]
        g_ug = g_ch[ug_off:, :]
        r_ug = r_ch[ug_off:, :]
        blue_mask = (b_ug >= 175) & ((b_ug - r_ug) >= 75) & ((b_ug - g_ug) >= 65) & (g_ug <= 165)
        if ped_boxes or person_contours:
            for px1, py1, px2, py2 in ped_boxes:
                rx1 = max(0, px1 - x0)
                ry1 = max(0, py1 - y_ug0)
                rx2 = min(roi_w, px2 - x0)
                ry2 = min(blue_mask.shape[0], py2 - y_ug0)
                if rx2 > rx1 and ry2 > ry1:
                    blue_mask[ry1:ry2, rx1:rx2] = False
            for contour in person_contours:
                if len(contour) >= 3:
                    pts = np.array([[p[0] - x0, p[1] - y_ug0] for p in contour], dtype=np.int32)
                    p_u8 = np.zeros(blue_mask.shape, dtype=np.uint8)
                    cv2.fillPoly(p_u8, [pts], 255)
                    blue_mask[p_u8 > 0] = False

        blue_cands = self._pair_marker_mask(
            red_mask=blue_mask,
            x0=x0,
            y0=y_ug0,
            frame_w=frame_w,
            frame_h=frame_h,
            ped_boxes=ped_boxes,
            is_ground_underglow=True,
        )
        for bc in blue_cands:
            if any(_bbox_iou(bc.bbox, c.bbox) >= float(cfg.dedup_iou_thresh) for c in candidates):
                continue
            candidates.append(bc)

        return candidates

    def _pair_marker_mask(
        self,
        red_mask: np.ndarray,
        x0: int,
        y0: int,
        frame_w: int,
        frame_h: int,
        ped_boxes: list[tuple[int, int, int, int]],
        is_ground_underglow: bool,
    ) -> list[DetectedObject]:
        """Pair symmetric horizontal marker blobs into reconstructed rear-vehicle bboxes."""
        cfg = self.cfg
        min_px = 6 if is_ground_underglow else 4
        if int(np.count_nonzero(red_mask)) < min_px:
            return []

        mask_u8 = cv2.morphologyEx(red_mask.astype(np.uint8) * 255, cv2.MORPH_CLOSE, self._k_close)
        n_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
        if n_labels <= 2:
            return []

        min_blob_area = 4 if is_ground_underglow else 2
        blobs: list[tuple[float, float, int, int, int, int, int]] = []  # (cx, cy, x, y, w, h, area)
        for lbl in range(1, n_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            if area < min_blob_area or area > 6500:
                continue
            if bw < 1 or bh < 1 or bw > 180 or bh > 110:
                continue
            aspect = float(bw) / max(1.0, float(bh))
            max_aspect = 6.0 if is_ground_underglow else 4.5
            if aspect > max_aspect or aspect < 0.25:
                continue
            bx = int(stats[lbl, cv2.CC_STAT_LEFT]) + x0
            by = int(stats[lbl, cv2.CC_STAT_TOP]) + y0
            cx = float(centroids[lbl][0]) + float(x0)
            cy = float(centroids[lbl][1]) + float(y0)
            blobs.append((cx, cy, bx, by, bw, bh, area))

        if len(blobs) < 2:
            return []

        blobs.sort(key=lambda t: t[0])
        candidates: list[DetectedObject] = []
        used_indices: set[int] = set()

        for i in range(len(blobs)):
            if i in used_indices:
                continue
            cx1, cy1, bx1, by1, bw1, bh1, a1 = blobs[i]
            best_j: Optional[int] = None
            best_score = -1.0

            for j in range(i + 1, len(blobs)):
                if j in used_indices:
                    continue
                cx2, cy2, bx2, by2, bw2, bh2, a2 = blobs[j]
                dx = cx2 - cx1
                if dx < float(cfg.min_pair_sep_px) or dx > float(cfg.max_pair_sep_px):
                    continue
                dy = abs(cy2 - cy1)
                max_dy = (
                    min(max(float(cfg.max_pair_dy_px), 24.0), max(6.0, 0.22 * dx))
                    if is_ground_underglow
                    else min(float(cfg.max_pair_dy_px), max(4.0, 0.16 * dx))
                )
                if dy > max_dy:
                    continue
                if min(bw1, bw2) < max(1.0, 0.08 * dx) or max(bw1, bw2) > 0.55 * dx:
                    continue
                gap_px = bx2 - (bx1 + bw1)
                if gap_px < max(3, int(round(0.25 * dx))):
                    continue
                area_ratio = float(min(a1, a2)) / max(1.0, float(max(a1, a2)))
                h_ratio = float(min(bh1, bh2)) / max(1.0, float(max(bh1, bh2)))
                min_ar = 0.22 if is_ground_underglow else 0.30
                min_hr = 0.25 if is_ground_underglow else 0.35
                if area_ratio < min_ar or h_ratio < min_hr:
                    continue

                mid_x = 0.5 * (cx1 + cx2)
                mid_y = 0.5 * (cy1 + cy2)
                if is_ground_underglow:
                    # Underglow LEDs sit at ground/wheel level: anchor feet at LED line and extend bbox UPWARD
                    # to fully cover both the car body and roof-mounted camera/battery box.
                    w_est = max(dx / 0.72, float((bx2 + bw2) - bx1) * 1.20)
                    h_est = max(w_est * 1.20, dx * 1.60)
                    vx1 = int(np.clip(round(mid_x - 0.55 * w_est), 0, frame_w - 1))
                    vx2 = int(np.clip(round(mid_x + 0.55 * w_est), vx1 + 4, frame_w - 1))
                    vy2 = int(np.clip(max(by1 + bh1, by2 + bh2) + 4, 4, frame_h - 1))
                    vy1 = int(np.clip(round(mid_y - h_est), 0, vy2 - 4))
                else:
                    w_est = max(dx / 0.72, float((bx2 + bw2) - bx1) * 1.15)
                    h_est = w_est * 0.68
                    vx1 = int(np.clip(round(mid_x - 0.5 * w_est), 0, frame_w - 1))
                    vx2 = int(np.clip(round(mid_x + 0.5 * w_est), vx1 + 4, frame_w - 1))
                    vy1 = int(np.clip(round(mid_y - 0.44 * h_est), 0, frame_h - 1))
                    vy2 = int(np.clip(round(mid_y + 0.56 * h_est), vy1 + 4, frame_h - 1))

                feet_xy = (mid_x, float(vy2))
                in_c, depth, _ = self._eval_corridor(feet_xy, frame_w, frame_h)
                if not in_c:
                    continue

                y_top_nom = float(cfg.horizon_y) + float(cfg.corridor_top_y_offset_px)
                t_nom = float(np.clip((float(mid_y) - y_top_nom) / max(1.0, float(frame_h - 1) - y_top_nom), 0.0, 1.0))
                nom_lane_w = max(12.0, 2.0 * (0.16 * (1.0 - t_nom) + 0.50 * t_nom) * float(frame_w))
                max_dx_frac = 0.50 if mid_y < (float(cfg.horizon_y) + 58.0) else 0.76
                if dx > max_dx_frac * nom_lane_w:
                    continue

                sym_score = 0.55 + 0.25 * area_ratio + 0.15 * max(0.0, 1.0 - dy / max(1.0, max_dy))
                if sym_score > best_score:
                    best_score = sym_score
                    best_j = j

            if best_j is not None:
                used_indices.add(i)
                used_indices.add(best_j)
                cx2, cy2, bx2, by2, bw2, bh2, _ = blobs[best_j]
                dx = cx2 - cx1
                mid_x = 0.5 * (cx1 + cx2)
                mid_y = 0.5 * (cy1 + cy2)
                if is_ground_underglow:
                    w_est = max(dx / 0.72, float((bx2 + bw2) - bx1) * 1.20)
                    h_est = max(w_est * 1.20, dx * 1.60)
                    vx1 = int(np.clip(round(mid_x - 0.55 * w_est), 0, frame_w - 1))
                    vx2 = int(np.clip(round(mid_x + 0.55 * w_est), vx1 + 4, frame_w - 1))
                    vy2 = int(np.clip(max(by1 + bh1, by2 + bh2) + 4, 4, frame_h - 1))
                    vy1 = int(np.clip(round(mid_y - h_est), 0, vy2 - 4))
                else:
                    w_est = max(dx / 0.72, float((bx2 + bw2) - bx1) * 1.15)
                    h_est = w_est * 0.68
                    vx1 = int(np.clip(round(mid_x - 0.5 * w_est), 0, frame_w - 1))
                    vx2 = int(np.clip(round(mid_x + 0.5 * w_est), vx1 + 4, frame_w - 1))
                    vy1 = int(np.clip(round(mid_y - 0.44 * h_est), 0, frame_h - 1))
                    vy2 = int(np.clip(round(mid_y + 0.56 * h_est), vy1 + 4, frame_h - 1))
                bbox = (vx1, vy1, vx2, vy2)
                if any(_bbox_iou(bbox, pb) > 0.20 for pb in ped_boxes):
                    continue
                feet_xy = (mid_x, float(vy2))
                in_c, depth, lat_zone = self._eval_corridor(feet_xy, frame_w, frame_h)
                if not in_c:
                    continue
                candidates.append(
                    DetectedObject(
                        kind="lead_vehicle",
                        label="lead_car",
                        confidence=float(np.clip(best_score, 0.50, 0.94)),
                        bbox=bbox,
                        mask_bottom_xy=feet_xy,
                        in_corridor=True,
                        corridor_depth_norm=depth,
                        source="rear_marker",
                        lateral_zone=lat_zone,  # type: ignore[arg-type]
                    )
                )

        return candidates

    def detect(
        self,
        frame_bgr: np.ndarray,
        yolo_detections: Sequence[DetectedObject] = (),
        now_s: Optional[float] = None,
    ) -> list[DetectedObject]:
        """Run 2-layer lead-vehicle detection strictly from pixels + optional YOLO vehicle output."""
        if frame_bgr is None or frame_bgr.size == 0:
            self._missed_ticks += 1
            return []

        t0 = time.perf_counter()
        frame_h, frame_w = frame_bgr.shape[:2]
        cfg = self.cfg

        # Collect padded YOLO person boxes/contours for strict exclusion
        ped_boxes: list[tuple[int, int, int, int]] = []
        person_contours: list[list[tuple[int, int]]] = []
        pad = int(cfg.person_pad_px)
        for yd in yolo_detections:
            if yd.kind != "pedestrian":
                continue
            ped_boxes.append(
                (
                    max(0, yd.bbox[0] - pad),
                    max(0, yd.bbox[1] - pad),
                    min(frame_w, yd.bbox[2] + pad),
                    min(frame_h, yd.bbox[3] + pad),
                )
            )
            if len(yd.mask_contour) >= 3:
                person_contours.append(yd.mask_contour)

        merged: list[DetectedObject] = []

        # Layer 1: Zero-extra-cost YOLO COCO vehicle detections (always takes precedence over Layer 2)
        for yd in yolo_detections:
            if yd.kind != "lead_vehicle" or yd.confidence < float(cfg.yolo_vehicle_min_conf):
                continue
            if float(yd.bbox[2] - yd.bbox[0]) > float(cfg.max_yolo_vehicle_width_frac) * float(frame_w):
                continue
            if any(_bbox_iou(yd.bbox, pb) > 0.20 for pb in ped_boxes):
                continue
            in_c, depth, lat_zone = self._eval_corridor(yd.mask_bottom_xy, frame_w, frame_h)
            if not in_c:
                continue
            merged.append(
                DetectedObject(
                    kind="lead_vehicle",
                    label=yd.label,
                    confidence=yd.confidence,
                    bbox=yd.bbox,
                    mask_bottom_xy=yd.mask_bottom_xy,
                    mask_contour=yd.mask_contour,
                    in_corridor=True,
                    corridor_depth_norm=depth,
                    source="yolo_vehicle",
                    lateral_zone=lat_zone,  # type: ignore[arg-type]
                )
            )

        # Layer 2: Opt-out rear-marker visual fallback (deduplicated against Layer 1)
        if cfg.enable_rear_marker_fallback:
            for rm in self._detect_rear_markers(frame_bgr, ped_boxes, person_contours):
                if any(_bbox_iou(rm.bbox, m.bbox) >= float(cfg.dedup_iou_thresh) for m in merged):
                    continue
                merged.append(rm)

        # Closest lead vehicle (highest normalized corridor depth) first
        merged.sort(key=lambda d: d.corridor_depth_norm, reverse=True)

        # Update flicker-grace cache for obstacle exclusion
        if merged:
            self._last_confirmed = list(merged)
            self._last_confirmed_s = time.perf_counter() if now_s is None else float(now_s)
            self._missed_ticks = 0
        else:
            self._missed_ticks += 1

        self.last_detect_ms = (time.perf_counter() - t0) * 1000.0
        return merged
