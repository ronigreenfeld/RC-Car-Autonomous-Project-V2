"""Realistic FPV horizon-metrology compositor, overhead overlay & minimap renderer."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from src.sim_scenarios.adapters import OverheadSimAdapter, TrackAdapter
from src.sim_scenarios.types import DEFAULT_WIDTH_LANE_FRAC, FpvProjectionTruth, ScenarioEntity

DEFAULT_ASSETS_DIR = Path(__file__).resolve().parent / "assets"

_SUBTYPE_FILENAMES: dict[str, str] = {
    "playmobil_adult": "playmobil_adult.png",
    "playmobil_child": "playmobil_child.png",
    "cone": "orange_cone.png",
    "block": "obstacle_block.png",
    "rc_car": "rc_lead_car.png",
}


def _make_procedural_sprite(subtype: str) -> np.ndarray:
    """Crisp procedural BGRA fallback sprite when a PNG asset is absent."""
    if subtype in ("playmobil_adult", "playmobil_child"):
        h, w = (140, 72) if subtype == "playmobil_adult" else (112, 60)
        bgr = np.zeros((h, w, 3), dtype=np.uint8)
        a = np.zeros((h, w), dtype=np.uint8)
        cx = w // 2
        # Head (skin tone + hair cap)
        r_head = max(8, w // 5)
        cv2.circle(bgr, (cx, r_head + 6), r_head, (150, 195, 235), -1, cv2.LINE_AA)
        cv2.circle(a, (cx, r_head + 6), r_head, 255, -1, cv2.LINE_AA)
        cv2.ellipse(bgr, (cx, r_head + 2), (r_head, r_head // 2), 0, 180, 360, (45, 55, 85), -1, cv2.LINE_AA)
        # Torso (distinct blue/red shirt)
        torso_col = (190, 95, 35) if subtype == "playmobil_adult" else (45, 75, 220)
        y_top = r_head * 2 + 6
        y_mid = int(h * 0.62)
        cv2.rectangle(bgr, (cx - w // 4, y_top), (cx + w // 4, y_mid), torso_col, -1)
        cv2.rectangle(a, (cx - w // 4, y_top), (cx + w // 4, y_mid), 255, -1)
        # Arms
        cv2.rectangle(bgr, (cx - w // 2 + 4, y_top + 4), (cx - w // 4, y_mid - 4), torso_col, -1)
        cv2.rectangle(a, (cx - w // 2 + 4, y_top + 4), (cx - w // 4, y_mid - 4), 255, -1)
        cv2.rectangle(bgr, (cx + w // 4, y_top + 4), (cx + w // 2 - 4, y_mid - 4), torso_col, -1)
        cv2.rectangle(a, (cx + w // 4, y_top + 4), (cx + w // 2 - 4, y_mid - 4), 255, -1)
        # Legs
        cv2.rectangle(bgr, (cx - w // 4, y_mid), (cx - 2, h - 3), (75, 55, 45), -1)
        cv2.rectangle(a, (cx - w // 4, y_mid), (cx - 2, h - 3), 255, -1)
        cv2.rectangle(bgr, (cx + 2, y_mid), (cx + w // 4, h - 3), (75, 55, 45), -1)
        cv2.rectangle(a, (cx + 2, y_mid), (cx + w // 4, h - 3), 255, -1)
        return cv2.merge([bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2], a])

    if subtype == "cone":
        h, w = 96, 84
        bgr = np.zeros((h, w, 3), dtype=np.uint8)
        a = np.zeros((h, w), dtype=np.uint8)
        base = np.array([[6, h - 4], [w - 6, h - 4], [w - 14, h - 18], [14, h - 18]], dtype=np.int32)
        body = np.array([[18, h - 16], [w - 18, h - 16], [w // 2 + 6, 8], [w // 2 - 6, 8]], dtype=np.int32)
        cv2.fillPoly(bgr, [base], (22, 95, 240), cv2.LINE_AA)
        cv2.fillPoly(a, [base], 255, cv2.LINE_AA)
        cv2.fillPoly(bgr, [body], (28, 112, 250), cv2.LINE_AA)
        cv2.fillPoly(a, [body], 255, cv2.LINE_AA)
        # Reflective white stripe
        stripe = np.array([[28, int(h * 0.52)], [w - 28, int(h * 0.52)], [w - 32, int(h * 0.36)], [32, int(h * 0.36)]], dtype=np.int32)
        cv2.fillPoly(bgr, [stripe], (240, 242, 246), cv2.LINE_AA)
        return cv2.merge([bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2], a])

    if subtype == "block":
        h, w = 84, 108
        bgr = np.zeros((h, w, 3), dtype=np.uint8)
        a = np.zeros((h, w), dtype=np.uint8)
        cv2.rectangle(bgr, (6, 12), (w - 6, h - 4), (118, 150, 178), -1)
        cv2.rectangle(bgr, (6, 12), (w - 6, h - 4), (65, 86, 108), 3)
        cv2.rectangle(a, (6, 12), (w - 6, h - 4), 255, -1)
        return cv2.merge([bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2], a])

    # Default / rc_car procedural rear view
    h, w = 84, 120
    bgr = np.zeros((h, w, 3), dtype=np.uint8)
    a = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(bgr, (8, 42), (28, h - 2), (25, 25, 30), -1)
    cv2.rectangle(a, (8, 42), (28, h - 2), 255, -1)
    cv2.rectangle(bgr, (w - 28, 42), (w - 8, h - 2), (25, 25, 30), -1)
    cv2.rectangle(a, (w - 28, 42), (w - 8, h - 2), 255, -1)
    cv2.rectangle(bgr, (14, 24), (w - 14, h - 16), (175, 92, 24), -1)
    cv2.rectangle(a, (14, 24), (w - 14, h - 16), 255, -1)
    cv2.rectangle(bgr, (20, 36), (38, 46), (30, 35, 240), -1)
    cv2.rectangle(bgr, (w - 38, 36), (w - 20, 46), (30, 35, 240), -1)
    return cv2.merge([bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2], a])


class ScenarioRenderer:
    """CPU-fast FPV perspective compositor + overhead/minimap overlay renderer."""

    def __init__(self, assets_dir: Optional[Path] = None) -> None:
        self._assets_dir = Path(assets_dir) if assets_dir is not None else DEFAULT_ASSETS_DIR
        self._sprites: dict[str, np.ndarray] = {}
        self._load_sprites()

    @staticmethod
    def _tight_trim_alpha(bgra: np.ndarray) -> np.ndarray:
        """Trim any transparent border/bottom padding so opaque feet sit exactly on the bottom row."""
        if bgra.ndim != 3 or bgra.shape[2] != 4:
            return bgra
        ys, xs = np.where(bgra[:, :, 3] > 16)
        if len(xs) == 0 or len(ys) == 0:
            return bgra
        return bgra[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1].copy()

    def _load_sprites(self) -> None:
        for subtype, fname in _SUBTYPE_FILENAMES.items():
            path = self._assets_dir / fname
            loaded = None
            if path.is_file():
                img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
                if img is not None and img.ndim == 3 and img.shape[2] == 4:
                    loaded = img
            raw = loaded if loaded is not None else _make_procedural_sprite(subtype)
            self._sprites[subtype] = self._tight_trim_alpha(raw)

    def get_sprite(self, subtype: str) -> np.ndarray:
        if subtype not in self._sprites:
            self._sprites[subtype] = _make_procedural_sprite(subtype)
        return self._sprites[subtype]

    @staticmethod
    def _project_point(H: np.ndarray, x_px: float, y_px: float) -> Optional[tuple[float, float]]:
        denom = float(H[2, 0] * x_px + H[2, 1] * y_px + H[2, 2])
        if abs(denom) < 1e-9:
            return None
        u = float(H[0, 0] * x_px + H[0, 1] * y_px + H[0, 2]) / denom
        v = float(H[1, 0] * x_px + H[1, 1] * y_px + H[1, 2]) / denom
        return u, v

    def _draw_parking_bay_fpv(
        self,
        out: np.ndarray,
        H: np.ndarray,
        ent: ScenarioEntity,
        adapter: TrackAdapter,
        ego_x_m: float,
        ego_y_m: float,
        ego_theta: float,
    ) -> Optional[FpvProjectionTruth]:
        """Project and draw painted roadside parking bay markings onto the FPV ground plane."""
        ppm = adapter.px_per_meter
        hl = 0.5 * ent.length_m
        hw = 0.5 * ent.width_m
        ch, sh = math.cos(ent.heading_rad), math.sin(ent.heading_rad)
        fwd_x, fwd_y = math.cos(ego_theta), math.sin(ego_theta)

        local_corners = [(-hl, -hw), (hl, -hw), (hl, hw), (-hl, hw)]
        proj_pts: list[tuple[float, float]] = []
        min_z = float("inf")
        for lx, ly in local_corners:
            wx = ent.x_m + lx * ch - ly * sh
            wy = ent.y_m + lx * sh + ly * ch
            z_cam = (wx - ego_x_m) * fwd_x + (wy - ego_y_m) * fwd_y
            min_z = min(min_z, z_cam)
            if z_cam <= 0.08:
                return None
            pt = self._project_point(H, wx * ppm, wy * ppm)
            if pt is None:
                return None
            proj_pts.append(pt)

        h_img, w_img = out.shape[:2]
        poly = np.array([[int(round(u)), int(round(v))] for u, v in proj_pts], dtype=np.int32)
        xs = poly[:, 0]
        ys = poly[:, 1]
        if xs.max() < 0 or xs.min() >= w_img or ys.max() < int(adapter.horizon_y) or ys.min() >= h_img:
            return None

        # Subtle painted bay fill + crisp white/cyan stall border lines
        ov = out.copy()
        cv2.fillConvexPoly(ov, poly, (215, 225, 200), cv2.LINE_AA)
        cv2.addWeighted(ov, 0.22, out, 0.78, 0, out)
        cv2.polylines(out, [poly], isClosed=True, color=(245, 250, 255), thickness=2, lineType=cv2.LINE_AA)

        # Center 'P' marking
        c_pt = self._project_point(H, ent.x_m * ppm, ent.y_m * ppm)
        if c_pt is not None:
            cu, cv_y = int(round(c_pt[0])), int(round(c_pt[1]))
            if 10 <= cu < w_img - 10 and int(adapter.horizon_y) + 6 <= cv_y < h_img - 6:
                cv2.putText(out, "P", (cu - 5, cv_y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

        x1 = int(np.clip(xs.min(), 0, w_img - 1))
        y1 = int(np.clip(ys.min(), 0, h_img - 1))
        x2 = int(np.clip(xs.max(), 0, w_img - 1))
        y2 = int(np.clip(ys.max(), 0, h_img - 1))
        dist_px = math.hypot(ent.x_m - ego_x_m, ent.y_m - ego_y_m) * ppm
        feet_xy = c_pt if c_pt is not None else (0.5 * (x1 + x2), float(y2))
        return FpvProjectionTruth(
            id=ent.id,
            kind=ent.kind,
            subtype=ent.subtype,
            fpv_bbox=(x1, y1, x2, y2),
            feet_xy=(float(feet_xy[0]), float(feet_xy[1])),
            distance_m=float(max(0.08, min_z)),
            distance_px=float(dist_px),
        )

    def render_fpv(
        self,
        fpv_bgr: np.ndarray,
        adapter: TrackAdapter,
        entities: list[ScenarioEntity],
        ego_x_m: float,
        ego_y_m: float,
        ego_theta: float,
    ) -> tuple[np.ndarray, list[FpvProjectionTruth]]:
        """Project and alpha-composite all visible entities back-to-front into a 640x360 FPV frame."""
        if not entities:
            return fpv_bgr, []

        out = fpv_bgr.copy()
        h_img, w_img = out.shape[:2]
        H = adapter.ground_to_fpv_homography(ego_x_m, ego_y_m, ego_theta)
        ppm = adapter.px_per_meter
        y_hor = adapter.horizon_y
        lane_w_m = max(0.08, adapter.lane_width_m)
        fwd_x, fwd_y = math.cos(ego_theta), math.sin(ego_theta)
        right_x, right_y = -math.sin(ego_theta), math.cos(ego_theta)

        visible_truths: list[FpvProjectionTruth] = []

        # 1. Ground-painted parking bays first (always beneath vertical 3D objects)
        for ent in entities:
            if ent.kind == "parking_bay":
                truth = self._draw_parking_bay_fpv(out, H, ent, adapter, ego_x_m, ego_y_m, ego_theta)
                if truth is not None:
                    visible_truths.append(truth)

        # 2. Collect vertical 3D entities with Homography Ground-Width Projection (100% scale-consistent)
        draw_items: list[tuple[float, ScenarioEntity, float, float, float, float, float]] = []
        for ent in entities:
            if ent.kind == "parking_bay":
                continue
            dx = ent.x_m - ego_x_m
            dy = ent.y_m - ego_y_m
            z_cam = dx * fwd_x + dy * fwd_y
            # Near-plane & far-horizon clipping
            if z_cam <= 0.08 or z_cam > 2.40:
                continue

            feet = self._project_point(H, ent.x_m * ppm, ent.y_m * ppm)
            if feet is None:
                continue
            u_feet, v_feet = feet
            if v_feet <= y_hor + 2.0 or v_feet > h_img + 120.0:
                continue
            if u_feet < -180.0 or u_feet > w_img + 180.0:
                continue

            # Project left & right ground-width endpoints perpendicular to camera look axis via H
            # Apply 1.85x visual scale strictly in OverheadSimAdapter (wider FOV & smaller PiP window)
            oh_scale = 1.85 if isinstance(adapter, OverheadSimAdapter) else 1.0
            w_frac = DEFAULT_WIDTH_LANE_FRAC.get(ent.subtype, 0.18) * oh_scale
            half_w_m = 0.5 * (w_frac * lane_w_m)
            p_l = self._project_point(H, (ent.x_m - right_x * half_w_m) * ppm, (ent.y_m - right_y * half_w_m) * ppm)
            p_r = self._project_point(H, (ent.x_m + right_x * half_w_m) * ppm, (ent.y_m + right_y * half_w_m) * ppm)
            if p_l is None or p_r is None:
                continue

            w_px = math.hypot(p_r[0] - p_l[0], p_r[1] - p_l[1])
            sprite = self.get_sprite(ent.subtype)
            sh, sw = sprite.shape[:2]
            h_px = w_px * (float(sh) / max(1.0, float(sw)))
            if h_px < 6.0 or w_px < 4.0:
                continue
            # Clamp extreme close-up safely while preserving exact sprite aspect ratio
            if h_px > 260.0:
                scale_cap = 260.0 / h_px
                h_px = 260.0
                w_px *= scale_cap
            if w_px > 300.0:
                scale_cap = 300.0 / w_px
                w_px = 300.0
                h_px *= scale_cap

            dist_px = math.hypot(dx, dy) * ppm
            draw_items.append((z_cam, ent, u_feet, v_feet, w_px, h_px, dist_px))

        # 3. Back-to-front Z-buffer sorting (farthest first -> nearer cleanly occludes farther)
        draw_items.sort(key=lambda item: item[0], reverse=True)

        for z_cam, ent, u_feet, v_feet, w_px, h_px, dist_px in draw_items:
            sprite = self.get_sprite(ent.subtype)
            sh, sw = sprite.shape[:2]
            dst_w = max(4, int(round(w_px)))
            dst_h = max(4, int(round(h_px)))

            interp = cv2.INTER_AREA if dst_h < sh else cv2.INTER_LINEAR
            scaled = cv2.resize(sprite, (dst_w, dst_h), interpolation=interp)

            # Bottom-center anchored directly on (u_feet, v_feet) — zero floating gap
            x0 = int(round(u_feet - 0.5 * dst_w))
            y0 = int(round(v_feet - dst_h))
            x1 = x0 + dst_w
            y1 = y0 + dst_h

            # Clip to frame bounds
            cx0 = max(0, x0)
            cy0 = max(0, y0)
            cx1 = min(w_img, x1)
            cy1 = min(h_img, y1)
            if cx1 <= cx0 or cy1 <= cy0:
                continue

            # Soft elliptical ground-contact shadow centered directly on (u_feet, v_feet)
            rx = max(3, int(round(0.46 * dst_w)))
            ry = max(2, int(round(0.11 * dst_w)))
            su = int(round(u_feet))
            sv = int(round(v_feet))
            if 0 <= sv < h_img and -rx < su < w_img + rx:
                sy0, sy1 = max(0, sv - ry - 1), min(h_img, sv + ry + 2)
                sx0, sx1 = max(0, su - rx - 1), min(w_img, su + rx + 2)
                if sy1 > sy0 and sx1 > sx0:
                    sh_roi = out[sy0:sy1, sx0:sx1]
                    sh_ov = sh_roi.copy()
                    cv2.ellipse(sh_ov, (su - sx0, sv - sy0), (rx, ry), 0, 0, 360, (14, 16, 20), -1, cv2.LINE_AA)
                    cv2.addWeighted(sh_ov, 0.36, sh_roi, 0.64, 0, sh_roi)

            # Alpha-composite cropped sprite ROI
            sx0 = cx0 - x0
            sy0 = cy0 - y0
            sx1 = sx0 + (cx1 - cx0)
            sy1 = sy0 + (cy1 - cy0)
            patch = scaled[sy0:sy1, sx0:sx1]
            alpha = (patch[:, :, 3:4].astype(np.float32)) / 255.0
            fg = patch[:, :, :3].astype(np.float32)
            bg = out[cy0:cy1, cx0:cx1].astype(np.float32)
            out[cy0:cy1, cx0:cx1] = np.clip(fg * alpha + bg * (1.0 - alpha), 0, 255).astype(np.uint8)

            # Exact rendered opaque bbox (guaranteed <= 2px vs rendered pixels)
            opaque = patch[:, :, 3] > 20
            oy, ox = np.where(opaque)
            if len(ox) > 0 and len(oy) > 0:
                bx1 = int(cx0 + ox.min())
                by1 = int(cy0 + oy.min())
                bx2 = int(cx0 + ox.max())
                by2 = int(cy0 + oy.max())
                visible_truths.append(
                    FpvProjectionTruth(
                        id=ent.id,
                        kind=ent.kind,
                        subtype=ent.subtype,
                        fpv_bbox=(bx1, by1, bx2, by2),
                        feet_xy=(float(u_feet), float(v_feet)),
                        distance_m=float(z_cam),
                        distance_px=float(dist_px),
                    )
                )

        return out, visible_truths

    def render_overhead_overlay(
        self,
        td_bgr: np.ndarray,
        adapter: OverheadSimAdapter,
        entities: list[ScenarioEntity],
    ) -> np.ndarray:
        """Draw synchronized top-down entity footprints & parking bay on 640x360 overhead overlay."""
        if not entities:
            return td_bgr
        out = td_bgr.copy()
        ppm_td = adapter.overhead_px_per_meter * 1.35

        for ent in entities:
            cx, cy = adapter.world_to_overhead_td(ent.x_m, ent.y_m)
            ix, iy = int(round(cx)), int(round(cy))
            if ent.kind == "parking_bay":
                # Keep parking bay physical dimensions 1:1 on overhead mat
                ppm_bay = adapter.overhead_px_per_meter
                rect = (
                    (cx, cy),
                    (max(14.0, ent.length_m * ppm_bay), max(9.0, ent.width_m * ppm_bay)),
                    math.degrees(ent.heading_rad),
                )
                box = np.int32(np.round(cv2.boxPoints(rect)))
                ov = out.copy()
                cv2.fillPoly(ov, [box], (180, 230, 120))
                cv2.addWeighted(ov, 0.25, out, 0.75, 0, out)
                cv2.polylines(out, [box], isClosed=True, color=(255, 255, 255), thickness=2, lineType=cv2.LINE_AA)
                cv2.putText(out, "P", (ix - 4, iy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
            elif ent.kind == "pedestrian":
                r = max(7, int(round(ent.radius_m * ppm_td)))
                cv2.circle(out, (ix, iy), r + 3, (0, 220, 255), 2, cv2.LINE_AA)
                cv2.circle(out, (ix, iy), r, (220, 60, 240), -1, cv2.LINE_AA)
                cv2.putText(out, "PED", (ix + r + 4, iy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 215, 255), 1, cv2.LINE_AA)
            elif ent.kind == "obstacle":
                r = max(6, int(round(ent.radius_m * ppm_td)))
                if ent.subtype == "cone":
                    cv2.circle(out, (ix, iy), r, (20, 115, 255), -1, cv2.LINE_AA)
                    cv2.circle(out, (ix, iy), max(2, r // 2), (245, 245, 245), -1, cv2.LINE_AA)
                else:
                    cv2.rectangle(out, (ix - r, iy - r), (ix + r, iy + r), (90, 145, 185), -1)
                    cv2.rectangle(out, (ix - r, iy - r), (ix + r, iy + r), (30, 45, 60), 1)
            elif ent.kind == "lead_vehicle":
                rect = (
                    (cx, cy),
                    (max(22.0, ent.length_m * ppm_td), max(12.0, ent.width_m * ppm_td)),
                    math.degrees(ent.heading_rad),
                )
                box = np.int32(np.round(cv2.boxPoints(rect)))
                cv2.fillPoly(out, [box], (195, 120, 30))
                cv2.polylines(out, [box], isClosed=True, color=(255, 230, 120), thickness=2, lineType=cv2.LINE_AA)
                cv2.putText(out, "LEAD", (ix + 12, iy - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 230, 120), 1, cv2.LINE_AA)

        return out

    def render_minimap_overlay(
        self,
        mini_bgr: np.ndarray,
        adapter: TrackAdapter,
        entities: list[ScenarioEntity],
        map_size_px: float,
    ) -> np.ndarray:
        """Draw synchronized scenario markers on realistic_sim's downscaled top-down minimap."""
        if not entities:
            return mini_bgr
        out = mini_bgr.copy()
        size = float(out.shape[0])
        scale = size / max(1.0, float(map_size_px))
        ppm = adapter.px_per_meter

        for ent in entities:
            mx = int(round(ent.x_m * ppm * scale))
            my = int(round(ent.y_m * ppm * scale))
            if ent.kind == "parking_bay":
                rect = (
                    (ent.x_m * ppm * scale, ent.y_m * ppm * scale),
                    (max(8.0, ent.length_m * ppm * scale), max(5.0, ent.width_m * ppm * scale)),
                    math.degrees(ent.heading_rad),
                )
                box = np.int32(np.round(cv2.boxPoints(rect)))
                cv2.polylines(out, [box], isClosed=True, color=(255, 255, 255), thickness=2, lineType=cv2.LINE_AA)
            elif ent.kind == "pedestrian":
                cv2.circle(out, (mx, my), 4, (220, 60, 240), -1, cv2.LINE_AA)
                cv2.circle(out, (mx, my), 6, (0, 220, 255), 1, cv2.LINE_AA)
            elif ent.kind == "obstacle":
                col = (20, 115, 255) if ent.subtype == "cone" else (115, 165, 200)
                cv2.circle(out, (mx, my), 4, col, -1, cv2.LINE_AA)
            elif ent.kind == "lead_vehicle":
                cv2.circle(out, (mx, my), 5, (255, 180, 40), -1, cv2.LINE_AA)
        return out
