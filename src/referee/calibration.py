"""Calibration utilities for the Overhead Smart Referee.

Provides:
1. 4-point perspective Homography with outer padding (12-15%) so cars driving
   80%+ off-track remain inside the top-down canvas instead of being clipped.
2. Semi-automatic track mask generation (LAB Magic Wand) plus manual polygon
   and brush refinement tools.
3. Parallax-tolerant legal mask dilation.
4. Click-to-Sample HSV color profiling with circular Hue statistics (red-safe).
5. Track profile persistence (JSON + bg.png + track_mask.png).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

from src.referee.types import CarColorProfile, TrackProfile


def compute_padded_homography(
    src_corners: Sequence[tuple[float, float]],
    dst_w: int = 640,
    dst_h: int = 360,
    padding_ratio: float = 0.14,
) -> np.ndarray:
    """Compute a 3x3 Homography mapping 4 mat corners into a padded top-down canvas.

    Corners must be ordered: Top-Left, Top-Right, Bottom-Right, Bottom-Left.
    Outer padding (~12-15%) preserves visibility when a car leaves the track mat.
    """
    if len(src_corners) != 4:
        raise ValueError(f"Expected 4 corner points, got {len(src_corners)}")

    pad_ratio = float(np.clip(padding_ratio, 0.0, 0.30))
    pad_x = dst_w * pad_ratio
    pad_y = dst_h * pad_ratio

    src = np.array(src_corners, dtype=np.float32)
    dst = np.array(
        [
            [pad_x, pad_y],
            [dst_w - pad_x, pad_y],
            [dst_w - pad_x, dst_h - pad_y],
            [pad_x, dst_h - pad_y],
        ],
        dtype=np.float32,
    )
    return cv2.getPerspectiveTransform(src, dst)


def warp_topdown(
    frame_bgr: np.ndarray,
    homography: np.ndarray,
    dst_w: int = 640,
    dst_h: int = 360,
) -> np.ndarray:
    """Warp raw overhead camera frame to the padded top-down canvas."""
    return cv2.warpPerspective(
        frame_bgr,
        np.asarray(homography, dtype=np.float64),
        (int(dst_w), int(dst_h)),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )


def build_track_mask_magic_wand(
    bg_topdown_bgr: np.ndarray,
    seed_xy: tuple[int, int],
    lab_tolerance: float = 28.0,
    close_kernel_px: int = 15,
) -> np.ndarray:
    """Generate a binary track surface mask (0/255) from a single click on the track.

    Automatically adapts to track type:
    - Light/white track with dark borders (seed L >= 145): uses illumination-invariant
      Black Top-Hat border barriers so smooth shadows/glare never break the mask and
      thin 1-2px hand-drawn borders remain watertight while short centerline dashes
      are ignored.
    - Dark asphalt track (seed L < 145): uses LAB color distance from the clicked
      seed with small internal hole-filling for white centerline dashes.
    """
    h, w = bg_topdown_bgr.shape[:2]
    sx = int(np.clip(round(seed_xy[0]), 0, w - 1))
    sy = int(np.clip(round(seed_xy[1]), 0, h - 1))

    lab = cv2.cvtColor(bg_topdown_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    y0, y1 = max(0, sy - 2), min(h, sy + 3)
    x0, x1 = max(0, sx - 2), min(w, sx + 3)
    seed_lab = np.median(lab[y0:y1, x0:x1].reshape(-1, 3), axis=0)

    # Branch A: Light/white track surface with dark continuous borders
    if float(seed_lab[0]) >= 145.0:
        gray = cv2.cvtColor(bg_topdown_bgr, cv2.COLOR_BGR2GRAY)
        local_bg = cv2.morphologyEx(
            gray,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)),
        )
        dark = cv2.subtract(local_bg, gray)
        line_thresh = max(8, int(round(11.0 * (28.0 / max(12.0, float(lab_tolerance))))))
        raw_lines = (dark >= line_thresh).astype(np.uint8) * 255
        raw_lines = cv2.morphologyEx(
            raw_lines,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        )

        # Keep only continuous border segments (filter out short centerline dashes)
        n_cc, cc_lbls, cc_stats, _ = cv2.connectedComponentsWithStats(raw_lines, connectivity=8)
        borders = np.zeros_like(raw_lines)
        for lbl in range(1, n_cc):
            bw = int(cc_stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(cc_stats[lbl, cv2.CC_STAT_HEIGHT])
            area = int(cc_stats[lbl, cv2.CC_STAT_AREA])
            if max(bw, bh) >= 35 or area >= 140:
                borders[cc_lbls == lbl] = 255

        # Seal small glare/fade gaps along continuous borders
        seal_k = max(5, int(close_kernel_px) | 1)
        borders = cv2.morphologyEx(
            borders,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (seal_k, seal_k)),
        )

        free = cv2.bitwise_not(borders)
        n_free, free_lbls = cv2.connectedComponents(free, connectivity=4)
        seed_lbl = int(free_lbls[sy, sx])
        if seed_lbl == 0 and n_free > 1:
            ys, xs = np.where(free_lbls > 0)
            if len(xs) > 0:
                idx = int(np.argmin((xs - sx) ** 2 + (ys - sy) ** 2))
                seed_lbl = int(free_lbls[ys[idx], xs[idx]])

        if seed_lbl > 0:
            mask = (free_lbls == seed_lbl).astype(np.uint8) * 255
            # Guard: only accept if it didn't leak to >75% of the entire canvas
            if int(cv2.countNonZero(mask)) < int(0.75 * h * w):
                return mask

    # Branch B: Dark asphalt track or fallback LAB color-distance flood-fill
    dist = np.linalg.norm(lab - seed_lab[None, None, :], axis=2)
    raw_mask = (dist <= float(lab_tolerance)).astype(np.uint8) * 255

    num_labels, labels = cv2.connectedComponents(raw_mask, connectivity=8)
    seed_label = int(labels[sy, sx])
    if seed_label == 0 and num_labels > 1:
        ys, xs = np.where(labels > 0)
        if len(xs) > 0:
            idx = int(np.argmin((xs - sx) ** 2 + (ys - sy) ** 2))
            seed_label = int(labels[ys[idx], xs[idx]])

    if seed_label == 0:
        return np.zeros((h, w), dtype=np.uint8)

    mask = (labels == seed_label).astype(np.uint8) * 255

    inv = cv2.bitwise_not(mask)
    n_holes, hole_labels, hole_stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    max_dash_hole_area = max(400, int(close_kernel_px * close_kernel_px * 6))
    for lbl in range(1, n_holes):
        area = int(hole_stats[lbl, cv2.CC_STAT_AREA])
        x0 = int(hole_stats[lbl, cv2.CC_STAT_LEFT])
        y0 = int(hole_stats[lbl, cv2.CC_STAT_TOP])
        bw = int(hole_stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(hole_stats[lbl, cv2.CC_STAT_HEIGHT])
        touches_border = (x0 == 0) or (y0 == 0) or (x0 + bw >= w) or (y0 + bh >= h)
        if not touches_border and area <= max_dash_hole_area:
            mask[hole_labels == lbl] = 255

    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel)
    return mask


def compute_temporal_median_bg(
    video_path: Path | str,
    dst_w: int = 640,
    dst_h: int = 360,
    num_samples: int = 15,
) -> Optional[np.ndarray]:
    """Build a clean empty-track background from a recorded video via temporal median.

    Evenly samples frames across the video so moving cars vanish while static
    track mat, borders, and weights remain intact.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            return None
        count = max(3, min(int(num_samples), total))
        indices = np.linspace(0, max(0, total - 1), count, dtype=int)
        frames = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(idx))
            ok, fr = cap.read()
            if ok and fr is not None:
                if fr.shape[1] != dst_w or fr.shape[0] != dst_h:
                    fr = cv2.resize(fr, (dst_w, dst_h))
                frames.append(fr)
        if not frames:
            return None
        return np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)
    finally:
        cap.release()


def apply_mask_polygon(
    mask: np.ndarray,
    points: Sequence[tuple[float, float]],
    erase: bool = False,
) -> np.ndarray:
    """Add or erase a polygon region on the binary track mask."""
    out = mask.copy()
    if len(points) < 3:
        return out
    pts = np.array([[int(round(x)), int(round(y))] for x, y in points], dtype=np.int32)
    cv2.fillPoly(out, [pts], 0 if erase else 255)
    return out


def apply_mask_brush(
    mask: np.ndarray,
    x: float,
    y: float,
    radius: int = 14,
    erase: bool = False,
) -> np.ndarray:
    """Paint or erase a circular brush stroke on the binary track mask."""
    out = mask.copy()
    cv2.circle(out, (int(round(x)), int(round(y))), max(2, int(radius)), 0 if erase else 255, -1)
    return out


def build_legal_mask(track_mask: np.ndarray, parallax_margin_px: int = 10) -> np.ndarray:
    """Dilate the binary track mask outward to account for roof-height parallax."""
    binary = (track_mask > 0).astype(np.uint8) * 255
    margin = max(0, int(parallax_margin_px))
    if margin == 0:
        return binary
    k = 2 * margin + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.dilate(binary, kernel)


def sample_sticker_color(
    topdown_bgr: np.ndarray,
    click_xy: tuple[float, float],
    name: str = "Car A",
    patch_radius: int = 3,
    h_tol_min: int = 12,
    s_margin: int = 55,
    v_margin: int = 65,
) -> CarColorProfile:
    """Sample a small patch around a clicked roof sticker and build an HSV profile.

    Uses circular mean/spread for OpenCV Hue [0..179] so red stickers wrapping
    around 0/180 degrees are handled accurately.
    """
    h_img, w_img = topdown_bgr.shape[:2]
    cx = int(np.clip(round(click_xy[0]), 0, w_img - 1))
    cy = int(np.clip(round(click_xy[1]), 0, h_img - 1))
    r = max(1, int(patch_radius))

    patch_bgr = topdown_bgr[
        max(0, cy - r) : min(h_img, cy + r + 1),
        max(0, cx - r) : min(w_img, cx + r + 1),
    ]
    patch_hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV).reshape(-1, 3)

    # Prefer saturated pixels inside the patch so edge bleed doesn't skew Hue
    s_vals = patch_hsv[:, 1].astype(np.float32)
    v_vals = patch_hsv[:, 2].astype(np.float32)
    h_vals = patch_hsv[:, 0].astype(np.float32)
    sat_mask = s_vals >= max(30.0, float(np.percentile(s_vals, 40)))
    if np.any(sat_mask):
        h_sel = h_vals[sat_mask]
        s_sel = s_vals[sat_mask]
        v_sel = v_vals[sat_mask]
    else:
        h_sel, s_sel, v_sel = h_vals, s_vals, v_vals

    # Circular mean in OpenCV Hue [0..180) -> angles [0..2*pi)
    angles = h_sel * (2.0 * math.pi / 180.0)
    mean_angle = math.atan2(float(np.mean(np.sin(angles))), float(np.mean(np.cos(angles))))
    if mean_angle < 0.0:
        mean_angle += 2.0 * math.pi
    h_center = int(round(mean_angle * 180.0 / (2.0 * math.pi))) % 180

    # Circular spread (MAD)
    dh = np.abs(h_sel - h_center)
    dh = np.minimum(dh, 180.0 - dh)
    h_tol = int(np.clip(round(float(np.percentile(dh, 90)) + 8.0), h_tol_min, 28))

    s_med = float(np.median(s_sel))
    v_med = float(np.median(v_sel))
    s_min = int(np.clip(round(s_med - s_margin), 35, 220))
    v_min = int(np.clip(round(v_med - v_margin), 35, 220))

    med_bgr = np.median(patch_bgr.reshape(-1, 3), axis=0)
    display_bgr = (int(med_bgr[0]), int(med_bgr[1]), int(med_bgr[2]))

    return CarColorProfile(
        name=name,
        h_center=h_center,
        h_tol=h_tol,
        s_min=s_min,
        s_max=255,
        v_min=v_min,
        v_max=255,
        display_bgr=display_bgr,
    )


def save_profile(
    base_dir: Path | str,
    profile: TrackProfile,
    bg_topdown: Optional[np.ndarray],
    track_mask: Optional[np.ndarray],
) -> Path:
    """Persist a TrackProfile along with its background and track mask images."""
    safe_name = "".join(c for c in profile.name if c.isalnum() or c in ("-", "_")).strip() or "default"
    prof_dir = Path(base_dir) / safe_name
    prof_dir.mkdir(parents=True, exist_ok=True)

    profile.name = safe_name
    (prof_dir / "profile.json").write_text(
        json.dumps(profile.to_dict(), indent=2),
        encoding="utf-8",
    )
    if bg_topdown is not None:
        cv2.imwrite(str(prof_dir / "bg.png"), bg_topdown)
    if track_mask is not None:
        cv2.imwrite(str(prof_dir / "track_mask.png"), track_mask)
    return prof_dir


def load_profile(
    base_dir: Path | str,
    profile_name: str,
) -> tuple[TrackProfile, Optional[np.ndarray], Optional[np.ndarray]]:
    """Load a persisted TrackProfile, background image, and track mask."""
    prof_dir = Path(base_dir) / profile_name
    json_path = prof_dir / "profile.json"
    if not json_path.exists():
        raise FileNotFoundError(f"Profile not found: {json_path}")

    data = json.loads(json_path.read_text(encoding="utf-8"))
    profile = TrackProfile.from_dict(data)

    bg_path = prof_dir / "bg.png"
    mask_path = prof_dir / "track_mask.png"
    bg_img = cv2.imread(str(bg_path), cv2.IMREAD_COLOR) if bg_path.exists() else None
    mask_img = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) if mask_path.exists() else None
    return profile, bg_img, mask_img


def list_profiles(base_dir: Path | str) -> list[str]:
    """List available saved profile names."""
    root = Path(base_dir)
    if not root.exists():
        return []
    names = [
        p.name for p in sorted(root.iterdir())
        if p.is_dir() and (p / "profile.json").exists()
    ]
    return names

