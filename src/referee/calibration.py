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

from src.referee.types import CarColorProfile, LineGate, TrackProfile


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

    # Branch A: Light, pink, or moderately shadowed track surface with dark continuous borders
    # (threshold lowered from L>=145 to L>=95 so pink mats & room shadows use border barriers
    # instead of color flood-fill that breaks across lighting gradients).
    if float(seed_lab[0]) >= 95.0:
        gray = cv2.cvtColor(bg_topdown_bgr, cv2.COLOR_BGR2GRAY)
        local_bg = cv2.morphologyEx(
            gray,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)),
        )
        dark = cv2.subtract(local_bg, gray)
        line_thresh = max(8, int(round(11.0 * (28.0 / max(12.0, float(lab_tolerance))))))
        raw_lines = (dark >= line_thresh).astype(np.uint8) * 255
        raw_lines = cv2.morphologyEx(
            raw_lines,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        )

        # Keep ONLY long continuous track border walls (exclude ALL centerline dashes,
        # even 35-55px long dashes near narrow straights, so MORPH_CLOSE never bridges
        # a dash to a wall and never creates indentations or blocks Magic Wand).
        n_cc, cc_lbls, cc_stats, _ = cv2.connectedComponentsWithStats(raw_lines, connectivity=8)
        borders_base = np.zeros_like(raw_lines)
        for lbl in range(1, n_cc):
            bw = int(cc_stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(cc_stats[lbl, cv2.CC_STAT_HEIGHT])
            area = int(cc_stats[lbl, cv2.CC_STAT_AREA])
            if max(bw, bh) >= 75 or area >= 280:
                borders_base[cc_lbls == lbl] = 255
        # Fallback if a fragmented track has shorter border segments
        if int(cv2.countNonZero(borders_base)) < 200:
            for lbl in range(1, n_cc):
                bw = int(cc_stats[lbl, cv2.CC_STAT_WIDTH])
                bh = int(cc_stats[lbl, cv2.CC_STAT_HEIGHT])
                area = int(cc_stats[lbl, cv2.CC_STAT_AREA])
                if max(bw, bh) >= 45 or area >= 180:
                    borders_base[cc_lbls == lbl] = 255

        # Progressive gap-sealing: start tight (5px) so narrow straights stay razor-clean
        base_k = 5
        for seal_k in (base_k, 9, 13, 19):
            borders = cv2.morphologyEx(
                borders_base,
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
                area_nz = int(cv2.countNonZero(mask))
                # Guard: reject if it leaked across >65% of canvas; retry wider seal_k
                if 200 <= area_nz < int(0.65 * h * w):
                    # Fill tiny internal dash holes cleanly so centerline dashes don't punch holes
                    inv = cv2.bitwise_not(mask)
                    n_h, h_lbls, h_stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
                    for hlbl in range(1, n_h):
                        h_area = int(h_stats[hlbl, cv2.CC_STAT_AREA])
                        hx0, hy0 = int(h_stats[hlbl, cv2.CC_STAT_LEFT]), int(h_stats[hlbl, cv2.CC_STAT_TOP])
                        hbw, hbh = int(h_stats[hlbl, cv2.CC_STAT_WIDTH]), int(h_stats[hlbl, cv2.CC_STAT_HEIGHT])
                        if h_area <= 600 and hx0 > 0 and hy0 > 0 and (hx0 + hbw) < w and (hy0 + hbh) < h:
                            mask[h_lbls == hlbl] = 255
                    # Smooth any tiny border-seal notches without leaking across walls
                    mask = cv2.morphologyEx(
                        mask,
                        cv2.MORPH_CLOSE,
                        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
                    )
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


def _zhang_suen_thinning(binary_01: np.ndarray, max_iters: int = 80) -> np.ndarray:
    """Fast vectorized Zhang-Suen topological thinning on a 0/1 uint8 image."""
    img = (binary_01 > 0).astype(np.uint8)
    for _ in range(max_iters):
        changed = False
        for step in (0, 1):
            p2 = img[:-2, 1:-1]
            p3 = img[:-2, 2:]
            p4 = img[1:-1, 2:]
            p5 = img[2:, 2:]
            p6 = img[2:, 1:-1]
            p7 = img[2:, :-2]
            p8 = img[1:-1, :-2]
            p9 = img[:-2, :-2]
            p1 = img[1:-1, 1:-1]

            neighbors = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            transitions = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )

            if step == 0:
                cond = (p1 == 1) & (neighbors >= 2) & (neighbors <= 6) & (transitions == 1) & ((p2 * p4 * p6) == 0) & ((p4 * p6 * p8) == 0)
            else:
                cond = (p1 == 1) & (neighbors >= 2) & (neighbors <= 6) & (transitions == 1) & ((p2 * p4 * p8) == 0) & ((p2 * p6 * p8) == 0)

            if np.any(cond):
                img[1:-1, 1:-1][cond] = 0
                changed = True
        if not changed:
            break
    return img


def _prune_skeleton_spurs(skel_01: np.ndarray, max_iters: int = 250) -> np.ndarray:
    """Iteratively remove all dead-end skeleton pixels (degree <= 1) until only closed cycles remain."""
    img = (skel_01 > 0).astype(np.uint8)
    kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    for _ in range(max_iters):
        deg = cv2.filter2D(img, ddepth=cv2.CV_8U, kernel=kernel, borderType=cv2.BORDER_CONSTANT)
        endpoints = (img == 1) & (deg <= 1)
        if not np.any(endpoints):
            break
        img[endpoints] = 0
    return img


def extract_ordered_centerline(
    track_mask: np.ndarray,
    num_waypoints: int = 200,
) -> tuple[list[tuple[float, float]], float]:
    """Extract an ordered, spur-pruned, cyclically smoothed closed-loop centerline.

    Returns (waypoints, mean_road_half_width_px). If the mask does not contain a
    valid closed loop, degrades gracefully by returning ([], 0.0).
    """
    if track_mask is None or int(cv2.countNonZero(track_mask)) < 400:
        return [], 0.0

    h, w = track_mask.shape[:2]
    binary = (track_mask > 0).astype(np.uint8) * 255

    # 1. Fill small internal holes / brush specks before thinning so no false mini-cycles form
    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
    )
    inv = cv2.bitwise_not(binary)
    n_h, h_lbls, h_stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    for lbl in range(1, n_h):
        area = int(h_stats[lbl, cv2.CC_STAT_AREA])
        x0, y0 = int(h_stats[lbl, cv2.CC_STAT_LEFT]), int(h_stats[lbl, cv2.CC_STAT_TOP])
        bw, bh = int(h_stats[lbl, cv2.CC_STAT_WIDTH]), int(h_stats[lbl, cv2.CC_STAT_HEIGHT])
        touches_edge = (x0 == 0) or (y0 == 0) or (x0 + bw >= w) or (y0 + bh >= h)
        if not touches_edge and area <= 450:
            binary[h_lbls == lbl] = 255

    # Distance transform for road half-width estimation
    dist_full = cv2.distanceTransform(binary, cv2.DIST_L2, 5)

    # 2. Downscale 2x for fast (<15 ms) Zhang-Suen thinning + spur pruning
    scale = 2.0
    small_w, small_h = max(32, int(round(w / scale))), max(32, int(round(h / scale)))
    small = cv2.resize(binary, (small_w, small_h), interpolation=cv2.INTER_NEAREST)
    skel = _zhang_suen_thinning((small > 0).astype(np.uint8))
    pruned = _prune_skeleton_spurs(skel)

    # 3. Pick the longest closed cycle component
    num_cc, cc_lbls, cc_stats, _ = cv2.connectedComponentsWithStats(pruned, connectivity=8)
    best_lbl = 0
    best_count = 0
    for lbl in range(1, num_cc):
        cnt = int(cc_stats[lbl, cv2.CC_STAT_AREA])
        if cnt > best_count:
            best_count = cnt
            best_lbl = lbl

    if best_lbl == 0 or best_count < 40:
        return [], 0.0

    ys, xs = np.where(cc_lbls == best_lbl)
    pts_set = set(zip(xs.tolist(), ys.tolist()))

    # 4. Walk the closed loop in order using 8-neighbor traversal
    start = min(pts_set)  # deterministic top-left-most pixel
    ordered: list[tuple[int, int]] = [start]
    visited = {start}
    nbr_offsets = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]

    curr = start
    while True:
        cx, cy = curr
        next_pt: Optional[tuple[int, int]] = None
        for dx, dy in nbr_offsets:
            cand = (cx + dx, cy + dy)
            if cand in pts_set and cand not in visited:
                next_pt = cand
                break
        if next_pt is None:
            break
        ordered.append(next_pt)
        visited.add(next_pt)
        curr = next_pt

    if len(ordered) < 35:
        return [], 0.0

    # Verify it forms a true closed loop (end connects back near start)
    close_dist = math.hypot(ordered[-1][0] - ordered[0][0], ordered[-1][1] - ordered[0][1])
    if close_dist > 8.0:
        return [], 0.0

    # 5. Scale back to full top-down coordinates & resample evenly by arc length
    pts = np.array(ordered, dtype=np.float32) * float(scale)
    closed_pts = np.vstack([pts, pts[0:1]])
    seg_lens = np.linalg.norm(np.diff(closed_pts, axis=0), axis=1)
    cum_len = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = float(cum_len[-1])
    if total_len < 120.0:
        return [], 0.0

    n_out = max(40, int(num_waypoints))
    sample_s = np.linspace(0.0, total_len, n_out, endpoint=False)
    rx = np.interp(sample_s, cum_len, closed_pts[:, 0])
    ry = np.interp(sample_s, cum_len, closed_pts[:, 1])

    # 6. Cyclic moving-average smoothing (2 passes, window=7) for smooth tangents
    win = 7
    half = win // 2
    for _ in range(2):
        rx_pad = np.concatenate([rx[-half:], rx, rx[:half]])
        ry_pad = np.concatenate([ry[-half:], ry, ry[:half]])
        kernel = np.ones(win, dtype=np.float32) / float(win)
        rx = np.convolve(rx_pad, kernel, mode="valid")
        ry = np.convolve(ry_pad, kernel, mode="valid")

    waypoints = [(float(x), float(y)) for x, y in zip(rx, ry)]

    # Estimate mean road half-width from distance transform along centerline
    sample_xs = np.clip(np.round(rx).astype(int), 0, w - 1)
    sample_ys = np.clip(np.round(ry).astype(int), 0, h - 1)
    half_widths = dist_full[sample_ys, sample_xs]
    valid_hw = half_widths[half_widths > 2.0]
    mean_hw = float(np.median(valid_hw)) if len(valid_hw) > 0 else 28.0

    return waypoints, mean_hw


def auto_place_sectors_from_finish(
    centerline_waypoints: Sequence[tuple[float, float]],
    finish_gate: LineGate,
    track_mask: Optional[np.ndarray],
    parallax_margin_px: int = 10,
    min_half_len_px: float = 24.0,
    max_half_len_px: float = 52.0,
) -> list[LineGate]:
    """Auto-place S1, S2, S3 evenly along the closed centerline from a Shared Finish Line.

    Snaps the finish line midpoint to the nearest centerline waypoint, places
    S1/S2/S3 at 25%/50%/75% of the loop, computes tangents over a smoothed
    waypoint window, and clamps gate half-lengths to local road width + parallax
    so gates never protrude into adjacent track lanes on tight hairpins.
    """
    n = len(centerline_waypoints)
    if n < 12:
        return []

    pts = np.array(centerline_waypoints, dtype=np.float32)
    mid_x = 0.5 * (finish_gate.p1[0] + finish_gate.p2[0])
    mid_y = 0.5 * (finish_gate.p1[1] + finish_gate.p2[1])
    dists = np.hypot(pts[:, 0] - mid_x, pts[:, 1] - mid_y)
    i0 = int(np.argmin(dists))

    def _probe_side(cx: float, cy: float, nx: float, ny: float, sign: float) -> float:
        if track_mask is None:
            return float(np.clip(34.0, min_half_len_px, max_half_len_px))
        h, w = track_mask.shape[:2]
        road_dist = 0.0
        for step in range(1, int(max_half_len_px) + 1):
            sx = int(round(cx + sign * nx * step))
            sy = int(round(cy + sign * ny * step))
            if sx < 0 or sx >= w or sy < 0 or sy >= h:
                break
            if track_mask[sy, sx] > 0:
                road_dist = float(step)
            elif road_dist > 0.0:
                break
        extended = road_dist + float(parallax_margin_px) + 4.0
        return float(np.clip(extended, min_half_len_px, max_half_len_px))

    gates: list[LineGate] = []
    win = max(2, min(5, n // 30))
    for s_idx, frac in enumerate((0.25, 0.50, 0.75), start=1):
        idx = (i0 + int(round(frac * n))) % n
        cx, cy = float(pts[idx, 0]), float(pts[idx, 1])

        p_prev = pts[(idx - win) % n]
        p_next = pts[(idx + win) % n]
        tx = float(p_next[0] - p_prev[0])
        ty = float(p_next[1] - p_prev[1])
        tnorm = max(1e-6, math.hypot(tx, ty))
        nx, ny = -ty / tnorm, tx / tnorm

        d_neg = _probe_side(cx, cy, nx, ny, -1.0)
        d_pos = _probe_side(cx, cy, nx, ny, +1.0)
        p1 = (cx - nx * d_neg, cy - ny * d_neg)
        p2 = (cx + nx * d_pos, cy + ny * d_pos)
        gates.append(LineGate(p1=p1, p2=p2, label=f"S{s_idx}"))

    return gates


def detect_aruco_corners(
    frame_bgr: np.ndarray,
) -> tuple[Optional[list[tuple[float, float]]], list[int], list[int]]:
    """Detect 4 mat corner ArUco markers (DICT_4X4_50, IDs 0=TL, 1=TR, 2=BR, 3=BL).

    Uses exact marker centers (invariant to paper sticker rotation on the mat).
    Returns (ordered_corners_or_None, found_ids, missing_ids).
    """
    required = [0, 1, 2, 3]
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, params)

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    corners_list, ids, _ = detector.detectMarkers(gray)

    centers: dict[int, tuple[float, float]] = {}
    if ids is not None and len(ids) > 0:
        for pts, mid_arr in zip(corners_list, ids.flatten()):
            mid = int(mid_arr)
            if mid in required:
                c = pts[0].mean(axis=0)
                centers[mid] = (float(c[0]), float(c[1]))

    found = [i for i in required if i in centers]
    missing = [i for i in required if i not in centers]
    if missing:
        return None, found, missing

    return [centers[0], centers[1], centers[2], centers[3]], found, []


def auto_detect_track_mask(bg_topdown_bgr: np.ndarray) -> Optional[np.ndarray]:
    """Automatically detect a closed track loop (annulus) bounded by dark continuous borders.

    Uses illumination-invariant Black Top-Hat with progressive gap-sealing (7 -> 11 -> 15 -> 19 px)
    and verifies closed nested-polygon (ring/annulus) topology plus internal dashed centerline
    support so white, pink, and moderately shadowed mats calibrate reliably in one click.
    Returns None if no reliable loop is found (preserving any existing manual mask).
    """
    if bg_topdown_bgr is None or bg_topdown_bgr.size == 0:
        return None

    h, w = bg_topdown_bgr.shape[:2]
    total_area = float(h * w)

    gray = cv2.cvtColor(bg_topdown_bgr, cv2.COLOR_BGR2GRAY)
    local_bg = cv2.morphologyEx(
        gray,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)),
    )
    dark = cv2.subtract(local_bg, gray)

    best_mask: Optional[np.ndarray] = None
    best_score = 0.0

    # Try standard contrast first (14), then gentler contrast (10) for pink/dim mats
    for line_thresh in (14, 10):
        raw_dark = (dark >= line_thresh).astype(np.uint8) * 255
        raw_dark = cv2.morphologyEx(
            raw_dark,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        )

        # Separate long continuous border walls (>=75px or >=280px^2) from centerline dashes
        # so long dashes near narrow straights NEVER become walls or bridge to borders.
        n_cc, cc_lbls, cc_stats, _ = cv2.connectedComponentsWithStats(raw_dark, connectivity=8)
        borders = np.zeros_like(raw_dark)
        dashes = np.zeros_like(raw_dark)
        for lbl in range(1, n_cc):
            bw = int(cc_stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(cc_stats[lbl, cv2.CC_STAT_HEIGHT])
            area = int(cc_stats[lbl, cv2.CC_STAT_AREA])
            max_dim = max(bw, bh)
            if max_dim >= 75 or area >= 280:
                borders[cc_lbls == lbl] = 255
            elif 4 <= max_dim <= 65 and 6 <= area <= 260:
                dashes[cc_lbls == lbl] = 255

        if int(cv2.countNonZero(borders)) < 200:
            # Fallback for fragmented borders
            for lbl in range(1, n_cc):
                bw = int(cc_stats[lbl, cv2.CC_STAT_WIDTH])
                bh = int(cc_stats[lbl, cv2.CC_STAT_HEIGHT])
                area = int(cc_stats[lbl, cv2.CC_STAT_AREA])
                if max(bw, bh) >= 45 or area >= 180:
                    borders[cc_lbls == lbl] = 255

        if int(cv2.countNonZero(borders)) < 200:
            continue

        # Progressive gap-sealing starting tight (5px) so narrow straights stay razor-clean
        for seal_k in (5, 9, 13, 19):
            borders_sealed = cv2.morphologyEx(
                borders,
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (seal_k, seal_k)),
            )
            free = cv2.bitwise_not(borders_sealed)
            n_reg, reg_lbls, reg_stats, _ = cv2.connectedComponentsWithStats(free, connectivity=4)

            for lbl in range(1, n_reg):
                area = int(reg_stats[lbl, cv2.CC_STAT_AREA])
                area_frac = area / total_area
                if area_frac < 0.06 or area_frac > 0.65:
                    continue
                x0 = int(reg_stats[lbl, cv2.CC_STAT_LEFT])
                y0 = int(reg_stats[lbl, cv2.CC_STAT_TOP])
                bw = int(reg_stats[lbl, cv2.CC_STAT_WIDTH])
                bh = int(reg_stats[lbl, cv2.CC_STAT_HEIGHT])
                if x0 == 0 or y0 == 0 or (x0 + bw) >= w or (y0 + bh) >= h:
                    continue

                cand = (reg_lbls == lbl).astype(np.uint8) * 255
                # Accept white, pink, and moderately shadowed road surfaces (>= 80)
                mean_l = float(cv2.mean(gray, mask=cand)[0])
                if mean_l < 80.0:
                    continue

                # Check closed-ring (annulus) topology: outer polygon containing a real inner island hole
                inv_c = cv2.bitwise_not(cand)
                n_h, _, h_stats, _ = cv2.connectedComponentsWithStats(inv_c, connectivity=8)
                has_inner_island = False
                for hlbl in range(1, n_h):
                    hx0 = int(h_stats[hlbl, cv2.CC_STAT_LEFT])
                    hy0 = int(h_stats[hlbl, cv2.CC_STAT_TOP])
                    hbw = int(h_stats[hlbl, cv2.CC_STAT_WIDTH])
                    hbh = int(h_stats[hlbl, cv2.CC_STAT_HEIGHT])
                    h_area = int(h_stats[hlbl, cv2.CC_STAT_AREA])
                    if hx0 > 0 and hy0 > 0 and (hx0 + hbw) < w and (hy0 + hbh) < h:
                        if h_area >= int(0.025 * total_area):
                            has_inner_island = True
                            break

                dash_overlap = cv2.bitwise_and(dashes, cand)
                n_dash_blobs, _ = cv2.connectedComponents(dash_overlap, connectivity=8)
                dash_count = max(0, n_dash_blobs - 1)
                if not has_inner_island and dash_count < 4:
                    continue
                if has_inner_island and dash_count < 2:
                    continue

                # Prefer smaller seal_k (cleaner edges), ring topology, and strong internal dash support
                ring_bonus = 500.0 if has_inner_island else 0.0
                seal_penalty = float(seal_k) * 4.0
                score = ring_bonus + float(dash_count) * 100.0 + float(area) * 0.01 - seal_penalty
                if score > best_score:
                    best_score = score
                    best_mask = cand

            if best_mask is not None and best_score >= 700.0:
                break
        if best_mask is not None and best_score >= 700.0:
            break

    if best_mask is None:
        return None

    # Fill tiny internal dash holes cleanly & smooth any border-seal notches
    inv = cv2.bitwise_not(best_mask)
    n_h, h_lbls, h_stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    for lbl in range(1, n_h):
        h_area = int(h_stats[lbl, cv2.CC_STAT_AREA])
        x0, y0 = int(h_stats[lbl, cv2.CC_STAT_LEFT]), int(h_stats[lbl, cv2.CC_STAT_TOP])
        bw, bh = int(h_stats[lbl, cv2.CC_STAT_WIDTH]), int(h_stats[lbl, cv2.CC_STAT_HEIGHT])
        if h_area <= 600 and x0 > 0 and y0 > 0 and (x0 + bw) < w and (y0 + bh) < h:
            best_mask[h_lbls == lbl] = 255
    best_mask = cv2.morphologyEx(
        best_mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    )

    return best_mask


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

