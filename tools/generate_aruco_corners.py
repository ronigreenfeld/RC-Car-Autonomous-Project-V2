"""CLI helper to generate a printable A4 sheet of 4 ArUco corner markers.

Dictionary: cv2.aruco.DICT_4X4_50
Corner IDs: 0=TL, 1=TR, 2=BR, 3=BL
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

CORNER_LABELS: tuple[tuple[int, str], ...] = (
    (0, "ID 0: TL"),
    (1, "ID 1: TR"),
    (2, "ID 2: BR"),
    (3, "ID 3: BL"),
)


def generate_aruco_a4_sheet(out_path: Path | str, marker_px: int = 420) -> Path:
    """Render an A4-proportioned printable PNG containing ArUco DICT_4X4_50 IDs 0-3."""
    # A4 portrait at ~150 DPI (1240 x 1754)
    sheet_w, sheet_h = 1240, 1754
    canvas = np.full((sheet_h, sheet_w, 3), 255, dtype=np.uint8)
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

    cv2.putText(
        canvas,
        "Overhead Smart Referee - 4-Corner ArUco Markers (DICT_4X4_50)",
        (80, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Cut and place at mat corners: 0=TL, 1=TR, 2=BR, 3=BL (marker centers define corners)",
        (80, 135),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (70, 70, 70),
        1,
        cv2.LINE_AA,
    )

    positions = [
        (130, 240),
        (690, 240),
        (690, 960),
        (130, 960),
    ]
    for (marker_id, label), (x0, y0) in zip(CORNER_LABELS, positions):
        marker_gray = cv2.aruco.generateImageMarker(aruco_dict, marker_id, marker_px)
        marker_bgr = cv2.cvtColor(marker_gray, cv2.COLOR_GRAY2BGR)
        canvas[y0 : y0 + marker_px, x0 : x0 + marker_px] = marker_bgr
        cv2.rectangle(
            canvas,
            (x0 - 24, y0 - 24),
            (x0 + marker_px + 24, y0 + marker_px + 68),
            (180, 180, 180),
            2,
        )
        cv2.putText(
            canvas,
            label,
            (x0 + 10, y0 + marker_px + 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (20, 20, 20),
            2,
            cv2.LINE_AA,
        )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), canvas)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate printable A4 ArUco corner markers (DICT_4X4_50 IDs 0-3).")
    parser.add_argument("--out", default="runs/aruco_corners_a4.png", help="Output PNG path")
    parser.add_argument("--marker-px", type=int, default=420, help="Marker side length in pixels")
    args = parser.parse_args()
    saved = generate_aruco_a4_sheet(args.out, marker_px=args.marker_px)
    print(f"Saved printable ArUco corner sheet to: {saved}")


if __name__ == "__main__":
    main()

