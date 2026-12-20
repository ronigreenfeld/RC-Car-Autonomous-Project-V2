"""Non-blocking Windows DirectShow USB camera discovery via imageio-ffmpeg.

Enumerates human-readable video capture device names in exact DirectShow index
order (1-to-1 aligned with cv2.VideoCapture(idx, cv2.CAP_DSHOW)) without opening
or locking any camera device.
"""

from __future__ import annotations

import re
import subprocess
import sys
from typing import Any

_DSHOW_VIDEO_RE = re.compile(r'"([^"]+)"\s*\(video\)')


def parse_dshow_video_devices(stderr_text: str) -> list[dict[str, Any]]:
    """Parse `ffmpeg -list_devices true -f dshow -i dummy` stderr into indexed cameras."""
    devices: list[dict[str, Any]] = []
    for idx, match in enumerate(_DSHOW_VIDEO_RE.finditer(stderr_text)):
        name = match.group(1).strip()
        devices.append({"index": idx, "name": name})
    return devices


def discover_usb_cameras(timeout_s: float = 2.0) -> list[dict[str, Any]]:
    """Return list of {index, name} video cameras without locking any device.

    Falls back cleanly to generic USB Webcam 0/1/2 entries on non-Windows or
    if ffmpeg discovery is unavailable or times out.
    """
    fallback = [
        {"index": 0, "name": "USB Webcam 0"},
        {"index": 1, "name": "USB Webcam 1"},
        {"index": 2, "name": "USB Webcam 2"},
    ]
    if sys.platform != "win32":
        return fallback

    try:
        import imageio_ffmpeg

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        proc = subprocess.run(
            [ffmpeg_exe, "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
            capture_output=True,
            text=True,
            timeout=float(timeout_s),
        )
        found = parse_dshow_video_devices(proc.stderr or "")
        return found if found else fallback
    except Exception:
        return fallback

