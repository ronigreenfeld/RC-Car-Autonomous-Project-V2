"""Non-blocking Windows DirectShow USB camera discovery via imageio-ffmpeg.

Enumerates human-readable video capture device names in exact DirectShow index
order (1-to-1 aligned with cv2.VideoCapture(idx, cv2.CAP_DSHOW)) without opening
or locking any camera device.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Optional

_DSHOW_VIDEO_RE = re.compile(r'"([^"]+)"\s*\(video\)')
CAMERA_PREFS_PATH = Path("profiles/referee/camera_prefs.json")
_BUILTIN_KEYWORDS = ("integrated", "built-in", "builtin", "front", "ir ", "infrared", "facetime", "user facing")


def load_last_camera_index(prefs_path: Path | str = CAMERA_PREFS_PATH) -> Optional[int]:
    """Load the last working USB camera index from gitignored local preferences."""
    p = Path(prefs_path)
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        idx = data.get("last_camera_index")
        return int(idx) if idx is not None else None
    except Exception:
        return None


def save_last_camera_index(index: int, prefs_path: Path | str = CAMERA_PREFS_PATH) -> None:
    """Persist the last working USB camera index to gitignored local preferences."""
    p = Path(prefs_path)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"last_camera_index": int(index)}, indent=2), encoding="utf-8")
    except Exception:
        pass


def select_preferred_usb_camera(
    cameras: list[dict[str, Any]],
    saved_index: Optional[int] = None,
) -> int:
    """Pick the best overhead USB camera index: saved working index > external USB > highest >= 1 > 0."""
    if not cameras:
        return int(saved_index) if saved_index is not None else 0

    valid_indices = [int(c["index"]) for c in cameras]
    if saved_index is not None and int(saved_index) in valid_indices:
        return int(saved_index)

    # Prefer cameras whose device name does not look like a built-in laptop webcam
    external = [
        c for c in cameras
        if not any(kw in str(c.get("name", "")).lower() for kw in _BUILTIN_KEYWORDS)
    ]
    if external:
        # If multiple external/generic entries exist (e.g. generic USB Webcam 0/1), prefer index >= 1
        non_zero_ext = [c for c in external if int(c["index"]) >= 1]
        if non_zero_ext and len(external) == len(cameras):
            return int(non_zero_ext[-1]["index"])
        return int(external[0]["index"])

    non_zero = [i for i in valid_indices if i >= 1]
    return int(non_zero[-1]) if non_zero else int(valid_indices[0])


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

