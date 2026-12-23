"""Overhead Autonomous Driving package (Issue #3).

Strictly separated from the baseline FPV pipeline (`src/vision_core.py`) and
hardware drivers (`src/hardware/*`), consuming read-only `OverheadWorldState`
from the Shared Overhead Vision & Map Layer (`src/referee/vision_layer.py`).
"""

from src.overhead_drive.authority import ControlAuthorityLock, ControlOwner, get_control_authority
from src.overhead_drive.closed_loop_sim import ClosedLoopOverheadSim
from src.overhead_drive.controller import (
    OverheadPurePursuitController,
    canonicalize_centerline_cw,
    signed_polygon_area_img,
)
from src.overhead_drive.fpv_recorder import PassiveFpvRecorder
from src.overhead_drive.types import (
    DriveControlOutput,
    DriveOverlayHint,
    OverheadDriveConfig,
    OverheadDriveState,
)

__all__ = [
    "ClosedLoopOverheadSim",
    "ControlAuthorityLock",
    "ControlOwner",
    "DriveControlOutput",
    "DriveOverlayHint",
    "OverheadDriveConfig",
    "OverheadDriveState",
    "OverheadPurePursuitController",
    "canonicalize_centerline_cw",
    "get_control_authority",
    "signed_polygon_area_img",
]
