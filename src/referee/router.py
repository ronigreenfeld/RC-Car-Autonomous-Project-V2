"""FastAPI APIRouter for the isolated Overhead Smart Referee process."""

from __future__ import annotations

import asyncio
from typing import Any, AsyncGenerator, Optional

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from src.referee.worker import RefereeProcessManager, list_overhead_videos

referee_router = APIRouter(tags=["referee"])
_manager = RefereeProcessManager()


def get_referee_manager() -> RefereeProcessManager:
    return _manager


def shutdown_referee() -> None:
    _manager.shutdown()


class SourceRequest(BaseModel):
    source: str = "synthetic"


class ViewModeRequest(BaseModel):
    view_mode: str = "topdown"


class CornersRequest(BaseModel):
    corners: list[list[float]]


class MagicWandRequest(BaseModel):
    x: float
    y: float
    tolerance: float = 28.0


class MaskPolygonRequest(BaseModel):
    points: list[list[float]]
    erase: bool = False


class MaskBrushRequest(BaseModel):
    x: float
    y: float
    radius: int = 14
    erase: bool = False


class GatePayload(BaseModel):
    p1: list[float]
    p2: list[float]
    label: str = ""


class SectorsRequest(BaseModel):
    gates: list[GatePayload]


class SharedLineRequest(BaseModel):
    gate: Optional[GatePayload] = None


class SampleColorRequest(BaseModel):
    car_id: str = "Car A"
    x: float
    y: float


class ConfigUpdateRequest(BaseModel):
    config: dict[str, Any]


class ProfileRequest(BaseModel):
    name: str


class VideoControlRequest(BaseModel):
    command: str = "toggle_pause"  # "pause" | "resume" | "toggle_pause" | "restart"


@referee_router.get("/api/referee/videos")
def api_referee_videos() -> dict[str, Any]:
    return {"videos": list_overhead_videos()}


@referee_router.post("/api/referee/video_control")
def api_referee_video_control(req: VideoControlRequest) -> dict[str, Any]:
    ok = _manager.send_command({"action": "video_control", "command": req.command})
    return {"ok": ok, "command": req.command}


@referee_router.get("/api/referee/status")
def api_referee_status() -> dict[str, Any]:
    return _manager.get_status()


@referee_router.post("/api/referee/start")
def api_referee_start(req: SourceRequest) -> dict[str, Any]:
    _manager.ensure_started()
    _manager.send_command({"action": "set_source", "source": req.source}, auto_start=True)
    return {"ok": True, "source": req.source}


@referee_router.post("/api/referee/stop")
def api_referee_stop() -> dict[str, Any]:
    _manager.shutdown()
    return {"ok": True, "running": False}


@referee_router.post("/api/referee/view_mode")
def api_referee_view_mode(req: ViewModeRequest) -> dict[str, Any]:
    ok = _manager.send_command({"action": "set_view_mode", "view_mode": req.view_mode})
    return {"ok": ok, "view_mode": req.view_mode}


@referee_router.post("/api/referee/capture_bg")
def api_referee_capture_bg() -> dict[str, Any]:
    ok = _manager.send_command({"action": "capture_bg"})
    return {"ok": ok}


@referee_router.post("/api/referee/corners")
def api_referee_corners(req: CornersRequest) -> dict[str, Any]:
    ok = _manager.send_command({"action": "set_corners", "corners": req.corners})
    return {"ok": ok}


@referee_router.post("/api/referee/mask/magic_wand")
def api_referee_magic_wand(req: MagicWandRequest) -> dict[str, Any]:
    ok = _manager.send_command(
        {"action": "magic_wand_mask", "x": req.x, "y": req.y, "tolerance": req.tolerance}
    )
    return {"ok": ok}


@referee_router.post("/api/referee/mask/polygon")
def api_referee_mask_polygon(req: MaskPolygonRequest) -> dict[str, Any]:
    ok = _manager.send_command(
        {"action": "edit_mask_polygon", "points": req.points, "erase": req.erase}
    )
    return {"ok": ok}


@referee_router.post("/api/referee/mask/brush")
def api_referee_mask_brush(req: MaskBrushRequest) -> dict[str, Any]:
    ok = _manager.send_command(
        {
            "action": "edit_mask_brush",
            "x": req.x,
            "y": req.y,
            "radius": req.radius,
            "erase": req.erase,
        }
    )
    return {"ok": ok}


@referee_router.post("/api/referee/sectors")
def api_referee_sectors(req: SectorsRequest) -> dict[str, Any]:
    gates = [g.model_dump() for g in req.gates]
    ok = _manager.send_command({"action": "set_sectors", "gates": gates})
    return {"ok": ok, "count": len(gates)}


@referee_router.post("/api/referee/shared_line")
def api_referee_shared_line(req: SharedLineRequest) -> dict[str, Any]:
    gate = req.gate.model_dump() if req.gate is not None else None
    ok = _manager.send_command({"action": "set_shared_line", "gate": gate})
    return {"ok": ok}


@referee_router.post("/api/referee/sample_color")
def api_referee_sample_color(req: SampleColorRequest) -> dict[str, Any]:
    ok = _manager.send_command(
        {"action": "sample_color", "car_id": req.car_id, "x": req.x, "y": req.y}
    )
    return {"ok": ok, "car_id": req.car_id}


@referee_router.post("/api/referee/config")
def api_referee_config(req: ConfigUpdateRequest) -> dict[str, Any]:
    ok = _manager.send_command({"action": "update_config", "config": req.config})
    return {"ok": ok}


@referee_router.post("/api/referee/race/start")
def api_referee_race_start() -> dict[str, Any]:
    ok = _manager.send_command({"action": "start_race"})
    return {"ok": ok}


@referee_router.post("/api/referee/race/reset")
def api_referee_race_reset() -> dict[str, Any]:
    ok = _manager.send_command({"action": "reset_race"})
    return {"ok": ok}


@referee_router.post("/api/referee/profile/save")
def api_referee_profile_save(req: ProfileRequest) -> dict[str, Any]:
    ok = _manager.send_command({"action": "save_profile", "name": req.name})
    return {"ok": ok, "name": req.name}


@referee_router.post("/api/referee/profile/load")
def api_referee_profile_load(req: ProfileRequest) -> dict[str, Any]:
    ok = _manager.send_command({"action": "load_profile", "name": req.name})
    return {"ok": ok, "name": req.name}


async def _mjpeg_generator(request: Request) -> AsyncGenerator[bytes, None]:
    last_seq = -1
    while True:
        if await request.is_disconnected():
            break
        if not _manager.is_running():
            await asyncio.sleep(0.10)
            continue
        seq, jpg = _manager.get_latest_jpeg()
        if jpg is not None and seq != last_seq:
            last_seq = seq
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            )
            await asyncio.sleep(0.005)
        else:
            await asyncio.sleep(0.015)


@referee_router.get("/referee/video_feed")
async def referee_video_feed(request: Request) -> StreamingResponse:
    return StreamingResponse(
        _mjpeg_generator(request),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )

