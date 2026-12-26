"""FastAPI APIRouter for the isolated Overhead Smart Referee process."""

from __future__ import annotations

import asyncio
import io
from pathlib import Path
import re
from typing import Any, AsyncGenerator, Optional
import zipfile

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel

from src.referee.camera_discovery import discover_usb_cameras
from src.referee.exporter import EXPORTS_ROOT, list_race_exports
from src.referee.worker import RefereeProcessManager, UPLOADS_DIR, list_overhead_videos

referee_router = APIRouter(tags=["referee"])
_manager = RefereeProcessManager()


def get_referee_manager() -> RefereeProcessManager:
    return _manager


def shutdown_referee() -> None:
    _manager.shutdown()
    if UPLOADS_DIR.is_dir():
        for fp in list(UPLOADS_DIR.iterdir()):
            if fp.is_file():
                try:
                    fp.unlink()
                except OSError:
                    pass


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
    auto_sectors: bool = True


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


class VideoSeekRequest(BaseModel):
    frame: int = 0


class ClearStepRequest(BaseModel):
    step: str  # "corners" | "mask" | "sectors" | "shared_line" | "colors"


@referee_router.get("/api/referee/videos")
def api_referee_videos() -> dict[str, Any]:
    return {"videos": list_overhead_videos()}


@referee_router.get("/api/referee/exports")
def api_referee_exports() -> dict[str, Any]:
    return {"exports": list_race_exports()}


@referee_router.get("/api/referee/exports/{race_id}/download")
def api_referee_export_download(race_id: str) -> Response:
    """Package a finished race export directory into a downloadable ZIP bundle."""
    safe_id = Path(race_id).name
    if not safe_id or safe_id != race_id or safe_id in (".", "..", "uploads"):
        raise HTTPException(status_code=400, detail="Invalid race_id")

    race_dir = (EXPORTS_ROOT / safe_id).resolve()
    exports_root_resolved = EXPORTS_ROOT.resolve()
    if not str(race_dir).startswith(str(exports_root_resolved)) or not race_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Race export '{safe_id}' not found")

    # Pre-ZIP flush guard: ensure passive FPV recorder closes fpv_raw.mp4 if writing to this race_dir
    try:
        from src.overhead_drive.service import get_overhead_drive_service

        get_overhead_drive_service().flush_fpv_recorder_if_targeting(race_dir)
    except Exception:
        pass

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(race_dir.iterdir()):
            if file_path.is_file():
                zf.write(file_path, arcname=file_path.name)
    buf.seek(0)
    return Response(
        content=buf.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{safe_id}.zip"'},
    )


@referee_router.post("/api/referee/upload_video")
async def api_referee_upload_video(file: UploadFile = File(...)) -> dict[str, Any]:
    """Save an uploaded overhead video under gitignored runs/referee/uploads/ and load it PAUSED on Frame 0."""
    orig_name = Path(file.filename or "overhead.mp4").name
    ext = Path(orig_name).suffix.lower()
    if ext not in {".mp4", ".avi", ".mov", ".mkv"}:
        raise HTTPException(status_code=400, detail="Unsupported video format (use .mp4, .avi, .mov, or .mkv)")

    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(orig_name).stem).strip("._-") or "overhead"
    safe_name = f"{stem}{ext}"
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    # Session-only temporary upload: clear previous uploaded files so no persistent history accumulates
    for old_f in list(UPLOADS_DIR.iterdir()):
        if old_f.is_file() and old_f.name != safe_name:
            try:
                old_f.unlink()
            except OSError:
                pass
    dest = UPLOADS_DIR / safe_name

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded video file is empty")
    dest.write_bytes(content)

    _manager.ensure_started()
    source_id = f"upload:{safe_name}"
    ok = _manager.send_command({"action": "set_source", "source": source_id}, auto_start=True)
    return {"ok": ok, "filename": safe_name, "source": source_id}


@referee_router.post("/api/referee/video_seek")
def api_referee_video_seek(req: VideoSeekRequest) -> dict[str, Any]:
    ok = _manager.send_command({"action": "video_seek", "frame": int(req.frame)})
    return {"ok": ok, "frame": int(req.frame)}


@referee_router.post("/api/referee/auto_corners")
def api_referee_auto_corners() -> dict[str, Any]:
    ok = _manager.send_command({"action": "auto_corners"})
    return {"ok": ok}


@referee_router.post("/api/referee/auto_mask")
def api_referee_auto_mask() -> dict[str, Any]:
    ok = _manager.send_command({"action": "auto_mask"})
    return {"ok": ok}


@referee_router.post("/api/referee/clear_step")
def api_referee_clear_step(req: ClearStepRequest) -> dict[str, Any]:
    ok = _manager.send_command({"action": "clear_step", "step": req.step})
    return {"ok": ok, "step": req.step}


@referee_router.post("/api/referee/recompute_centerline")
def api_referee_recompute_centerline() -> dict[str, Any]:
    ok = _manager.send_command({"action": "recompute_centerline"})
    return {"ok": ok}


@referee_router.post("/api/referee/video_control")
def api_referee_video_control(req: VideoControlRequest) -> dict[str, Any]:
    ok = _manager.send_command({"action": "video_control", "command": req.command})
    return {"ok": ok, "command": req.command}


@referee_router.get("/api/referee/status")
def api_referee_status() -> dict[str, Any]:
    return _manager.get_status()


@referee_router.get("/api/referee/cameras")
def api_referee_cameras() -> dict[str, Any]:
    return {"cameras": discover_usb_cameras()}


@referee_router.get("/api/referee/world_state")
def api_referee_world_state() -> dict[str, Any]:
    return {"world_state": _manager.get_world_state()}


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
    ok = _manager.send_command(
        {"action": "set_shared_line", "gate": gate, "auto_sectors": req.auto_sectors}
    )
    return {"ok": ok, "auto_sectors": req.auto_sectors}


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

