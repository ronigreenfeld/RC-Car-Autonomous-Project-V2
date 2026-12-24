"""FastAPI APIRouter for Overhead Autonomous Driving (Issue #3)."""

from __future__ import annotations

import asyncio
import io
from pathlib import Path
from typing import Any, AsyncGenerator
import zipfile

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel

from src.overhead_drive.service import OVERHEAD_EXPORTS_ROOT, get_overhead_drive_service
from src.referee.exporter import EXPORTS_ROOT as REFEREE_EXPORTS_ROOT

overhead_drive_router = APIRouter(tags=["overhead_drive"])


class ConnectRequest(BaseModel):
    mode: str = "sim"  # "sim" | "live"


class EstopRequest(BaseModel):
    reason: str = "Manual E-STOP"


class DriveConfigRequest(BaseModel):
    config: dict[str, Any]


class LiveCameraRequest(BaseModel):
    camera_index: int = 1


@overhead_drive_router.get("/api/overhead_drive/status")
def api_overhead_drive_status() -> dict[str, Any]:
    return get_overhead_drive_service().get_status()


@overhead_drive_router.post("/api/overhead_drive/connect")
def api_overhead_drive_connect(req: ConnectRequest) -> dict[str, Any]:
    svc = get_overhead_drive_service()
    ok, msg = svc.connect(mode=req.mode)
    return {"ok": ok, "mode": req.mode, "message": msg, "config": svc.get_status().get("config", {})}


@overhead_drive_router.post("/api/overhead_drive/disconnect")
def api_overhead_drive_disconnect() -> dict[str, Any]:
    get_overhead_drive_service().disconnect()
    return {"ok": True}


@overhead_drive_router.post("/api/overhead_drive/start")
def api_overhead_drive_start() -> dict[str, Any]:
    svc = get_overhead_drive_service()
    ok, msg = svc.start_driving()
    st = svc.get_status()
    return {"ok": ok, "fsm_state": st["fsm_state"], "message": msg}


@overhead_drive_router.post("/api/overhead_drive/estop")
def api_overhead_drive_estop(req: EstopRequest) -> dict[str, Any]:
    out = get_overhead_drive_service().trigger_estop(reason=req.reason)
    return {"ok": True, "fsm_state": out.fsm_state, "stop_reason": out.stop_reason}


@overhead_drive_router.post("/api/overhead_drive/clear_estop")
def api_overhead_drive_clear_estop() -> dict[str, Any]:
    ok, msg = get_overhead_drive_service().clear_estop()
    return {"ok": ok, "fsm_state": "IDLE", "message": msg}


@overhead_drive_router.post("/api/overhead_drive/reset")
def api_overhead_drive_reset() -> dict[str, Any]:
    ok, msg = get_overhead_drive_service().reset()
    return {"ok": ok, "message": msg}


@overhead_drive_router.post("/api/overhead_drive/finish")
def api_overhead_drive_finish() -> dict[str, Any]:
    ok, export_id, msg = get_overhead_drive_service().finish_run()
    return {"ok": ok, "export_ready": export_id is not None, "last_export_id": export_id, "message": msg}


@overhead_drive_router.get("/api/overhead_drive/exports/{run_id}/download")
def api_overhead_drive_export_download(run_id: str) -> Response:
    """Package a finished Overhead Drive run folder into a downloadable ZIP bundle."""
    safe_id = Path(run_id).name
    if not safe_id or safe_id != run_id or safe_id in (".", "..", "uploads"):
        raise HTTPException(status_code=400, detail="Invalid run_id")

    svc = get_overhead_drive_service()
    st = svc.get_status()
    if st.get("fsm_state") in ("DRIVING", "SAFETY_PAUSE"):
        raise HTTPException(status_code=409, detail="Finish the run before downloading ZIP")

    # Locate run directory under runs/overhead_drive/ or runs/referee/
    run_dir: Path | None = None
    for root in (OVERHEAD_EXPORTS_ROOT, REFEREE_EXPORTS_ROOT):
        cand = (root / safe_id).resolve()
        if str(cand).startswith(str(root.resolve())) and cand.is_dir():
            run_dir = cand
            break

    if run_dir is None:
        raise HTTPException(status_code=404, detail=f"Run export '{safe_id}' not found")

    svc.flush_fpv_recorder_if_targeting(run_dir)
    files = sorted([f for f in run_dir.iterdir() if f.is_file()])
    if not files:
        raise HTTPException(status_code=404, detail="No export files found")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in files:
            zf.write(fp, arcname=fp.name)
    buf.seek(0)
    return Response(
        content=buf.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{safe_id}.zip"'},
    )


@overhead_drive_router.post("/api/overhead_drive/config")
def api_overhead_drive_config(req: DriveConfigRequest) -> dict[str, Any]:
    svc = get_overhead_drive_service()
    cfg = svc.update_config(req.config)
    rejected = bool(getattr(svc, "_last_config_rejected", False))
    msg = str(svc.get_status().get("last_message", ""))
    return {"ok": not rejected, "rejected": rejected, "message": msg, "config": cfg}


@overhead_drive_router.post("/api/overhead_drive/camera")
def api_overhead_drive_camera(req: LiveCameraRequest) -> dict[str, Any]:
    ok, msg = get_overhead_drive_service().switch_live_camera(req.camera_index)
    return {"ok": ok, "camera_index": int(req.camera_index), "message": msg}


async def _drive_mjpeg_generator(request: Request) -> AsyncGenerator[bytes, None]:
    svc = get_overhead_drive_service()
    last_seq = -1
    while True:
        if await request.is_disconnected():
            break
        seq, jpg = await asyncio.to_thread(svc.get_latest_jpeg)
        if jpg is not None and seq != last_seq:
            last_seq = seq
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            )
            await asyncio.sleep(0.005)
        else:
            await asyncio.sleep(0.020)


@overhead_drive_router.get("/overhead_drive/video_feed")
async def overhead_drive_video_feed(request: Request) -> StreamingResponse:
    return StreamingResponse(
        _drive_mjpeg_generator(request),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


async def _fpv_pip_mjpeg_generator(request: Request) -> AsyncGenerator[bytes, None]:
    svc = get_overhead_drive_service()
    last_seq = -1
    last_offline_push = 0.0
    while True:
        if await request.is_disconnected():
            break
        seq, jpg = await asyncio.to_thread(svc.get_latest_fpv_pip_jpeg)
        now = asyncio.get_event_loop().time()
        if jpg and (seq != last_seq or (seq == 0 and (now - last_offline_push) >= 1.0)):
            last_seq = seq
            if seq == 0:
                last_offline_push = now
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            )
            await asyncio.sleep(0.095)  # ~10 FPS lightweight PiP
        else:
            await asyncio.sleep(0.08)


@overhead_drive_router.get("/overhead_drive/fpv_pip_feed")
async def overhead_drive_fpv_pip_feed(request: Request) -> StreamingResponse:
    return StreamingResponse(
        _fpv_pip_mjpeg_generator(request),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )
