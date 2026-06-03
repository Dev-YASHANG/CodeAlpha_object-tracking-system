"""
main.py
FastAPI server: routing, WebSocket streaming, and pipeline lifecycle management.
Run with: uvicorn main:app --reload --host 0.0.0.0 --port 8000
"""

import asyncio
import base64
import json
import logging
import os
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi import Request
from pydantic import BaseModel, Field

from core_vision import VisionPipeline, CONF_THRESHOLD, IOU_THRESHOLD

logger = logging.getLogger("main")

# ---------------------------------------------------------------------------
# Application-level pipeline instance
# ---------------------------------------------------------------------------
pipeline = VisionPipeline()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model once at startup; clean up on shutdown."""
    logger.info("=== Object Detection & Tracking Engine starting ===")
    pipeline.load_model()
    yield
    pipeline.stop()
    logger.info("=== Engine shut down ===")


app = FastAPI(
    title="Object Detection & Tracking Engine",
    description="Real-time YOLO + SORT tracking streamed over WebSockets",
    version="1.0.0",
    lifespan=lifespan,
)

templates = Jinja2Templates(directory="templates")


# ---------------------------------------------------------------------------
# Pydantic config models
# ---------------------------------------------------------------------------

class PipelineConfig(BaseModel):
    conf_threshold: float = Field(default=CONF_THRESHOLD, ge=0.0, le=1.0,
                                   description="Detection confidence threshold")
    iou_threshold:  float = Field(default=IOU_THRESHOLD,  ge=0.0, le=1.0,
                                   description="Non-maximum suppression IoU threshold")
    source:         Optional[str] = Field(default=None,
                                           description="Video file path or null for webcam")


class StatusResponse(BaseModel):
    running:    bool
    paused:     bool
    frame_num:  int
    conf_thr:   float
    source:     str


# ---------------------------------------------------------------------------
# HTTP routes
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/status", response_model=StatusResponse)
async def status():
    return StatusResponse(
        running   = pipeline.running,
        paused    = pipeline.paused,
        frame_num = pipeline.frame_num,
        conf_thr  = pipeline.conf_thr,
        source    = str(pipeline.source),
    )


@app.post("/config")
async def configure(cfg: PipelineConfig):
    """Hot-update detection parameters without restarting the server."""
    pipeline.conf_thr = cfg.conf_threshold
    if cfg.source is not None:
        new_src = int(cfg.source) if cfg.source.isdigit() else cfg.source
        if pipeline.source != new_src:
            pipeline.source = new_src
            pipeline.stop()
            await asyncio.sleep(0.2)
            pipeline.running = False
    logger.info("Config updated: conf=%.2f, source=%s",
                pipeline.conf_thr, pipeline.source)
    return {"status": "ok", "conf_threshold": pipeline.conf_thr}


@app.post("/pause")
async def pause():
    pipeline.paused = not pipeline.paused
    return {"paused": pipeline.paused}


# ---------------------------------------------------------------------------
# WebSocket streaming endpoint
# ---------------------------------------------------------------------------

@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    logger.info("WebSocket client connected: %s", ws.client)

    # Reset tracker state for fresh session
    from core_vision import SORTTracker
    pipeline.tracker = SORTTracker(max_age=15, min_hits=2)
    pipeline.running  = False
    pipeline.paused   = False

    try:
        pipeline.open_capture(pipeline.source)
    except RuntimeError as exc:
        await ws.send_text(json.dumps({"error": str(exc)}))
        await ws.close()
        return

    loop = asyncio.get_event_loop()

    try:
        for frame_result in pipeline.frame_generator():
            # Handle incoming control messages without blocking
            try:
                raw = await asyncio.wait_for(ws.receive_text(), timeout=0.001)
                msg = json.loads(raw)
                _handle_control(msg)
            except asyncio.TimeoutError:
                pass
            except (WebSocketDisconnect, RuntimeError):
                break

            # Encode frame as base64 and build the JSON payload
            b64 = base64.b64encode(frame_result.jpeg_bytes).decode()
            payload = {
                "frame":        b64,
                "frame_num":    frame_result.frame_num,
                "fps":          frame_result.fps,
                "latency_ms":   frame_result.latency_ms,
                "track_count":  frame_result.track_count,
                "class_counts": frame_result.class_counts,
            }
            try:
                await ws.send_text(json.dumps(payload))
            except (WebSocketDisconnect, RuntimeError):
                break

            # Yield control to event loop so other coroutines can run
            await asyncio.sleep(0)

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected")
    finally:
        pipeline.stop()
        logger.info("Stream loop ended")


def _handle_control(msg: dict):
    """Process real-time control messages from the UI."""
    action = msg.get("action")
    if action == "pause":
        pipeline.paused = not pipeline.paused
    elif action == "set_conf":
        val = float(msg.get("value", pipeline.conf_thr))
        pipeline.conf_thr = max(0.0, min(1.0, val))
    elif action == "set_source":
        src = msg.get("value", "0")
        pipeline.source = int(src) if src.isdigit() else src
        pipeline.stop()
    logger.debug("Control: %s", msg)
