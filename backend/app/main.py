import asyncio
import json
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from .config import settings
from .landmark_extractor import (
    MediaPipeHolisticSession,
    check_mediapipe_readiness,
    current_timestamp_ms,
)
from .schemas import (
    HealthResponse,
    LandmarkErrorResponse,
    LandmarkFrameResponse,
)

app = FastAPI(
    title="MED-04 MediaPipe Landmark Extraction API",
    version="0.1.0",
    description=(
        "Stage 5 real-time hand, pose, and facial landmark extraction service "
        "for MED-04. Does not perform sign recognition or clinical translation."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Reports FastAPI and MediaPipe Holistic readiness."""
    ready, mp_error = check_mediapipe_readiness()
    return HealthResponse(
        status="ok" if ready else "degraded",
        service="med04-landmark-extractor",
        stage="stage-5-mediapipe-landmarks",
        mediapipe_ready=ready,
        mediapipe_error=mp_error,
        timestamp_ms=current_timestamp_ms(),
    )


@app.websocket("/ws/landmarks")
async def landmarks_websocket(websocket: WebSocket) -> None:
    """Accepts live JPEG webcam frames and returns timestamped MediaPipe landmarks."""
    await websocket.accept()

    extractor: MediaPipeHolisticSession | None = None
    try:
        extractor = MediaPipeHolisticSession()
    except Exception as init_exc:
        error_payload = LandmarkErrorResponse(
            server_timestamp_ms=current_timestamp_ms(),
            error=f"Landmark extractor initialization failed: {init_exc}",
        )
        await websocket.send_json(error_payload.model_dump())
        await websocket.close(code=1011)
        return

    await websocket.send_json(
        {
            "type": "ready",
            "mediapipe_ready": True,
            "server_timestamp_ms": current_timestamp_ms(),
        }
    )

    try:
        while True:
            raw_message = await websocket.receive_text()
            try:
                message: dict[str, Any] = json.loads(raw_message)
            except json.JSONDecodeError:
                await websocket.send_json(
                    LandmarkErrorResponse(
                        server_timestamp_ms=current_timestamp_ms(),
                        error="Malformed JSON payload.",
                    ).model_dump()
                )
                continue

            msg_type = message.get("type")
            frame_id = (
                str(message["frame_id"])
                if message.get("frame_id") is not None
                else None
            )
            client_ts = (
                int(message["client_timestamp_ms"])
                if isinstance(message.get("client_timestamp_ms"), (int, float))
                else None
            )

            if msg_type == "ping":
                await websocket.send_json(
                    {
                        "type": "pong",
                        "client_timestamp_ms": client_ts,
                        "server_timestamp_ms": current_timestamp_ms(),
                    }
                )
                continue

            if msg_type != "frame":
                await websocket.send_json(
                    LandmarkErrorResponse(
                        frame_id=frame_id,
                        client_timestamp_ms=client_ts,
                        server_timestamp_ms=current_timestamp_ms(),
                        error=f"Unsupported message type: {msg_type}",
                    ).model_dump()
                )
                continue

            image_data = message.get("image")
            if not isinstance(image_data, str):
                await websocket.send_json(
                    LandmarkErrorResponse(
                        frame_id=frame_id,
                        client_timestamp_ms=client_ts,
                        server_timestamp_ms=current_timestamp_ms(),
                        error="Missing base64 image string in frame message.",
                    ).model_dump()
                )
                continue

            try:
                (
                    landmarks,
                    diagnostics,
                    width,
                    height,
                    processing_ms,
                ) = await asyncio.to_thread(extractor.process_frame, image_data)
                any_detected = (
                    landmarks.counts.pose > 0
                    or landmarks.counts.face > 0
                    or landmarks.counts.left_hand > 0
                    or landmarks.counts.right_hand > 0
                    or landmarks.counts.unknown_hands > 0
                )
                response = LandmarkFrameResponse(
                    processing_status=(
                        "landmarks_detected"
                        if any_detected
                        else "no_landmarks_detected"
                    ),
                    frame_id=frame_id,
                    client_timestamp_ms=client_ts,
                    server_timestamp_ms=current_timestamp_ms(),
                    processing_ms=processing_ms,
                    image_width=width,
                    image_height=height,
                    landmarks=landmarks,
                    diagnostics=diagnostics,
                )
                await websocket.send_json(response.model_dump())
            except ValueError as val_exc:
                await websocket.send_json(
                    LandmarkErrorResponse(
                        frame_id=frame_id,
                        client_timestamp_ms=client_ts,
                        server_timestamp_ms=current_timestamp_ms(),
                        error=str(val_exc),
                    ).model_dump()
                )
            except Exception as proc_exc:
                await websocket.send_json(
                    LandmarkErrorResponse(
                        frame_id=frame_id,
                        client_timestamp_ms=client_ts,
                        server_timestamp_ms=current_timestamp_ms(),
                        error=f"MediaPipe processing error: {proc_exc}",
                    ).model_dump()
                )
    except WebSocketDisconnect:
        pass
    finally:
        if extractor is not None:
            extractor.close()
