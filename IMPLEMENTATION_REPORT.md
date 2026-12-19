# MED-04 CPU Latency Optimization — Implementation Report

## 1. Summary of Changes

All optimizations were implemented directly inside the existing FastAPI + MediaPipe Holistic backend and React + TypeScript frontend without introducing Docker, GPUs, or duplicate architectures, and without breaking existing endpoints, schemas, or tests.

### 1.1 Backend Changes

1. **Runtime Configuration ([backend/app/config.py](file:///c:/Users/HP/Downloads/med04/med04/backend/app/config.py), [backend/.env.example](file:///c:/Users/HP/Downloads/med04/med04/backend/.env.example))**
   - Added configurable CPU optimization settings:
     - `model_complexity: int = 0` (Pose Lite; preserves 33 pose, 468 face, and 21+21 hand landmarks)
     - `refine_face_landmarks: bool = False`
     - `hands_fallback_model_complexity: int = 0`
     - `smart_hands_fallback: bool = True`
     - `hands_fallback_no_pose_interval: int = 5`
     - `prewarm_session_pool_size: int = 1`

2. **MediaPipe Extractor & Binary Codec ([backend/app/landmark_extractor.py](file:///c:/Users/HP/Downloads/med04/med04/backend/app/landmark_extractor.py))**
   - **Binary JPEG Decoding**: Added `decode_jpeg_bytes` and `parse_binary_frame_packet` supporting both compact 16-byte framed binary packets (`MLF1` magic + `uint32` `frame_seq` + `float64` `client_timestamp_ms` + raw JPEG bytes) and raw JPEG binary frames (`0xFF 0xD8`), while retaining `decode_base64_image` for JSON text frames.
   - **Smart Wrist-Gated Hands Fallback**: Added `_should_run_hands_fallback` so full-frame `Hands(model_complexity=0)` fallback runs immediately when a missing hand's pose wrist is actually inside the frame (`0.02 <= x <= 0.98`, `0.02 <= y <= 0.98`, `vis >= 0.25`) or periodically when no person is detected, instead of wasting `+30–62 ms` per frame when an arm is lowered outside the frame.
   - **Direct Hot-Path Serialization**: Extracted `_process_bgr_core` and added `process_encoded_frame_json` to build plain Python dicts and serialize compact JSON (`separators=(",", ":")`) inside the worker thread—removing 543 per-frame Pydantic `LandmarkPoint` allocations and GC tail spikes (`66.06 ms → <= 1.34 ms`) while keeping `process_frame` / `process_bgr_frame` APIs intact for `isl_pipeline` and unit tests.
   - **Startup Warmup**: Added `MediaPipeHolisticSession.warmup()` to initialize TFLite XNNPACK delegates before the first user frame arrives.

3. **Decoupled WebSocket Pipeline & Session Pool ([backend/app/main.py](file:///c:/Users/HP/Downloads/med04/med04/backend/app/main.py), [backend/app/schemas.py](file:///c:/Users/HP/Downloads/med04/med04/backend/app/schemas.py))**
   - **Pre-warmed Session Pool (`_WarmSessionPool`)**: FastAPI `lifespan` pre-warms a spare `MediaPipeHolisticSession` on startup and replenishes asynchronously on connection handoff, eliminating cold connect/first-frame delay while maintaining per-connection MediaPipe tracking isolation.
   - **Bounded Latest-Frame Queue (`_LatestFrameSlot`)**: Decoupled `websocket.receive()` (reader loop) from inference (`inference_worker`), overwriting any unstarted queued frame and counting `dropped_frames` so stale frames never pile up when capture exceeds CPU throughput.
   - **Serialized MediaPipe Worker & Non-Blocking Event Loop**: Each WebSocket session executes decoding, color conversion, MediaPipe inference, and JSON serialization on a dedicated `ThreadPoolExecutor(max_workers=1)`, preserving monotonic temporal order for future ISL sequence consumers while keeping `ping`/`pong` and socket reads completely non-blocking.
   - **Extended Telemetry Schemas**: Added optional `frame_seq`, `decode_ms`, `inference_ms`, `queue_wait_ms`, `dropped_frames` to `LandmarkFrameResponse` and `model_complexity`, `binary_frames_supported` to `HealthResponse`.

### 1.2 Frontend Changes

1. **Binary Streaming & Adaptive Frame Scheduler ([src/hooks/useLandmarkStream.ts](file:///c:/Users/HP/Downloads/med04/med04/src/hooks/useLandmarkStream.ts))**
   - Replaced synchronous `canvas.toDataURL('image/jpeg', 0.85)` + Base64 JSON with asynchronous `canvas.toBlob(..., 'image/jpeg', 0.80)` packed into a 16-byte `MLF1` binary `ArrayBuffer` (`Uint32 frame_seq`, `Float64 client_timestamp_ms`, raw JPEG bytes).
   - Replaced the `100 ms` `setInterval` + skip-on-in-flight bottleneck (which collapsed throughput to 5 FPS whenever RTT > 100 ms) with an adaptive `setTimeout(..., 0)` + `MIN_CAPTURE_INTERVAL_MS = 20` scheduler triggered immediately upon server response, plus a `200 ms` stall watchdog.
   - Updated default capture width to `480` (`480x360` on 4:3 cameras, configurable via `VITE_LANDMARK_CAPTURE_WIDTH` or hook options) based on Phase 4 hand-quality and latency profiling.
   - Kept `<video>` preview (`useWebcam.ts`) completely independent of WebSocket inference.

2. **Types & Telemetry UI ([src/types/patient.ts](file:///c:/Users/HP/Downloads/med04/med04/src/types/patient.ts), [src/components/patient/LandmarkStatusPanel.tsx](file:///c:/Users/HP/Downloads/med04/med04/src/components/patient/LandmarkStatusPanel.tsx))**
   - Extended `LandmarkExtractionSnapshot` and `LandmarkStreamMetrics` with optional `frameSeq`, `decodeMs`, `inferenceMs`, `queueWaitMs`, `droppedFrames`, `transportMode`, and `captureResolution`.
   - Updated `LandmarkStatusPanel.tsx` footer telemetry to surface transport mode (`Binary JPEG`) and `Dropped` count when > 0 without altering existing layout or design system.

### 1.3 New Benchmark & Test Files

- [backend/benchmarks/run_benchmarks.py](file:///c:/Users/HP/Downloads/med04/med04/backend/benchmarks/run_benchmarks.py) + fixtures in [backend/benchmarks/fixtures/](file:///c:/Users/HP/Downloads/med04/med04/backend/benchmarks/fixtures)
- [backend/tests/test_streaming_optimization.py](file:///c:/Users/HP/Downloads/med04/med04/backend/tests/test_streaming_optimization.py)

---

## 2. Verification Summary

- **Backend `pytest -v`**: **33 passed** (`12.62s`), preserving all 24 existing tests and adding 9 tests covering binary `MLF1`/raw JPEG transport, error recovery, one-hand & two-hand visibility with smart fallback, disconnect/reconnect recovery, `_LatestFrameSlot` stale-frame dropping, non-blocking event-loop `ping` during slow inference, and live 100 FPS burst backlog prevention.
- **Frontend `npm run lint` & `npm run build`**: Passed (`eslint .`, `tsc -b`, `vite build` in `5.42s`).
- **ISL Recognition**: Not connected or claimed; all 33 pose, 468 face, and 21+21 hand landmarks plus ordered `frame_seq` and `client_timestamp_ms` are preserved for future ISL model integration.
