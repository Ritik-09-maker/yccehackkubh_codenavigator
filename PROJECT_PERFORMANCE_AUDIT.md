# MED-04 Project Performance Audit & Optimization Proposal

## 1. Environment & Scope Audited

- **Host CPU**: 13th Gen Intel(R) Core(TM) i5-13420H (8 cores, 12 logical processors, 2100 MHz base clock), CPU-only execution.
- **Backend Runtime**: Python 3.12.5, FastAPI `0.168.3`, Uvicorn `0.58.0`, WebSockets `17.4`, MediaPipe `0.10.21`, OpenCV `4.11.0`, NumPy `1.26.4`.
- **Frontend Runtime**: React `19.3.1`, TypeScript `6.0.3`, Vite `6.4.6`.
- **Baseline Test Health**:
  - Backend: `pytest -v` → **24 passed** (`22.13s`).
  - Frontend: `npm run lint` and `npm run build` → **passed** (`11.52s`).
- **Audited Source Files**:
  - Backend: [main.py](file:///c:/Users/HP/Downloads/med04/med04/backend/app/main.py), [landmark_extractor.py](file:///c:/Users/HP/Downloads/med04/med04/backend/app/landmark_extractor.py), [config.py](file:///c:/Users/HP/Downloads/med04/med04/backend/app/config.py), [schemas.py](file:///c:/Users/HP/Downloads/med04/med04/backend/app/schemas.py)
  - Frontend: [useLandmarkStream.ts](file:///c:/Users/HP/Downloads/med04/med04/src/hooks/useLandmarkStream.ts), [useWebcam.ts](file:///c:/Users/HP/Downloads/med04/med04/src/hooks/useWebcam.ts), [PatientCameraPreview.tsx](file:///c:/Users/HP/Downloads/med04/med04/src/components/patient/PatientCameraPreview.tsx), [LandmarkStatusPanel.tsx](file:///c:/Users/HP/Downloads/med04/med04/src/components/patient/LandmarkStatusPanel.tsx), [PatientDashboardPage.tsx](file:///c:/Users/HP/Downloads/med04/med04/src/pages/PatientDashboardPage.tsx), [patient.ts](file:///c:/Users/HP/Downloads/med04/med04/src/types/patient.ts)

> **Honesty Note on ISL Recognition**: The current application extracts MediaPipe Holistic pose (33), face (468), and hand (21+21) landmarks only. No ISL translation/recognition model is connected in this codebase, and this optimization preserves all landmark outputs needed for downstream ISL inference without claiming recognition.

---

## 2. Phase 1 Audit Findings

### 2.1 Existing WebSocket Frame Transmission Format
- **Client → Server** ([useLandmarkStream.ts](file:///c:/Users/HP/Downloads/med04/med04/src/hooks/useLandmarkStream.ts#L343-L369)):
  - Captures video frames onto an HTML `<canvas>` scaled to `TARGET_CAPTURE_WIDTH = 640` (yielding `640x480` on 4:3 cameras or `640x360` on 16:9 cameras).
  - Encodes via synchronous `canvas.toDataURL('image/jpeg', 0.85)`, wraps the Base64 DataURL string inside a JSON text envelope (`{"type":"frame","frame_id":"f-N","client_timestamp_ms":...,"image":"data:image/jpeg;base64,..."}`), and transmits over a text WebSocket frame.
  - Measured payload sizes at `640x480` (Q=85): **42,565 bytes** (two-hand frame) to **49,846 bytes** (one-hand frame), vs **31,872 bytes** raw JPEG (a ~33% Base64 size penalty plus JSON quoting and synchronous JS DataURL encoding).
- **Server → Client** ([main.py](file:///c:/Users/HP/Downloads/med04/med04/backend/app/main.py#L151-L166)):
  - Returns JSON text containing all 33 pose, 468 face, 21 left-hand, and 21 right-hand landmarks (~**33,981–35,316 bytes** per response).

### 2.2 Client Capture Loop & 5 FPS Collapse Mechanism
- `useLandmarkStream.ts` polls on a fixed `setInterval(..., 100)` (`FRAME_INTERVAL_MS = 100`, hard-capping capture at 10 FPS) gated by `inFlightSinceRef` (`MAX_IN_FLIGHT_MS = 2000`).
- Whenever round-trip latency exceeds `100 ms` (e.g., `~122–150 ms`), the next 100 ms interval tick fires while the previous request is still in flight and is **skipped**, forcing the client to wait until the next 100 ms boundary (`200 ms` period) and collapsing effective throughput to **~5 FPS**.
- Camera preview rendering itself (`useWebcam.ts`) attaches `MediaStream` directly to `<video>.srcObject`, so browser preview is already independent of AI inference, though `canvas.toDataURL` runs synchronously on the UI thread.

### 2.3 MediaPipe Initialization & Processing Bottlenecks
1. **Unconditional Full-Frame `Hands` Fallback (`+61.94 ms` on one-hand / idle frames)** ([landmark_extractor.py](file:///c:/Users/HP/Downloads/med04/med04/backend/app/landmark_extractor.py#L348-L350)):
   - `enable_hands_fallback=True` constructs a second `mp.solutions.hands.Hands(model_complexity=1, max_num_hands=2)` instance alongside `Holistic(model_complexity=1)`.
   - On **every frame** where `not left_hand_points or not right_hand_points`—which includes all one-handed signs, resting arms, and empty frames—the backend runs a second full-frame `Hands.process(rgb_frame)` pass even when the missing hand's pose wrist (`pose[15]` or `pose[16]`) is **outside the camera frame** (e.g., measured `left_wrist.y = 1.244`, `wrist_in_frame = False` on the one-hand test image).
   - This nearly doubles per-frame inference from **91.27 ms** to **153.21 ms** (`+61.94 ms` mean, `+77.74 ms` P95) and adds `+19.67 ms` even on blank frames.
2. **Pose `model_complexity=1` vs `0`** ([landmark_extractor.py](file:///c:/Users/HP/Downloads/med04/med04/backend/app/landmark_extractor.py#L262)):
   - `Holistic` currently defaults to `model_complexity=1` (~`88.29–91.27 ms` mean, `113.10–115.00 ms` P95 at `640x480`).
   - Profiling `model_complexity=0` reduces `Holistic` inference to **49.89–59.39 ms** mean while preserving all 33 pose, 468 face, and 21+21 hand landmarks with `< 0.00004` normalized L2 drift on hands and `< 0.00002` on face.
3. **Per-Connection Initialization & Cold First-Frame Warmup** ([main.py](file:///c:/Users/HP/Downloads/med04/med04/backend/app/main.py#L59)):
   - Every WebSocket connection instantiates `MediaPipeHolisticSession()` inline inside the websocket handler (`57–86 ms` construction plus **`236.42 ms`** first-connect handshake and **`378.93 ms`** cold first-frame TFLite XNNPACK delegate warmup).
4. **Per-Landmark Pydantic Serialization & GC Spikes**:
   - `_serialize_landmarks()` builds up to 543 `LandmarkPoint` Pydantic models per frame; `main.py` then constructs `LandmarkFrameResponse` and calls `.model_dump()` synchronously on the FastAPI event loop before `websocket.send_json()`.
   - Measured serialization + JSON encoding time: **4.72–6.60 ms mean**, with GC tail spikes reaching **66.06 ms**.

### 2.4 Event-Loop Blocking & Queue Buildup Risks
- `main.py` uses a single sequential `while True` coroutine: `receive_text()` → `await asyncio.to_thread(...)` → `send_json(...)`.
- **Event-loop blocking**: `json.loads()` on ~50 KB Base64 strings, `LandmarkFrameResponse.model_dump()`, and `json.dumps()` (~35 KB) all execute directly on the asyncio event loop thread.
- **No bounded latest-frame queue**: While `asyncio.to_thread` runs inference, incoming frames are not drained by a reader coroutine; any unpaced/bursting sender causes frames to queue in the ASGI/TCP receive buffer and get processed stale.
- **No dedicated serialized MediaPipe worker**: `asyncio.to_thread` dispatches to the shared default executor rather than a dedicated single-thread session worker, whereas stateful `Holistic(static_image_mode=False)` graphs require strictly serialized, monotonic frame processing.

---

## 3. Recorded Pre-Optimization Baseline (Measured on CPU)

### 3.1 Live WebSocket Baseline (`640x480`, JPEG Q=85 Base64 JSON, `model_complexity=1`, `enable_hands_fallback=True`)

| Scenario | Client Mode | FPS | RTT Mean (ms) | RTT P50 (ms) | RTT P95 (ms) | Server Proc Mean (ms) | WS + Ser Overhead Mean (ms) | Server CPU (1-Core % / Sys %) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Two hands | `interval_100ms` (replicates frontend) | 6.38 – 10.03 | 100.70 | 102.93 | 120.51 | 90.78 | 9.92 | 96.8% / 8.1% |
| One hand | `interval_100ms` (replicates frontend) | 4.91 – 5.63 | 149.81 – 154.85 | 147.90 – 151.06 | 178.29 – 187.44 | 140.34 – 143.10 | 9.47 – 11.75 | 80.2% / 6.7% |
| Two hands | `continuous` (back-to-back) | 10.44 – 16.42 | 95.50 | 93.33 | 125.02 | 86.05 | 9.45 | 156.8% / 13.1% |
| One hand | `continuous` (back-to-back) | 8.70 – 11.89 | 114.69 | 107.04 | 160.77 | 107.38 | 7.31 | 132.1% / 11.0% |

*(Note: mixed one-hand/two-hand interactive signing under `interval_100ms` averages ~125 ms RTT and ~5–6 FPS, directly explaining the reported ~122 ms / 5 FPS baseline.)*

### 3.2 Stage-by-Stage CPU Timing Baseline (`640x480`, 30 steady-state frames after 5 warmup frames)

| Stage | Two Hands (`c=1, fb=True`) Mean / P50 / P95 | One Hand (`c=1, fb=True`) Mean / P50 / P95 |
| :--- | :---: | :---: |
| Base64 + JPEG Decode (`decode_base64_image`) | 2.08 / 2.02 / 2.92 ms | 2.24 / 2.35 / 2.81 ms |
| BGR → RGB (`cv2.cvtColor`) | 0.23 / 0.20 / 0.35 ms | 0.23 / 0.24 / 0.29 ms |
| MediaPipe Holistic (`model_complexity=1`) | 88.29 / 85.66 / 115.00 ms | 91.27 / 88.26 / 113.10 ms |
| MediaPipe Hands Fallback (`model_complexity=1`) | 0.00 / 0.00 / 0.00 ms | **61.94 / 61.92 / 77.74 ms** |
| Pydantic + JSON Serialize | 6.60 / 4.50 / 7.36 ms (max 66.06 ms) | 4.72 / 4.98 / 6.03 ms |
| **Total Pipeline** | **97.43 / 96.05 / 134.38 ms** | **160.55 / 157.59 / 191.72 ms** |

---

## 4. Proposed Optimizations

1. **MediaPipe Configuration (`backend/app/config.py`, `backend/app/landmark_extractor.py`)**:
   - Default `model_complexity=0` (configurable via `MEDIAPIPE_MODEL_COMPLEXITY` / constructor) while keeping `static_image_mode=False`, `enable_segmentation=False`, and `refine_face_landmarks=False`.
   - Use `model_complexity=0` for `Hands` fallback and add **wrist-gated smart fallback**: run fallback only when a missing hand's pose wrist is actually in-frame (`0.02 <= x <= 0.98` and `0.02 <= y <= 0.98`) or throttled periodically when no person is detected (`pose == []`). Keep an option to force unconditional fallback for compatibility if desired, while ensuring all existing unit/mock tests continue to pass.
   - Pre-warm a spare `MediaPipeHolisticSession` pool at FastAPI `lifespan` startup (including a single warmup frame) so client connections avoid cold TFLite XNNPACK startup latency while maintaining strict per-session tracking isolation.

2. **Binary WebSocket Protocol & Hot-Path Serialization (`backend/app/main.py`, `backend/app/landmark_extractor.py`)**:
   - Accept **binary WebSocket frames** carrying raw JPEG bytes (both pure JPEG `0xFF 0xD8` and compact 16-byte `MLF1` header `[magic(4) + uint32 frame_seq + float64 client_timestamp_ms + jpeg_bytes]`), removing Base64 encoding/decoding and JSON frame wrapping overhead (`2.2 ms → ~0.4–0.6 ms` decode, `-33%` transport inflation).
   - Retain full backward compatibility for JSON text `{"type":"frame", ...}` and `{"type":"ping", ...}` messages.
   - Build response dicts directly in the worker thread and pre-serialize compact JSON (`separators=(",", ":")`) off the FastAPI event loop, eliminating 543 per-frame Pydantic object allocations and reducing payload size by ~38% (`35.3 KB → 21.8 KB`) and GC tail spikes (`66 ms → ~3 ms`).

3. **Decoupled Reader + Bounded Latest-Frame Queue + Serialized Worker (`backend/app/main.py`)**:
   - Separate WebSocket frame reception (`reader_task`) from inference (`worker_task`) using a bounded `maxsize=1` overwrite-latest slot (`LatestFrameSlot`).
   - Respond to `ping` immediately on the event loop without waiting behind inference.
   - Run inference on a dedicated single-thread `ThreadPoolExecutor(max_workers=1)` per connection so stateful `Holistic(static_image_mode=False)` never experiences concurrent access while leaving the FastAPI event loop completely unblocked.
   - Preserve monotonic `frame_seq`, `client_timestamp_ms`, `server_timestamp_ms`, `queue_wait_ms`, and `dropped_frames` telemetry so downstream temporal ISL pipelines can track ordered samples accurately.

4. **Frontend Capture & Binary Streaming (`src/hooks/useLandmarkStream.ts`, `src/types/patient.ts`)**:
   - Switch capture encoding from synchronous `canvas.toDataURL('image/jpeg', 0.85)` to async `canvas.toBlob(..., 'image/jpeg', quality)` + `MLF1` binary `ArrayBuffer` framing (with automatic JSON fallback option if ever needed).
   - Replace the rigid `100 ms` `setInterval` + skip-on-in-flight bottleneck with an adaptive `requestAnimationFrame` / immediate-next-frame scheduler (keeping local `<video>` preview independent of inference, preventing backlog while unlocking full server-paced FPS up to `~18–25+ FPS` instead of 5 FPS).
   - Use Phase 4 resolution benchmarking (`640x480` vs `480x360` vs `320x240` under motion/compression/zoom) to choose the optimal default capture resolution without degrading hand landmark accuracy.
