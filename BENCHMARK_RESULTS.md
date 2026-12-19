# MED-04 CPU Benchmark Results

All measurements below were recorded on the target CPU-only host without Docker or GPU acceleration:
- **CPU**: 13th Gen Intel(R) Core(TM) i5-13420H (8 cores, 12 logical processors, 2100 MHz)
- **Runtime**: Windows 11, Python `3.12.5`, FastAPI `0.168.3`, Uvicorn `0.58.0`, MediaPipe `0.10.21`, OpenCV `4.11.0`, NumPy `1.26.4`
- **Fixtures**: Real photorealistic 4:3 webcam frames in [backend/benchmarks/fixtures/](file:///c:/Users/HP/Downloads/med04/med04/backend/benchmarks/fixtures) (`two_hands_640x480.jpg`, `one_hand_640x480.jpg`) + blank frame (`no_landmarks_detected`).

> **Scope honesty**: Metrics below measure **MediaPipe Holistic landmark extraction & WebSocket streaming** latency/quality. No ISL sign recognition model is connected in this codebase.

---

## 1. End-to-End Live WebSocket Comparison (Before vs. After)

| Scenario | Configuration | Transport | Resolution | FPS | RTT Mean (ms) | RTT P50 (ms) | RTT P95 (ms) | Server Proc Mean (ms) | WS + Ser Overhead (ms) | CPU (1-Core % / Sys %) |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Two Hands (Before)** | `interval_100ms`, `c=1`, uncond FB | Base64 JSON | `640x480` (Q=85) | 6.38 | 100.70 | 102.93 | 120.51 | 90.78 | 9.92 | 96.8% / 8.1% |
| **One Hand (Before)** | `interval_100ms`, `c=1`, uncond FB | Base64 JSON | `640x480` (Q=85) | 4.91 – 5.05 | 149.81 – 154.85 | 147.90 – 151.06 | 178.29 – 187.44 | 140.34 – 143.10 | 9.47 – 11.75 | 80.2% / 6.7% |
| **Two Hands (After, 480x360)** | Adaptive 1-in-flight, `c=0`, smart FB | Binary `MLF1` JPEG | `480x360` (Q=80) | **20.76** | **48.17** | **46.45** | **62.03** | **44.05** | **4.12** | 160.9% / 13.4% |
| **One Hand (After, 480x360)** | Adaptive 1-in-flight, `c=0`, smart FB | Binary `MLF1` JPEG | `480x360` (Q=80) | **20.35** | **49.14** | **46.98** | **67.97** | **44.89** | **4.25** | 169.8% / 14.1% |
| **Blank / Empty (After, 480x360)** | Adaptive 1-in-flight, `c=0`, smart FB | Binary `MLF1` JPEG | `480x360` (Q=80) | **30.89** | **32.37** | **31.48** | **50.88** | **31.25** | **1.11** | 102.6% / 8.5% |
| **Two Hands (After, 640x480)** | Adaptive 1-in-flight, `c=0`, smart FB | Binary `MLF1` JPEG | `640x480` (Q=80) | **19.32** | **51.75** | **51.32** | **65.93** | **46.93** | **4.82** | 155.8% / 13.0% |
| **One Hand (After, 640x480)** | Adaptive 1-in-flight, `c=0`, smart FB | Binary `MLF1` JPEG | `640x480` (Q=80) | **18.91** | **52.88** | **49.42** | **74.80** | **47.60** | **5.28** | 158.9% / 13.2% |
| **30 FPS Burst Stress (After)** | Unpaced 30 FPS burst (`60` sent, `4` dropped) | Binary `MLF1` JPEG | `480x360` (Q=80) | **25.88** | **49.86** | **45.87** | **77.31** | **35.94** | **13.93** *(incl. 9.61 ms slot wait)* | 169.7% / 14.1% |

### Headline Gains
- **One-hand throughput**: **4.91–5.05 FPS → 20.35 FPS** (**~4.0–4.1× faster**) and RTT **149.8–154.9 ms → 49.14 ms** (**67–68% latency reduction**).
- **Two-hand throughput**: **6.38 FPS → 20.76 FPS** (**3.25× faster**) and RTT **100.70 ms → 48.17 ms** (**52% latency reduction**).
- **Cold WebSocket connect-to-ready**: **236.42 ms → 14.19–51.78 ms** via startup session pre-warming.
- **No stale-frame backlog**: Under an unpaced 30 FPS burst (60 frames), the `LatestFrameSlot` dropped 4 superseded frames (`monotonic_seq = true`), keeping mean RTT at **49.86 ms** (`P50 = 45.87 ms`) instead of accumulating queue latency.

---

## 2. Phase 5 Stage-by-Stage Timing Breakdown (`latest_results.json`)

| Live WS Scenario | Decode Mean / P95 (ms) | Inference Mean / P95 (ms) | Queue Wait Mean / P95 (ms) | WS Transfer Mean / P95 (ms) | Total Server Proc Mean (ms) |
| :--- | :---: | :---: | :---: | :---: | ---: |
| `opt_binary_480x360_two` | 0.67 / 1.07 | 43.24 / 56.57 | 0.02 / 0.04 | 4.12 / 5.94 | 44.05 |
| `opt_binary_480x360_one` | 0.69 / 1.28 | 44.06 / 60.40 | 0.02 / 0.05 | 4.25 / 6.39 | 44.89 |
| `opt_binary_480x360_blank` | 0.51 / 0.90 | 30.61 / 48.69 | 0.02 / 0.03 | 1.11 / 1.47 | 31.25 |
| `opt_binary_640x480_two` | 1.08 / 2.16 | 45.65 / 58.98 | 0.03 / 0.06 | 4.82 / 6.83 | 46.93 |
| `opt_binary_640x480_one` | 1.10 / 2.39 | 46.31 / 64.85 | 0.03 / 0.07 | 5.28 / 8.50 | 47.60 |
| `legacy_base64_640x480_two` *(on opt server)* | 1.13 / 1.97 | 42.81 / 60.62 | 0.02 / 0.05 | 5.08 / 6.91 | 44.16 |
| `burst_30fps_binary_480x360_two` | 0.57 / 0.89 | 35.24 / 53.46 | 9.61 / 31.72 | 13.93 / 36.34 | 35.94 |

And from direct stage profiling (`phase2_mediapipe`):
- **BGR → RGB (`cv2.cvtColor`)**: **0.11–0.12 ms** at `480x360` (vs `0.17–0.23 ms` at `640x480`).
- **JSON Response Serialization**: **0.54–0.65 ms** mean, `<= 1.34 ms` max (down from **4.72–6.60 ms** mean and **66.06 ms** GC tail spikes using Pydantic `model_dump()`).
- **Client → Server Frame Payload**: **16,636–17,514 B** (`480x360` binary JPEG Q=80) vs **42,565–51,499 B** (`640x480` Base64 DataURL) = **~61–66% bandwidth reduction**.

---

## 3. Phase 2 MediaPipe Configuration Ablation (`640x480`, 30 steady-state frames)

| Configuration | Scene | Inference Mean / P95 (ms) | Total Pipeline Mean (ms) | Detected Counts `[pose, face, lh, rh]` | Fallback Triggered | Mean L2 Drift vs `c=1` `[pose, face, lh, rh]` |
| :--- | :---: | :---: | ---: | :---: | ---: | :---: |
| `c=1, refine=False, uncond FB` (baseline) | Two hands | 51.20 / 66.03 *(88.29 in pre-opt run)* | 53.22 *(97.43 pre-opt)* | `[33, 468, 21, 21]` | 0 / 30 | Reference |
| `c=1, refine=False, uncond FB` (baseline) | One hand | **93.85 / 108.64** *(153.21 pre-opt)* | **96.04** *(160.55 pre-opt)* | `[33, 468, 0, 21]` | **30 / 30** | Reference |
| `c=0, refine=False, smart FB` (selected) | Two hands | **40.50 / 46.58** | **42.48** | `[33, 468, 21, 21]` | 0 / 30 | `[0.031, 0.00023, 0.00039, 0.00040]` |
| `c=0, refine=False, smart FB` (selected) | One hand | **41.68 / 49.88** | **43.62** | `[33, 468, 0, 21]` | **0 / 30** | `[0.02268, 0.00024, —, 0.00035]` |
| `c=0, refine=False, uncond FB` | One hand | 75.26 / 94.98 | 77.37 | `[33, 468, 0, 21]` | 30 / 30 | `[0.02268, 0.00024, —, 0.00035]` |
| `c=0, refine=True, smart FB` | Two hands | 43.08 / 52.37 | 45.02 | `[33, 478, 21, 21]` | 0 / 30 | `[0.031, N/A (478), 0.00039, 0.00040]` |

**Key Takeaways**:
- **`model_complexity=0` (Pose Lite)** keeps hand/face landmark L2 drift below **0.0004** (~0.2 px) and preserves all `33` pose, `468` face, and `21+21` hand landmarks while cutting Holistic latency.
- **Smart wrist-gated `Hands` fallback** (`smart_hands_fallback=True`, `hands_fallback_model_complexity=0`) avoids running full-frame `Hands` when the missing wrist is outside the camera frame (`wrist_in_frame=False`), eliminating `+33.6 ms` to `+61.9 ms` of wasted inference on one-handed signs while still recovering occluded/missed hands whenever a wrist IS in frame.
- **`refine_face_landmarks=False`** preserves the expected `468`-landmark face mesh and avoids unnecessary latency/payload inflation (`478` landmarks).

---

## 4. Phase 4 Resolution Benchmark (`c=0`, binary JPEG Q=80, smart fallback)

| Resolution | Scene | JPEG Bytes | Decode Mean (ms) | BGR→RGB Mean (ms) | Inference Mean / P95 (ms) | Total Mean (ms) | Counts `[pose, face, lh, rh]` | Hand Drift vs `640x480 c=1` `[lh, rh]` |
| :---: | :---: | ---: | ---: | ---: | :---: | ---: | :---: | :---: |
| **`640x480`** | Two hands | 27,281 B | 1.05 | 0.17 | 44.38 / 61.07 | 46.41 | `[33, 468, 21, 21]` | `[0.00039, 0.00040]` |
| **`640x480`** | One hand | 31,286 B | 1.03 | 0.17 | 44.00 / 57.96 | 45.94 | `[33, 468, 0, 21]` | `[—, 0.00035]` |
| **`480x360` (selected)** | Two hands | **16,636 B** | **0.60** | **0.11** | **41.87 / 57.16** | **43.29** | `[33, 468, 21, 21]` | `[0.00090, 0.00120]` |
| **`480x360` (selected)** | One hand | **17,514 B** | **0.59** | **0.12** | **37.36 / 45.06** | **38.68** | `[33, 468, 0, 21]` | `[—, 0.00101]` |
| **`320x240`** | Two hands | 9,457 B | 0.40 | 0.04 | 47.23 / 64.87 | 48.48 | `[33, 468, 21, 21]` | `[0.00255, 0.00279]` |
| **`320x240`** | One hand | 9,614 B | 0.39 | 0.05 | 43.15 / 52.71 | 44.32 | `[33, 468, 0, 21]` | `[—, 0.00263]` |

**Resolution Selection Decision**: **`480x360`** (configurable via `VITE_LANDMARK_CAPTURE_WIDTH=480`) was selected over `640x480` and `320x240` because:
1. Compared to `640x480`, `480x360` reduces JPEG payload size by **~39–44%**, decode time by **~43%**, and achieves slightly faster total pipeline time while keeping hand landmark drift at **`~0.001`** (< 0.5 px) and preserving `21/21` hand detection even on zoomed-out (`0.35x` blurred and `0.20x`) tests.
2. `320x240` was **rejected** because MediaPipe Holistic internally resizes crops to fixed neural input sizes (`256x256` pose, `224x224` hands), so `320x240` offered **no inference speedup** (`47.23 ms` vs `41.87 ms` at `480x360`) while increasing hand landmark error ~2.5–3× (`0.0026–0.0028`).

---

## 5. Exact Commands to Reproduce Benchmarks & Tests

```powershell
# 1. Navigate to backend directory
cd c:\Users\HP\Downloads\med04\med04\backend

# 2. Run the full reproducible CPU, MediaPipe, resolution, and WebSocket benchmark suite
.\.venv\Scripts\python.exe benchmarks\run_benchmarks.py --json-out benchmarks\latest_results.json

# 3. Run all backend unit, optimization, concurrency, and WebSocket tests
.\.venv\Scripts\python.exe -m pytest -v

# 4. Run frontend lint and production TypeScript/Vite build
cd c:\Users\HP\Downloads\med04\med04
npm run lint
npm run build
```
