# MED-04 Stage 5: MediaPipe Landmark Extraction Backend

FastAPI + WebSocket service that receives live webcam frames from the MED-04 React frontend and extracts real-time **hand, pose, and facial landmarks** using **MediaPipe Holistic**.

> **Scope notice:** This backend performs landmark extraction only. It does not generate ISL gloss predictions or clinical English translations.

## Prerequisites (Windows)

- **Python 3.11 or 3.12** (64-bit).  
  *Note: Prebuilt MediaPipe wheels on PyPI (`mediapipe==0.10.21`) support Python 3.9–3.12 and do not support Python 3.13.*

## Setup & Run Commands (Windows PowerShell)

```powershell
# 1. Navigate to the backend directory
cd c:\Users\sanjo\Downloads\med04\backend

# 2. Create a local virtual environment with Python 3.12
py -3.12 -m venv .venv

# 3. Upgrade pip inside the virtual environment
.\.venv\Scripts\python.exe -m pip install --upgrade pip

# 4. Install pinned dependencies
.\.venv\Scripts\pip.exe install -r requirements.txt

# 5. (Optional) Copy environment configuration
Copy-Item .env.example .env

# 6. Start the FastAPI server
.\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000 --reload
```

## Endpoints

- **`GET /health`**: Verifies FastAPI health and MediaPipe Holistic readiness.
- **`WS /ws/landmarks`**: Accepts JSON `{ "type": "frame", "frame_id": "...", "client_timestamp_ms": 1700000000000, "image": "data:image/jpeg;base64,..." }` and returns timestamped `pose` (33), `face` (468), `left_hand` (21), and `right_hand` (21) coordinates plus `processing_ms`.

## Verify Imports & Health Test

```powershell
.\.venv\Scripts\python.exe -c "import fastapi, mediapipe, cv2; print('Imports OK:', mediapipe.__version__)"
.\.venv\Scripts\pytest.exe -q
```
