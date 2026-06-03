# VTRACK — High-Performance Web-Based Object Detection & Tracking Engine

A production-grade, asynchronous computer vision pipeline that performs real-time **multi-object detection** (YOLOv8) and **multi-object tracking** (SORT) streamed live to a dark-themed browser dashboard over WebSockets.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                         Browser (index.html)                    │
│   Canvas/IMG ←── WebSocket ←── base64 JPEG  Telemetry Panel    │
└─────────────────────────────────────────────────────────────────┘
                               ▲
                          FastAPI (main.py)
                          /ws  WebSocket endpoint
                               │
                          core_vision.py
                     ┌─────────────────────┐
                     │  OpenCV VideoCapture│
                     │  YOLOv8 Inference   │
                     │  SORT Tracker       │
                     │  Frame Annotator    │
                     └─────────────────────┘
```

---

## Project Structure

```
object-tracking-system/
│
├── README.md           # This file
├── main.py             # FastAPI server, WebSocket streaming, REST config endpoints
├── core_vision.py      # Vision pipeline: capture → detect → track → annotate
│
├── templates/
│   └── index.html      # Real-time dashboard UI (HTML5 + CSS3 + Vanilla JS)
│
└── models/
    ├── README.md        # Model download instructions
    └── yolov8n.pt       # Place weights here (see models/README.md)
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install fastapi uvicorn[standard] ultralytics opencv-python-headless numpy scipy
```

> **CUDA acceleration:** Install the CUDA build of PyTorch first, then ultralytics:
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
> pip install ultralytics
> ```

### 2. Download model weights

```bash
cd models
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt
cd ..
```

Weights are also auto-downloaded by ultralytics on first inference if missing.

### 3. Configure (optional)

All parameters are controlled via environment variables — no code changes needed:

| Variable         | Default        | Description                            |
|------------------|---------------|----------------------------------------|
| `DEVICE`         | `cpu`          | `cuda` or `cpu`                        |
| `CONF_THRESHOLD` | `0.40`         | Detection confidence threshold         |
| `IOU_THRESHOLD`  | `0.45`         | NMS IoU threshold                      |
| `MODEL_PATH`     | `models/yolov8n.pt` | Path to YOLO weights              |
| `INPUT_WIDTH`    | `640`          | Frame width for inference              |
| `INPUT_HEIGHT`   | `480`          | Frame height for inference             |
| `JPEG_QUALITY`   | `80`           | JPEG compression quality (1–100)       |

Example with GPU:
```bash
export DEVICE=cuda
export CONF_THRESHOLD=0.35
```

### 4. Launch

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Open your browser at **http://localhost:8000**, then click **▶ LAUNCH**.

---

## Pipeline Diagnostics

Every processed frame prints structured diagnostics to the terminal:

```
2025-01-15 12:34:56 [INFO] core_vision – Frame   142 | latency   18.3 ms | trackers  3 | FPS  28.7
2025-01-15 12:34:56 [INFO] core_vision – Frame   143 | latency   19.1 ms | trackers  3 | FPS  28.6
```

Fields:
- **Frame number** — sequential counter since stream start
- **Latency (ms)** — time spent in YOLO inference only
- **Trackers** — number of active SORT tracks in the current frame
- **FPS** — exponentially-smoothed processing rate

---

## REST API Endpoints

| Method | Path       | Description                               |
|--------|------------|-------------------------------------------|
| `GET`  | `/`        | Serve the dashboard HTML                  |
| `GET`  | `/status`  | Current pipeline state (JSON)             |
| `POST` | `/config`  | Update conf/IoU thresholds and source     |
| `POST` | `/pause`   | Toggle pause/resume                       |
| `WS`   | `/ws`      | WebSocket stream (JPEG frames + telemetry)|

### `/config` payload example

```json
{
  "conf_threshold": 0.45,
  "iou_threshold": 0.50,
  "source": null
}
```

Set `"source"` to `null` / `"0"` for webcam, or a file path string for video files.

---

## SORT Tracker Details

The built-in SORT implementation uses:
- **Kalman Filter** (via `cv2.KalmanFilter`) — state: `[x, y, s, r, vx, vy, vs, vr]`
- **Hungarian Algorithm** (via `scipy.optimize.linear_sum_assignment`, with a greedy fallback)
- **IoU-based association** between predictions and new detections
- **Configurable** `max_age` (15 frames) and `min_hits` (2) for track lifecycle

Each confirmed track is assigned a globally unique integer **Track ID** that persists across frames, handling occlusions and re-entry cleanly.

---

## Performance Tips

| Scenario                      | Recommendation                                |
|-------------------------------|-----------------------------------------------|
| Low-power CPU                 | Use `yolov8n.pt` + `INPUT_WIDTH=320`           |
| Balanced                      | `yolov8s.pt` + default 640×480                |
| High accuracy (GPU)           | `yolov8m.pt` or `yolov8l.pt` + `DEVICE=cuda` |
| Network streaming             | Lower `JPEG_QUALITY` to 60                    |
| Reduce false positives        | Raise `CONF_THRESHOLD` to 0.55+               |

---

## Fallback / Demo Mode

If YOLO weights are unavailable or `ultralytics` is not installed, `core_vision.py` automatically falls back to a **mock detector** that generates deterministic synthetic bounding boxes. The full WebSocket pipeline, SORT tracker, UI, and telemetry all remain fully functional — useful for testing the stack without a GPU or model file.

---

## License

MIT — see LICENSE for details.
