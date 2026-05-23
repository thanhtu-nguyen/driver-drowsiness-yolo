# ◈ DrowsGuard — Driver Drowsiness Detection System

<p align="center">
  <img src="runs/detect/drowsiness_yolo/results.png" alt="Training Results" width="700"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/YOLOv8-Ultralytics-blue?style=flat-square" />
  <img src="https://img.shields.io/badge/Streamlit-UI-FF4B4B?style=flat-square&logo=streamlit" />
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?style=flat-square&logo=fastapi" />
  <img src="https://img.shields.io/badge/Docker-Compose-2496ED?style=flat-square&logo=docker" />
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python" />
  <img src="https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey?style=flat-square" />
</p>

> **Real-time driver drowsiness monitoring powered by YOLOv8** — detects closed eyes and yawning from a webcam or video file, triggers configurable audio alarms, and surfaces a futuristic HUD dashboard for live telemetry.

---

## Table of Contents

- [Demo](#demo)
- [Features](#features)
- [Architecture](#architecture)
- [Model Performance](#model-performance)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
  - [Local Setup](#local-setup)
  - [Docker Compose](#docker-compose)
- [Usage](#usage)
  - [Streamlit App (GUI)](#streamlit-app-gui)
  - [CLI Script](#cli-script)
  - [REST API](#rest-api)
- [Configuration](#configuration)
- [Training](#training)
- [Dataset](#dataset)
- [Testing](#testing)
- [Roadmap](#roadmap)
- [License](#license)

---

## Demo

| Mode | Description |
|------|-------------|
| **Webcam Live** | Real-time feed with per-frame detection, FPS counter, and status badge |
| **Video Upload** | Batch-process any `.mp4 / .avi / .mov / .mkv` file with frame-level analytics |
| **API Backend** | Offload inference to a dedicated FastAPI service — useful for resource-constrained frontends |

---

## Features

- **YOLOv8 object detection** fine-tuned on a driver-facing camera dataset (3 classes: `open`, `close`, `yawn`)
- **Temporal alarm logic** — avoids false positives by requiring a sustained detection before alerting (configurable duration per event type)
- **Three alert levels**: `OK` → `WARNING` (yawning) → `DANGER` (eyes closed)
- **Audio alarm** with configurable cooldown to prevent alarm fatigue
- **HUD-themed Streamlit dashboard** with live FPS, detection count, and session statistics
- **FastAPI inference backend** — switchable at runtime; no restart required
- **Docker Compose** deployment for one-command production setup
- **Headless CLI mode** (`predict.py`) for embedded or server-side use

---

## Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                        Streamlit App                         │
│  ┌─────────────────────┐   ┌──────────────────────────────┐  │
│  │   Webcam Live Tab   │   │     Video Upload Tab         │  │
│  └────────┬────────────┘   └──────────────┬───────────────┘  │
│           │                               │                  │
│           ▼                               ▼                  │
│     predict_frame()  ◄────────────────────┘                  │
│       ┌───┴────────────────────────────────────────┐         │
│       │  Local Mode          │   API Backend Mode  │         │
│       │  YOLODrowsiness      │   POST /api/v1/     │         │
│       │  Detector            │   detect (FastAPI)  │         │
│       └──────────────────────┴─────────────────────┘         │
│                │                                             │
│         DrowsinessLogic  (temporal state machine)            │
│                │                                             │
│         AlarmManager  (wav playback + cooldown)              │
└──────────────────────────────────────────────────────────────┘
```

**Key modules:**

| Module | Responsibility |
|--------|---------------|
| `src/detector.py` | Wraps `ultralytics.YOLO`, returns typed `Detection` dataclasses and annotated frames |
| `src/drowsiness_logic.py` | Stateful timer logic — converts per-frame labels into `SAFE / WARNING / DANGER` with duration thresholds |
| `src/alarm.py` | Plays `.wav` alarm with a configurable cooldown so it doesn't fire on every frame |
| `src/config.py` | Central `DrowsinessConfig` dataclass — single source of truth for all thresholds |
| `backend/main.py` | FastAPI app exposing `POST /api/v1/detect` — accepts JPEG frames, returns structured JSON detections |
| `app.py` | Full Streamlit HUD — webcam & video tabs, sidebar controls, session stats |
| `predict.py` | Headless CLI entry point for direct webcam / video file inference |

---

## Model Performance

Trained for **50 epochs** on YOLOv8n with the Roboflow `drowsiness-driver` dataset.

| Metric | Value |
|--------|-------|
| **mAP@50** | **0.782** |
| **mAP@50-95** | **0.446** |
| **Precision** | 0.792 |
| **Recall** | 0.718 |

<details>
<summary>Training curves & confusion matrix</summary>

| Curves | Confusion Matrix |
|--------|-----------------|
| ![F1 Curve](runs/detect/drowsiness_yolo/BoxF1_curve.png) | ![Confusion Matrix](runs/detect/drowsiness_yolo/confusion_matrix_normalized.png) |
| ![PR Curve](runs/detect/drowsiness_yolo/BoxPR_curve.png) | |

</details>

The trained weights are saved to `runs/detect/drowsiness_yolo/weights/best.pt`.

---

## Project Structure

```
driver-drowsiness-yolo/
│
├── app.py                      # Streamlit HUD application
├── predict.py                  # Headless CLI inference
├── requirements.txt
├── docker-compose.yml
├── backend.Dockerfile
├── frontend.Dockerfile
│
├── src/
│   ├── config.py               # DrowsinessConfig dataclass
│   ├── detector.py             # YOLOv8 wrapper + frame annotation
│   ├── drowsiness_logic.py     # Temporal state machine
│   ├── alarm.py                # Audio alarm manager
│   └── __init__.py
│
├── backend/
│   ├── main.py                 # FastAPI inference server
│   └── logger.py
│
├── configs/
│   └── data.yaml               # Training data config
│
├── dataset/
│   ├── data.yaml
│   └── README.dataset.txt
│
├── assets/
│   └── alarm.wav
│
├── scripts/
│   └── make_alarm.py           # Utility to generate alarm sound
│
└── runs/detect/drowsiness_yolo/
    ├── weights/
    │   ├── best.pt             # Best checkpoint
    │   └── last.pt
    └── *.png                   # Training curves & val predictions
```

---

## Quick Start

### Prerequisites

- Python 3.10+
- A CUDA-capable GPU is recommended but not required (CPU inference works)
- Webcam (for live mode)

### Local Setup

```bash
# 1. Clone the repository
git clone https://github.com/your-username/driver-drowsiness-yolo.git
cd driver-drowsiness-yolo

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Docker Compose

Spin up the FastAPI backend and Streamlit frontend together:

```bash
docker-compose up --build
```

| Service | URL |
|---------|-----|
| Streamlit frontend | http://localhost:8501 |
| FastAPI backend | http://localhost:8000 |
| API docs (Swagger) | http://localhost:8000/docs |

---

## Usage

### Streamlit App (GUI)

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser.

**Sidebar controls:**

| Control | Description |
|---------|-------------|
| Inference Mode | Switch between `Local Model` and `API Backend` at runtime |
| API URL | Target URL when using API backend mode |
| Model path | Path to a `.pt` weights file |
| Confidence | YOLO detection confidence threshold (default 0.35) |
| Closed-eye alarm | Seconds of continuous eye closure before DANGER alert (default 2.0 s) |
| Yawn warning | Seconds of continuous yawning before WARNING alert (default 1.5 s) |
| Camera index | OpenCV camera index for webcam mode (default 0) |

### CLI Script

Run inference directly from the terminal on a webcam or video file:

```bash
# Webcam (default)
python predict.py

# Video file
python predict.py --source path/to/video.mp4

# Custom model and thresholds
python predict.py \
  --model runs/detect/drowsiness_yolo/weights/best.pt \
  --source 0 \
  --conf 0.4 \
  --closed-eye-seconds 1.5 \
  --yawn-seconds 1.0

# Keyboard shortcuts while running:
#   q  — quit
#   h  — toggle display window
```

### REST API

Start the backend:

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

**`POST /api/v1/detect`** — accepts a JPEG frame, returns a list of detections.

```bash
curl -X POST http://localhost:8000/api/v1/detect \
  -F "file=@frame.jpg"
```

```json
[
  {
    "label": "close",
    "confidence": 0.87,
    "box": { "x1": 210, "y1": 145, "x2": 310, "y2": 220 }
  }
]
```

Full interactive docs available at http://localhost:8000/docs.

---

## Configuration

All default thresholds live in `src/config.py`:

```python
@dataclass
class DrowsinessConfig:
    model_path: str = "runs/detect/drowsiness_yolo/weights/best.pt"
    conf_threshold: float = 0.35
    iou_threshold: float = 0.45
    imgsz: int = 640
    closed_eye_seconds: float = 2.0   # seconds before DANGER alert
    yawn_seconds: float = 1.5         # seconds before WARNING alert
    alarm_cooldown_seconds: float = 3.0
    closed_eye_classes: tuple = ("closed_eye", "closed-eyes", "close", "eyeclosed", "closed eye")
    yawn_classes: tuple = ("yawn", "yawning")
```

Override any value at runtime via the Streamlit sidebar or CLI arguments without editing source files.

---

## Training

Ensure your dataset is placed under `dataset/` following the structure in `dataset/data.yaml`, then run:

```bash
yolo detect train \
  data=dataset/data.yaml \
  model=yolov8n.pt \
  epochs=50 \
  imgsz=640 \
  batch=16 \
  device=0 \
  name=drowsiness_yolo
```

Or with the Ultralytics Python API:

```python
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
model.train(
    data="dataset/data.yaml",
    epochs=50,
    imgsz=640,
    batch=16,
    device=0,
    name="drowsiness_yolo",
)
```

Checkpoints and metrics are saved to `runs/detect/drowsiness_yolo/`.

---

## Dataset

The model was trained on the **[Drowsiness Driver dataset](https://universe.roboflow.com/ntutee-project/drowsiness-driver/dataset/1)** from Roboflow Universe.

| Property | Value |
|----------|-------|
| Source | Roboflow Universe — `ntutee-project/drowsiness-driver` |
| Version | 1 |
| License | CC BY 4.0 |
| Classes | `open` (eyes open), `close` (eyes closed), `yawn` |
| Splits | train / valid / test |

To download the dataset directly:

```python
from roboflow import Roboflow

rf = Roboflow(api_key="YOUR_API_KEY")
project = rf.workspace("ntutee-project").project("drowsiness-driver")
dataset = project.version(1).download("yolov8")
```

---

## Testing

```bash
pytest
```

Test configuration is in `pytest.ini`.

---

## Roadmap

- [ ] Add PERCLOS (Percentage of Eye Closure) metric for more robust drowsiness scoring
- [ ] Export model to ONNX / TensorRT for faster inference on edge devices
- [ ] Mobile-friendly Streamlit layout
- [ ] Multi-driver support (track multiple bounding boxes independently)
- [ ] Logging dashboard with per-session drowsiness timeline export

---

## License

Dataset: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) — Roboflow Universe / ntutee-project.

Code in this repository is released under the [MIT License](LICENSE).

---

<p align="center">
  <sub>DROWSGUARD · REAL-TIME DRIVER MONITORING · YOLO-BASED DETECTION</sub>
</p>
