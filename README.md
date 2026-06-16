# 👁️ Computer Vision Object Detector

> **An enterprise-grade, real-time object detection system integrating YOLOv8, OpenCV, and a secondary TensorFlow MLP re-scoring model, deployed with a high-performance FastAPI backend and a responsive cyberpunk-themed web dashboard.**

---

## 🚀 Key Benefits & Features

### ⚡ 1. Optimized Low-Latency Pipeline (Lag-Free)
* **Vectorized Batch Inference**: Refactored to process all candidate bounding boxes in a single TensorFlow forward pass rather than a sequential loop.
* **Direct Tensor Execution**: Bypasses the overhead of Keras `.predict()` in favor of direct tensor function calls, reducing inference latency on CPU from **238ms to just 80ms** (achieving **12+ FPS** on standard CPU hardware).
* **Bypass logic**: Automatically disables TensorFlow execution entirely when the re-scorer blend weight is set to 0% to save extra CPU cycles.

### 🎯 2. Dual-Model Confidence Re-Scoring
* Combines **YOLOv8** (spatial pixel detection) with a custom **TensorFlow MLP** (multi-layer perceptron).
* The MLP re-scorer takes the raw confidence, relative bounding box area, and aspect ratio to re-verify detections (e.g., catching false positives from unusual bounding box shapes).

### ⚙️ 3. Dynamic OpenCV Pre-processing
* Provides a toggleable **OpenCV Pre-processing card** (Gaussian Blur + CLAHE contrast stretching) to enhance camera frames under low-light or noisy conditions.
* *Note: Keeping it disabled yields optimal speed and natural colors for YOLOv8.*

### 🚨 4. Active Security Monitor & Synthesizer
* Includes an active background watch dog that monitors the feed for target objects (e.g., `person`, `laptop`, `cell phone`).
* Triggers a flashing **visual red alarm HUD** and synthesizes a high-pitched **audible warning beep** directly in the browser using the Web Audio API (no external sound files required).

### 📈 5. Live Analytics & Local Snapshots
* Real-time session analytics tracking **Estimated FPS** and **Total Detections**.
* Dynamic category distribution bar charts indicating current object frequencies in the frame.
* **Persistent Snapshots Gallery**: Capture annotated frames locally. Snapshots are stored in `localStorage` and can be downloaded or deleted anytime.

---

## 🛠️ Technology Stack

| Layer | Library | Role |
|-------|---------|------|
| **Detection** | **YOLOv8** (ultralytics) | Primary object localization and categorization |
| **Vision** | **OpenCV** | Frame decoding/encoding, overlay drawing, optional CLAHE/Blur |
| **Refinement** | **TensorFlow / Keras** | Vectorized confidence re-scoring MLP |
| **Backend** | **FastAPI** | High-performance REST endpoints + WebSocket stream |
| **Server** | **Uvicorn** | ASGI server backend |
| **Config** | **python-dotenv** | Environment isolation and security |
| **Frontend** | **Vanilla HTML / CSS / JS** | Cyberpunk-themed glassmorphic web dashboard |

---

## 📂 Project Structure

```
cv-object-detector/
├── app/
│   ├── __init__.py
│   ├── main.py          ← FastAPI server, WebSocket handlers & REST endpoints
│   └── detector.py      ← YOLOv8 + TensorFlow Re-scoring + OpenCV pipeline
├── static/
│   ├── css/style.css    ← Responsive cyberpunk visual styling & keyframes
│   ├── js/app.js        ← Media devices handler, WebSockets connection & Web Audio
│   └── placeholder.svg  ← Dashboard image fallback
├── templates/
│   └── index.html       ← Main dashboard markup
├── test_images/         ← Pre-packaged high-quality test images
│   ├── workspace_test.png
│   ├── street_test.png
│   └── living_room_test.png
├── .env                 ← Local environment config variables (ignored by git)
├── .gitignore           ← Excludes .env, virtualenvs, and temp files from git tracking
├── requirements.txt     ← Core package dependencies list
├── Dockerfile           ← Exposes port 7860 (Hugging Face / Docker setup)
└── README.md            ← Professional documentation
```

---

## 💻 Quick Start

### 1 — Clone the project
```bash
git clone https://github.com/YOUR_USERNAME/cv-object-detector.git
cd cv-object-detector
```

### 2 — Create and activate virtual environment
```bash
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# Windows (Command Prompt)
.\.venv\Scripts\activate.bat
```

### 3 — Install dependencies
```bash
pip install -r requirements.txt
```

### 4 — Configure your environment
Create a `.env` file in the root directory:
```ini
# Server Config
HOST=0.0.0.0
PORT=8000
RELOAD=True

# Model Config
YOLO_WEIGHTS=yolov8n.pt
CONF_THRESH=0.40
TF_BLEND=0.0
```

### 5 — Run the server
```bash
python -m app.main
```
Server starts at **http://localhost:8000**

---

## 📡 API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Web UI Dashboard |
| `GET` | `/health` | System status, device specs, and model metadata |
| `GET` | `/detect/classes` | Retrieve list of all 80 detectable COCO classes |
| `POST` | `/detect/image` | Upload image → returns annotated base64 frame + JSON predictions |
| `WS` | `/ws/stream` | Real-time WebSocket connection for live camera streams |
| `GET` | `/docs` | Interactive Swagger UI API Playground |

---

## 🏗️ Architectural Flow

```
Webcam / Image Upload
       │
       ▼
  OpenCV preprocessing (optional: Blur + CLAHE)
       │
       ▼
  YOLOv8 Object Detection (calculates bboxes + categories)
       │
       ▼
  TensorFlow MLP Re-Scoring (batch calculates shape constraints)
       │
       ▼
  OpenCV drawing (labels, boxes, HUD overlay)
       │
       ▼
  FastAPI Server (sends frame via REST/WebSockets to frontend UI)
```

---

## 🛡️ License

MIT License.
