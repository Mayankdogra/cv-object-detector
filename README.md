# Computer Vision Object Detector

> YOLOv8 · OpenCV · TensorFlow · FastAPI — real-time object detection

---

## Tech Stack

| Layer | Library | Role |
|-------|---------|------|
| Detection | **YOLOv8** (ultralytics) | Primary object detection model |
| Vision | **OpenCV** | Frame pre-processing, annotation drawing |
| Scoring | **TensorFlow / Keras** | Confidence re-scoring MLP |
| API | **FastAPI** | REST endpoints + WebSocket stream |
| Server | **Uvicorn** | ASGI server |

---

## Project Structure

```
cv-object-detector/
├── app/
│   ├── __init__.py
│   ├── main.py          ← FastAPI app, routes, WebSocket
│   └── detector.py      ← YOLOv8 + OpenCV + TensorFlow pipeline
├── static/
│   ├── css/style.css
│   ├── js/app.js
│   └── placeholder.svg
├── templates/
│   └── index.html
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1 — Clone / download the project

```bash
git clone https://github.com/YOUR_USERNAME/cv-object-detector.git
cd cv-object-detector
```

### 2 — Create a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3 — Install dependencies

```bash
pip install -r requirements.txt
```

> **GPU users**: replace the `torch==2.3.0` line in requirements.txt with  
> `torch==2.3.0+cu121 --index-url https://download.pytorch.org/whl/cu121`

### 4 — Run the server

```bash
python -m app.main
```

Server starts at **http://localhost:8000**

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Web UI |
| `GET` | `/health` | Health check + model info |
| `GET` | `/detect/classes` | All 80 COCO class names |
| `POST` | `/detect/image` | Upload image → JSON detections |
| `WS` | `/ws/stream` | Real-time webcam detection stream |
| `GET` | `/docs` | Interactive Swagger UI |
| `GET` | `/redoc` | ReDoc API docs |

### Example: POST /detect/image

```bash
curl -X POST http://localhost:8000/detect/image \
  -F "file=@photo.jpg" | python -m json.tool
```

Response:
```json
{
  "image": "data:image/jpeg;base64,...",
  "detections": [
    {
      "class_id": 0,
      "class_name": "person",
      "confidence": 0.91,
      "refined_confidence": 0.887,
      "bbox": [120, 45, 380, 512]
    }
  ],
  "count": 1
}
```

---

## How It Works

```
Webcam / Image
      │
      ▼
 OpenCV (GaussianBlur + CLAHE enhancement)
      │
      ▼
 YOLOv8n (detection → raw bboxes + confidence)
      │
      ▼
 TensorFlow MLP (re-score confidence using bbox features)
      │
      ▼
 OpenCV (draw annotated boxes + labels)
      │
      ▼
 FastAPI (return annotated frame via REST or WebSocket)
      │
      ▼
 Browser UI
```

---

## Training on Custom Data (optional)

1. Collect images and annotate with [Label Studio](https://labelstud.io/) or Roboflow
2. Export in YOLOv8 format
3. Fine-tune:

```python
from ultralytics import YOLO
model = YOLO("yolov8n.pt")
model.train(data="custom_dataset/data.yaml", epochs=50, imgsz=640)
```

4. Update `app/detector.py`:
```python
self.yolo = YOLO("runs/detect/train/weights/best.pt")
```

---

## Deployment

### Docker

```bash
docker build -t cv-detector .
docker run -p 8000:8000 cv-detector
```

### Render / Railway / Heroku

Set start command to:
```
uvicorn app.main:app --host 0.0.0.0 --port $PORT
```

---

## License

MIT
