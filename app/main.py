from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, Form
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.requests import Request
from fastapi.responses import JSONResponse
import uvicorn
import base64
import cv2
import numpy as np
from typing import Optional, List
import json
import os
from dotenv import load_dotenv
from app.detector import ObjectDetector

# Load environment variables
load_dotenv()

app = FastAPI(
    title="Computer Vision Object Detector",
    description="Real-time object detection using YOLOv8 + OpenCV + TensorFlow + FastAPI",
    version="1.0.0"
)

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

detector = ObjectDetector()


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/")
async def index(request: Request):
    return templates.TemplateResponse(request, "index.html")


@app.post("/detect/image")
async def detect_image(
    file: UploadFile = File(...),
    conf_thresh: Optional[float] = Form(None),
    tf_blend: Optional[float] = Form(0.30),
    allowed_classes: Optional[str] = Form(None),
    run_preprocess: Optional[bool] = Form(False)
):
    """Upload an image and get detections back with custom configurations."""
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    parsed_classes = None
    if allowed_classes:
        try:
            parsed_classes = json.loads(allowed_classes)
        except json.JSONDecodeError:
            parsed_classes = [c.strip() for c in allowed_classes.split(",") if c.strip()]

    result_frame, detections = detector.detect(
        frame,
        conf_thresh=conf_thresh,
        tf_blend=tf_blend,
        allowed_classes=parsed_classes,
        run_preprocess=run_preprocess
    )

    _, buffer = cv2.imencode(".jpg", result_frame)
    img_base64 = base64.b64encode(buffer).decode("utf-8")

    return JSONResponse({
        "image": f"data:image/jpeg;base64,{img_base64}",
        "detections": detections,
        "count": len(detections)
    })


@app.get("/detect/classes")
async def get_classes():
    """Return all detectable object classes."""
    return {"classes": detector.class_names}


@app.get("/health")
async def health():
    return {"status": "ok", "model": "YOLOv8n", "device": detector.device}


# ── WebSocket – live webcam stream ────────────────────────────────────────────

@app.websocket("/ws/stream")
async def websocket_stream(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_text()
            
            # Check if data is JSON string or raw base64 data url
            if data.startswith("{"):
                payload = json.loads(data)
                img_url = payload["image"]
                conf_thresh = payload.get("conf_thresh", None)
                tf_blend = payload.get("tf_blend", 0.30)
                allowed_classes = payload.get("allowed_classes", None)
                run_preprocess = payload.get("run_preprocess", False)
            else:
                img_url = data
                conf_thresh = None
                tf_blend = 0.30
                allowed_classes = None
                run_preprocess = False

            # img_url = base64 JPEG from the browser webcam
            img_data = base64.b64decode(img_url.split(",")[1])
            nparr = np.frombuffer(img_data, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            result_frame, detections = detector.detect(
                frame,
                conf_thresh=conf_thresh,
                tf_blend=tf_blend,
                allowed_classes=allowed_classes,
                run_preprocess=run_preprocess
            )

            _, buffer = cv2.imencode(".jpg", result_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            result_b64 = base64.b64encode(buffer).decode("utf-8")

            await websocket.send_json({
                "image": f"data:image/jpeg;base64,{result_b64}",
                "detections": detections,
                "count": len(detections)
            })
    except WebSocketDisconnect:
        pass


if __name__ == "__main__":
    host = os.getenv("HOST", "0.0.0.0")
    try:
        port = int(os.getenv("PORT", "8000"))
    except ValueError:
        port = 8000
    reload = os.getenv("RELOAD", "True").lower() == "true"

    uvicorn.run("app.main:app", host=host, port=port, reload=reload)
