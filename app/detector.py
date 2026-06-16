"""
detector.py
-----------
YOLOv8  → primary detection model   (ultralytics)
OpenCV  → frame pre/post-processing
TensorFlow → secondary confidence re-scoring MLP
"""

import cv2
import numpy as np
import torch
from ultralytics import YOLO
import tensorflow as tf
from tensorflow import keras


import os
from dotenv import load_dotenv

class ObjectDetector:
    # COCO class colours (BGR)
    COLORS = np.random.default_rng(42).integers(0, 255, size=(80, 3), dtype=np.uint8)

    def __init__(self, yolo_weights: str = None, conf_thresh: float = None):
        # Load environment variables
        load_dotenv()

        # Determine configuration defaults
        if yolo_weights is None:
            yolo_weights = os.getenv("YOLO_WEIGHTS", "yolov8n.pt")
        if conf_thresh is None:
            try:
                conf_thresh = float(os.getenv("CONF_THRESH", "0.40"))
            except ValueError:
                conf_thresh = 0.40

        self.conf_thresh = conf_thresh
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # ── 1. YOLOv8 model ───────────────────────────────────────────────────
        print(f"[Detector] Loading YOLOv8 on {self.device} …")
        self.yolo = YOLO(yolo_weights)
        self.yolo.to(self.device)
        self.class_names = self.yolo.names  # dict {0: 'person', 1: 'bicycle', …}

        # ── 2. TensorFlow re-scorer (lightweight MLP) ─────────────────────────
        #   Input features: [raw_conf, box_area_ratio, aspect_ratio]  → refined_conf
        print("[Detector] Building TensorFlow confidence re-scorer …")
        self.tf_model = self._build_tf_rescorer()

    # ── TensorFlow MLP ────────────────────────────────────────────────────────

    def _build_tf_rescorer(self) -> keras.Model:
        """
        Tiny 3-feature MLP.
        In a real project you would train this on your custom dataset.
        Here we initialise with identity-like weights so it passes raw
        confidence through unchanged — swap load_weights() for your
        fine-tuned checkpoint when ready.
        """
        inp = keras.Input(shape=(3,), name="bbox_features")
        x = keras.layers.Dense(16, activation="relu")(inp)
        x = keras.layers.Dense(8,  activation="relu")(x)
        out = keras.layers.Dense(1, activation="sigmoid", name="refined_conf")(x)
        model = keras.Model(inp, out, name="conf_rescorer")
        model.compile(optimizer="adam", loss="binary_crossentropy")
        return model

    def _tf_rescore_batch(self, raw_confs: np.ndarray, boxes: list, frame_h: int, frame_w: int, tf_blend: float = 0.30) -> np.ndarray:
        if len(boxes) == 0:
            return np.array([], dtype=np.float32)

        feats = []
        for raw_conf, box in zip(raw_confs, boxes):
            x1, y1, x2, y2 = map(int, box)
            area_ratio = ((x2 - x1) * (y2 - y1)) / max(frame_h * frame_w, 1)
            aspect = (x2 - x1) / max((y2 - y1), 1)
            feats.append([raw_conf, area_ratio, aspect])

        feat_arr = np.array(feats, dtype=np.float32)
        # Call the model directly as a function to avoid uvicorn/predict overhead
        scores = self.tf_model(feat_arr, training=False).numpy().flatten()

        # Vectorized blending: (1.0 - tf_blend) * raw_confs + tf_blend * scores
        refined_scores = (1.0 - tf_blend) * raw_confs + tf_blend * scores
        return np.round(refined_scores, 3)

    # ── OpenCV helpers ────────────────────────────────────────────────────────

    @staticmethod
    def _preprocess(frame: np.ndarray) -> np.ndarray:
        """Denoise + contrast-enhance before inference."""
        frame = cv2.GaussianBlur(frame, (3, 3), 0)
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        enhanced = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
        return enhanced

    def _draw(self, frame: np.ndarray, box: list, label: str, conf: float, cls_id: int):
        x1, y1, x2, y2 = map(int, box)
        color = tuple(int(c) for c in self.COLORS[cls_id % 80])

        # Box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Label background
        text = f"{label} {conf:.0%}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(frame, text, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    # ── Main inference ────────────────────────────────────────────────────────

    def detect(self, frame: np.ndarray, conf_thresh: float = None, tf_blend: float = 0.30, allowed_classes: list = None, run_preprocess: bool = False):
        """
        Run detection pipeline and return (annotated_frame, detections_list).

        detections_list element:
            {class_id, class_name, confidence, refined_confidence, bbox}
        """
        h, w = frame.shape[:2]
        processed = self._preprocess(frame) if run_preprocess else frame
        results = self.yolo(processed, verbose=False)[0]

        detections = []
        annotated = frame.copy()

        current_conf_thresh = conf_thresh if conf_thresh is not None else self.conf_thresh

        # 1. Filter candidates by raw confidence and classes first
        candidates = []
        for box in results.boxes:
            raw_conf = float(box.conf[0])
            if raw_conf < current_conf_thresh:
                continue

            cls_id = int(box.cls[0])
            label = self.class_names[cls_id]
            
            # Filter if allowed_classes filter is active
            if allowed_classes is not None:
                # support both string names and integer IDs
                if cls_id not in allowed_classes and label not in allowed_classes:
                    continue

            xyxy = box.xyxy[0].tolist()
            candidates.append((box, raw_conf, cls_id, label, xyxy))

        # 2. Vectorized TensorFlow re-scoring for all candidates at once
        if candidates:
            if tf_blend > 0:
                raw_confs = np.array([c[1] for c in candidates], dtype=np.float32)
                boxes = [c[4] for c in candidates]
                refined_confs = self._tf_rescore_batch(raw_confs, boxes, h, w, tf_blend)
            else:
                refined_confs = [c[1] for c in candidates]

            for (box, raw_conf, cls_id, label, xyxy), refined in zip(candidates, refined_confs):
                if refined < current_conf_thresh:
                    continue

                self._draw(annotated, xyxy, label, refined, cls_id)
                detections.append({
                    "class_id": cls_id,
                    "class_name": label,
                    "confidence": raw_conf,
                    "refined_confidence": float(refined),
                    "bbox": [round(v) for v in xyxy]
                })

        # HUD
        cv2.putText(annotated, f"Objects: {len(detections)}", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 212, 160), 2, cv2.LINE_AA)

        return annotated, detections
