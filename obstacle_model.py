"""
obstacle_model.py – YOLO-based obstacle detection for agricultural drone safety.

Model: AgriSafety/v4_COMPLETE_SUCCESS/weights/best.pt
Draws bounding boxes around detected obstacles (poles, people, vehicles, etc.)
"""

import os
import cv2
import numpy as np
import threading

OBSTACLE_MODEL_PATH = r"C:\Users\nanda\AgriSafety\v4_COMPLETE_SUCCESS\weights\best.pt"

# ── Colour palette (BGR) for first 20 class IDs ────────────────────────────────
PALETTE = [
    (0,   200, 255), (255, 100,   0), (0,   255, 100), (200,   0, 255),
    (255, 200,   0), (0,   100, 255), (100, 255,   0), (255,   0, 100),
    (0,   255, 200), (200, 255,   0), (100,   0, 255), (255, 150,  50),
    (50,  255, 150), (150,  50, 255), (255,  50, 150), (50,  150, 255),
    (0,   220, 180), (180, 220,   0), (220,   0, 180), (180,   0, 220),
]

_model = None
_inference_lock = threading.Lock()


def _load_model():
    global _model
    if _model is None:
        try:
            from ultralytics import YOLO
            _model = YOLO(OBSTACLE_MODEL_PATH)
            print(f"[obstacle_model] Loaded from: {OBSTACLE_MODEL_PATH}")
        except Exception as e:
            print(f"[obstacle_model] Load error: {e}")


def run_inference(img_path: str, output_dir: str, conf_thresh: float = 0.30) -> dict:
    """
    Run obstacle detection on img_path.

    Returns:
        {
            "prediction": str,
            "confidence": float,
            "detections": [...],
            "output_image": str
        }
    """
    with _inference_lock:
        _load_model()

        img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        return {"error": "Could not read image", "prediction": "Error", "confidence": 0.0}

    annotated = img_bgr.copy()
    detections = []
    max_conf   = 0.0

    if _model is None:
        return {
            "error": "Obstacle model not loaded (check path)",
            "prediction": "Model unavailable",
            "confidence": 0.0,
            "detections": [],
            "output_image": _save_fallback(img_bgr, output_dir, img_path),
        }

    try:
        results   = _model(img_bgr, conf=conf_thresh, verbose=False)
        class_names = _model.names  # dict {id: name}

        for result in results:
            if result.boxes is None:
                continue
            boxes = result.boxes
            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i])
                conf   = float(boxes.conf[i])
                label  = class_names.get(cls_id, f"Class_{cls_id}")
                x1, y1, x2, y2 = map(int, boxes.xyxy[i].tolist())

                color = PALETTE[cls_id % len(PALETTE)]
                # Box
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
                # Label pill
                text = f"{label}  {conf*100:.0f}%"
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                cv2.rectangle(annotated, (x1, y1 - th - 12), (x1 + tw + 8, y1), color, -1)
                cv2.putText(annotated, text, (x1 + 4, y1 - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                if conf > max_conf:
                    max_conf = conf

                detections.append({
                    "class": label,
                    "confidence": round(conf, 4),
                    "bbox": [x1, y1, x2, y2],
                })

    except Exception as e:
        print(f"[obstacle_model] Inference error: {e}")
        return {
            "error": str(e),
            "prediction": "Inference failed",
            "confidence": 0.0,
            "detections": [],
            "output_image": _save_fallback(img_bgr, output_dir, img_path),
        }

    n = len(detections)
    if n == 0:
        prediction = "No obstacles detected – Path is clear"
    elif n == 1:
        prediction = f"1 obstacle detected: {detections[0]['class']}"
    else:
        names = ", ".join(set(d["class"] for d in detections))
        prediction = f"{n} obstacles detected: {names}"

    os.makedirs(output_dir, exist_ok=True)
    out_name = "obstacle_" + os.path.basename(img_path)
    out_path = os.path.join(output_dir, out_name)
    cv2.imwrite(out_path, annotated)

    return {
        "prediction": prediction,
        "confidence": round(max_conf, 4),
        "detections": detections,
        "output_image": out_path,
    }


def _save_fallback(img_bgr, output_dir, img_path):
    os.makedirs(output_dir, exist_ok=True)
    out_name = "obstacle_" + os.path.basename(img_path)
    out_path = os.path.join(output_dir, out_name)
    cv2.imwrite(out_path, img_bgr)
    return out_path
