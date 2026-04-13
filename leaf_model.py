"""
leaf_model.py – Ensemble leaf disease detection pipeline.

Pipeline:
  1. YOLO Mediator  → detects leaf bounding box
  2. YOLO Spot Seg  → segmentation-based class + confidence
  3. Keras Doctor   → CNN-based class + confidence
  4. Ensemble voting logic → final prediction

Model paths are configured via constants below.
"""

import os
import cv2
import numpy as np
import threading

# ── Model paths ────────────────────────────────────────────────────────────────
MEDIATOR_PATH = r"C:\Users\nanda\runs\detect\rice_mediator_v2_final\weights\best.pt"
SPOT_SEG_PATH = r"C:\Users\nanda\runs\segment\rice_seg_model\weights\best.pt"
DOCTOR_PATH   = r"C:\Users\nanda\rice_doctor_final_v2.h5"
if not os.path.exists(DOCTOR_PATH):
    print(f"[leaf_model] WARNING: Doctor model not found at {DOCTOR_PATH}")

CLASSES = ['Bacterial_Blight', 'Brown_Spot', 'Healthy', 'Leaf_Blast']
IMG_SIZE = 224  # Keras doctor input size

# ── Lazy-loaded model handles ──────────────────────────────────────────────────
_mediator = None
_spot_seg  = None
_doctor    = None
_inference_lock = threading.Lock()


def _load_models():
    global _mediator, _spot_seg, _doctor
    try:
        from ultralytics import YOLO
        if _mediator is None:
            _mediator = YOLO(MEDIATOR_PATH)
        if _spot_seg is None:
            _spot_seg = YOLO(SPOT_SEG_PATH)
    except Exception as e:
        print(f"[leaf_model] YOLO load error: {e}")

    try:
        import tensorflow as tf
        if _doctor is None:
            _doctor = tf.keras.models.load_model(DOCTOR_PATH)
    except Exception as e:
        print(f"[leaf_model] Keras doctor load error: {e}")


# ── Helpers ────────────────────────────────────────────────────────────────────

def _crop_leaf(img_bgr, box):
    """Crop leaf region from detected box with padding."""
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = box
    pad = 10
    x1 = max(0, int(x1) - pad)
    y1 = max(0, int(y1) - pad)
    x2 = min(w, int(x2) + pad)
    y2 = min(h, int(y2) + pad)
    return img_bgr[y1:y2, x1:x2], (x1, y1, x2, y2)


def _spot_predict(img_bgr, leaf_box=None):
    """Run YOLO segmentation on full image. Return the highest confidence class (inside leaf_box if provided)."""
    if _spot_seg is None:
        return None, 0.0
    try:
        results = _spot_seg(img_bgr, verbose=False)
        if results and results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes = results[0].boxes
            
            best_cls_id = None
            best_conf = 0.0
            
            for i in range(len(boxes)):
                conf = float(boxes.conf[i])
                cls_id = int(boxes.cls[i])
                # If leaf_box provided, ensure intersection
                if leaf_box is not None:
                    bx1, by1, bx2, by2 = map(int, boxes.xyxy[i].tolist())
                    lx1, ly1, lx2, ly2 = leaf_box
                    # Check overlap
                    if bx2 < lx1 or bx1 > lx2 or by2 < ly1 or by1 > ly2:
                        continue # No overlap
                        
                if conf > best_conf:
                    best_conf = conf
                    best_cls_id = cls_id
                    
            if best_cls_id is not None:
                # Map YOLO output string to strict system class
                yolo_label = _spot_seg.names.get(best_cls_id, "Unknown")
                
                # Standardize name: spaces to underscores, handle "Blight" vs "Bacterial_Blight"
                mapped_label = yolo_label.replace(" ", "_")
                if "Blight" in mapped_label and "Bacterial_Blight" not in mapped_label:
                    mapped_label = "Bacterial_Blight"
                elif "Bacterial_Blight" in mapped_label:
                    mapped_label = "Bacterial_Blight"
                
                if mapped_label not in CLASSES:
                    mapped_label = "Unknown"
                return mapped_label, best_conf
    except Exception as e:
        print(f"[leaf_model] Spot seg error: {e}")
    return None, 0.0


def _doctor_predict(crop_bgr):
    """Run Keras doctor on crop, return (class_name, confidence)."""
    if _doctor is None:
        return None, 0.0
    try:
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE))
        arr = resized.astype("float32") / 255.0
        arr = np.expand_dims(arr, 0)
        preds = _doctor.predict(arr, verbose=0)[0]
        cls_id = int(np.argmax(preds))
        conf   = float(preds[cls_id])
        return CLASSES[cls_id] if cls_id < len(CLASSES) else "Unknown", conf
    except Exception as e:
        print(f"[leaf_model] Doctor predict error: {e}")
    return None, 0.0


def _ensemble_vote(spot_cls, spot_conf, doc_cls, doc_conf):
    """
    Ensemble voting rules:
      1. Healthy override – if either predicts Healthy with conf > 0.85
      2. Agreement – both agree → use that class
      3. Bacterial Blight priority – if either flags BB with conf > 0.70
      4. Default – pick the one with higher confidence
    """
    # Fallback when a model failed
    if spot_cls is None and doc_cls is None:
        return "Unknown", 0.0
    if spot_cls is None:
        return doc_cls, doc_conf
    if doc_cls is None:
        return spot_cls, spot_conf

    # Rule 1: Healthy override
    if spot_cls == "Healthy" and spot_conf > 0.85:
        return "Healthy", spot_conf
    if doc_cls == "Healthy" and doc_conf > 0.85:
        return "Healthy", doc_conf

    # Rule 2: Agreement
    if spot_cls == doc_cls:
        return spot_cls, max(spot_conf, doc_conf)

    # Rule 3: Bacterial Blight priority
    if spot_cls == "Bacterial_Blight" and spot_conf > 0.70:
        return "Bacterial_Blight", spot_conf
    if doc_cls == "Bacterial_Blight" and doc_conf > 0.70:
        return "Bacterial_Blight", doc_conf

    # Rule 4: Higher confidence wins
    if spot_conf >= doc_conf:
        return spot_cls, spot_conf
    return doc_cls, doc_conf


# ── Colour palette per class ───────────────────────────────────────────────────
CLASS_COLORS = {
    "Bacterial_Blight": (0, 0, 255),    # Red
    "Brown_Spot":       (0, 165, 255),  # Orange
    "Healthy":          (0, 200, 0),    # Green
    "Leaf_Blast":       (255, 0, 200),  # Purple
    "Unknown":          (180, 180, 180),
}


def _draw_results(img_bgr, box, label, conf):
    """Draw bounding box + label on image."""
    x1, y1, x2, y2 = box
    color = CLASS_COLORS.get(label, (200, 200, 200))
    thickness = 3
    cv2.rectangle(img_bgr, (x1, y1), (x2, y2), color, thickness)

    text = f"{label}  {conf*100:.1f}%"
    font_scale = 0.75
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
    # Background pill
    cv2.rectangle(img_bgr, (x1, y1 - th - 10), (x1 + tw + 8, y1), color, -1)
    cv2.putText(img_bgr, text, (x1 + 4, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2)
    return img_bgr


# ── Public API ──────────────────────────────────────────────────────────────────

def run_inference(img_path: str, output_dir: str) -> dict:
    """
    Run the full ensemble pipeline on img_path.

    Returns:
        {
            "prediction": str,
            "confidence": float (0-1),
            "details": {"spot": ..., "doctor": ...},
            "output_image": str   # absolute path to annotated output
        }
    """
    with _inference_lock:
        _load_models()

        img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        return {"error": "Could not read image", "prediction": "Error", "confidence": 0.0}

    annotated = img_bgr.copy()
    final_label = "No leaf detected"
    final_conf  = 0.0
    spot_result = {"class": None, "confidence": 0.0}
    doc_result  = {"class": None, "confidence": 0.0}

    # Step 1: Mediator detection
    detections = []
    max_conf   = 0.0

    if _mediator is not None:
        try:
            results = _mediator(img_bgr, verbose=False)
            boxes_data = results[0].boxes if results and results[0].boxes is not None else None

            if boxes_data is not None and len(boxes_data) > 0:
                for i in range(len(boxes_data)):
                    conf = float(boxes_data.conf[i])
                    box  = boxes_data.xyxy[i].tolist()
                    
                    crop, (x1, y1, x2, y2) = _crop_leaf(img_bgr, box)

                    # Step 2: Spot segmentation (on FULL image, filtered by leaf box overlap)
                    s_cls, s_conf = _spot_predict(img_bgr, leaf_box=(x1, y1, x2, y2))
                    
                    # Step 3: Keras doctor (on cropped leaf)
                    d_cls, d_conf = _doctor_predict(crop)

                    # Step 4: Ensemble
                    res_label, res_conf = _ensemble_vote(s_cls, s_conf, d_cls, d_conf)
                    annotated = _draw_results(annotated, (x1, y1, x2, y2), res_label, res_conf)
                    
                    if res_conf > max_conf:
                        max_conf = res_conf
                        
                    detections.append({
                        "class": res_label,
                        "confidence": round(res_conf, 4),
                        "bbox": [x1, y1, x2, y2],
                        "details": {
                            "spot_model": {"class": s_cls, "confidence": s_conf},
                            "doctor_model": {"class": d_cls, "confidence": d_conf}
                        }
                    })
            else:
                # Fallbacks if Mediator found no box -> Spot Seg on full frame
                s_cls, s_conf = _spot_predict(img_bgr)
                d_cls, d_conf = _doctor_predict(img_bgr)
                res_label, res_conf = _ensemble_vote(s_cls, s_conf, d_cls, d_conf)
                h, w = img_bgr.shape[:2]
                annotated = _draw_results(annotated, (10, 10, w-10, h-10), res_label, res_conf)
                detections.append({
                    "class": res_label,
                    "confidence": round(res_conf, 4),
                    "bbox": [10, 10, w-10, h-10],
                    "details": {
                        "spot_model": {"class": s_cls, "confidence": s_conf},
                        "doctor_model": {"class": d_cls, "confidence": d_conf}
                    }
                })
                max_conf = res_conf

        except Exception as e:
            print(f"[leaf_model] Mediator error: {e}")
            # Fallback to pure Spot + Doctor on full image
            s_cls, s_conf = _spot_predict(img_bgr)
            d_cls, d_conf = _doctor_predict(img_bgr)
            res_label, res_conf = _ensemble_vote(s_cls, s_conf, d_cls, d_conf)
            h, w = img_bgr.shape[:2]
            annotated = _draw_results(annotated, (10, 10, w-10, h-10), res_label, res_conf)
            detections.append({
                "class": res_label,
                "confidence": round(res_conf, 4),
                "bbox": [10, 10, w-10, h-10],
            })
    else:
        # No mediator mode
        s_cls, s_conf = _spot_predict(img_bgr)
        d_cls, d_conf = _doctor_predict(img_bgr)
        res_label, res_conf = _ensemble_vote(s_cls, s_conf, d_cls, d_conf)
        h, w = img_bgr.shape[:2]
        annotated = _draw_results(annotated, (10, 10, w-10, h-10), res_label, res_conf)
        detections.append({
            "class": res_label,
            "confidence": round(res_conf, 4),
            "bbox": [10, 10, w-10, h-10],
        })
        max_conf = res_conf

    # Create summary prediction string
    if len(detections) == 0:
        final_label = "No leaves detected"
    elif len(detections) == 1:
        final_label = detections[0]["class"]
    else:
        # Multiple detections
        counts = {}
        for d in detections:
            c = d["class"]
            counts[c] = counts.get(c, 0) + 1
        summary = ", ".join([f"{count}x {cls}" for cls, count in counts.items()])
        final_label = f"{len(detections)} leaves: {summary}"

    # Save output
    os.makedirs(output_dir, exist_ok=True)
    out_name = "leaf_" + os.path.basename(img_path)
    out_path = os.path.join(output_dir, out_name)
    cv2.imwrite(out_path, annotated)

    return {
        "prediction": final_label,
        "confidence": round(max_conf, 4),
        "detections": detections,
        "output_image": out_path,
    }
