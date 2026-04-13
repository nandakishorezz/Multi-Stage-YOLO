"""
vari_model.py – VARI / WARI crop health analysis using HSV thresholds + texture.

Pipeline:
  1. Sky masking (top-region blue HSV band)
  2. Shadow filtering (very low V channel)
  3. Soil discrimination via Laplacian texture variance
  4. HSV-based vegetation classification:
       Green  → Healthy
       Yellow → Stressed
       Red    → Dead / Damaged
  5. Produces colour-coded overlay + percentage statistics
"""

import os
import cv2
import numpy as np


# ── HSV thresholds ─────────────────────────────────────────────────────────────
# Healthy (green vegetation)
HEALTHY_LOWER = np.array([35,  40,  40])
HEALTHY_UPPER = np.array([85, 255, 255])

# Stressed (yellow / lime)
STRESSED_LOWER = np.array([20, 40,  40])
STRESSED_UPPER = np.array([35, 255, 255])

# Dead / Damaged (red-brown)
DEAD_LOWER1 = np.array([0,   50,  50])
DEAD_UPPER1 = np.array([15, 255, 255])
DEAD_LOWER2 = np.array([165, 50,  50])
DEAD_UPPER2 = np.array([180, 255, 255])

# Sky (high saturation blue)
SKY_LOWER = np.array([90, 50, 150])
SKY_UPPER = np.array([140, 255, 255])


def _sky_mask(hsv):
    """Mask out sky pixels using blue HSV + top 30% of image heuristic."""
    sky_color_mask = cv2.inRange(hsv, SKY_LOWER, SKY_UPPER)
    h = hsv.shape[0]
    # Only consider the top 30% as potential sky
    sky_region = np.zeros(hsv.shape[:2], dtype=np.uint8)
    sky_region[:int(h * 0.30), :] = 255
    return cv2.bitwise_and(sky_color_mask, sky_region)


def _shadow_mask(hsv):
    """Mask pixels that are too dark (shadows)."""
    v_channel = hsv[:, :, 2]
    return (v_channel < 40).astype(np.uint8) * 255


def _soil_mask(gray):
    """
    Soil tends to have low texture variance (smooth).
    Use Laplacian variance: low → likely soil/bare ground.
    """
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    kernel = np.ones((15, 15), np.float32) / 225
    local_var = cv2.filter2D(lap ** 2, -1, kernel)
    soil = (local_var < 15).astype(np.uint8) * 255
    return soil


def run_inference(img_path: str, output_dir: str) -> dict:
    """
    Analyse crop health using VARI-inspired HSV classification.

    Returns:
        {
            "prediction": str (summary),
            "confidence": float,
            "stats": {healthy_pct, stressed_pct, dead_pct, excluded_pct},
            "output_image": str
        }
    """
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        return {"error": "Could not read image", "prediction": "Error", "confidence": 0.0}

    hsv  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Build exclusion mask (sky + shadow + soil)
    sky_m    = _sky_mask(hsv)
    shadow_m = _shadow_mask(hsv)
    soil_m   = _soil_mask(gray)
    exclude  = cv2.bitwise_or(sky_m, cv2.bitwise_or(shadow_m, soil_m))
    include  = cv2.bitwise_not(exclude)

    # Vegetation masks
    healthy_m  = cv2.inRange(hsv, HEALTHY_LOWER, HEALTHY_UPPER)
    stressed_m = cv2.inRange(hsv, STRESSED_LOWER, STRESSED_UPPER)
    dead_m1    = cv2.inRange(hsv, DEAD_LOWER1, DEAD_UPPER1)
    dead_m2    = cv2.inRange(hsv, DEAD_LOWER2, DEAD_UPPER2)
    dead_m     = cv2.bitwise_or(dead_m1, dead_m2)

    # Apply include mask
    healthy_m  = cv2.bitwise_and(healthy_m,  include)
    stressed_m = cv2.bitwise_and(stressed_m, include)
    dead_m     = cv2.bitwise_and(dead_m,     include)

    # Pixel counts
    total_px     = img_bgr.shape[0] * img_bgr.shape[1]
    included_px  = int(np.sum(include > 0))
    healthy_px   = int(np.sum(healthy_m  > 0))
    stressed_px  = int(np.sum(stressed_m > 0))
    dead_px      = int(np.sum(dead_m     > 0))
    denom = max(included_px, 1)

    healthy_pct  = round(100 * healthy_px  / denom, 1)
    stressed_pct = round(100 * stressed_px / denom, 1)
    dead_pct     = round(100 * dead_px     / denom, 1)
    excluded_pct = round(100 * (total_px - included_px) / total_px, 1)

    # Cap to 100 total
    total_veg = healthy_pct + stressed_pct + dead_pct
    if total_veg > 100:
        scale = 100 / total_veg
        healthy_pct  = round(healthy_pct  * scale, 1)
        stressed_pct = round(stressed_pct * scale, 1)
        dead_pct     = round(dead_pct     * scale, 1)

    # ── Build colour overlay ───────────────────────────────────────────────────
    overlay = img_bgr.copy().astype(np.float32)

    # Green tint for healthy
    green_layer = np.zeros_like(overlay)
    green_layer[:, :, 1] = 220
    mask_3ch = np.stack([healthy_m, healthy_m, healthy_m], axis=-1) / 255.0
    overlay  = overlay * (1 - mask_3ch * 0.55) + green_layer * mask_3ch * 0.55

    # Yellow tint for stressed
    yellow_layer = np.zeros_like(overlay)
    yellow_layer[:, :, 1] = 220
    yellow_layer[:, :, 2] = 255
    mask_3ch = np.stack([stressed_m, stressed_m, stressed_m], axis=-1) / 255.0
    overlay  = overlay * (1 - mask_3ch * 0.60) + yellow_layer * mask_3ch * 0.60

    # Red tint for dead
    red_layer = np.zeros_like(overlay)
    red_layer[:, :, 2] = 255
    mask_3ch = np.stack([dead_m, dead_m, dead_m], axis=-1) / 255.0
    overlay  = overlay * (1 - mask_3ch * 0.65) + red_layer * mask_3ch * 0.65

    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    # ── Add legend ─────────────────────────────────────────────────────────────
    h, w = overlay.shape[:2]
    legend_h = 100
    legend = np.zeros((legend_h, w, 3), dtype=np.uint8)
    legend[:] = (30, 30, 30)

    items = [
        ((0, 180, 0),   f"Healthy:  {healthy_pct}%"),
        ((0, 220, 255), f"Stressed: {stressed_pct}%"),
        ((0, 0, 220),   f"Dead:     {dead_pct}%"),
    ]
    for i, (color, text) in enumerate(items):
        x = 20 + i * (w // 3)
        cv2.rectangle(legend, (x, 15), (x+22, 37), color, -1)
        cv2.putText(legend, text, (x + 30, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 230, 230), 2)

    cv2.putText(legend, f"Excluded (sky/shadow/soil): {excluded_pct}%",
                (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 160, 160), 1)

    final_img = np.vstack([overlay, legend])

    # ── Summary prediction ─────────────────────────────────────────────────────
    if healthy_pct >= 60:
        summary = "Crop is Healthy"
        conf = healthy_pct / 100
    elif stressed_pct >= 30:
        summary = "Moderate Stress Detected"
        conf = stressed_pct / 100
    elif dead_pct >= 20:
        summary = "Significant Crop Damage Detected"
        conf = dead_pct / 100
    else:
        summary = "Mixed Vegetation Status"
        conf = 0.5

    # Save
    os.makedirs(output_dir, exist_ok=True)
    out_name = "vari_" + os.path.basename(img_path)
    out_path = os.path.join(output_dir, out_name)
    cv2.imwrite(out_path, final_img)

    return {
        "prediction": summary,
        "confidence": round(conf, 4),
        "stats": {
            "healthy_pct":  healthy_pct,
            "stressed_pct": stressed_pct,
            "dead_pct":     dead_pct,
            "excluded_pct": excluded_pct,
        },
        "output_image": out_path,
    }
