"""
app.py – DRONAI Flask Backend
Main entry point: serves UI and all inference API endpoints.
"""

import os
import uuid
from pathlib import Path

# Fix for OpenMP crashes when using ultralytics/PyTorch and TensorFlow together
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
# Force CPU execution to prevent CUDA out-of-memory or thread-allocation crashes
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

from flask import Flask, request, jsonify, render_template, send_from_directory
import subprocess
import json
import sys

import leaf_model
import vari_model
import obstacle_model
import rag_module

app = Flask(__name__)

BASE_DIR    = Path(__file__).parent
UPLOAD_DIR  = BASE_DIR / "uploads"
OUTPUT_DIR  = BASE_DIR / "outputs"

UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "bmp", "webp", "tiff", "tif"}
MAX_CONTENT_MB = 20


def _allowed(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _save_upload(file_storage) -> str:
    """Save uploaded file with a unique name; returns absolute path."""
    ext  = file_storage.filename.rsplit(".", 1)[-1].lower()
    name = f"{uuid.uuid4().hex}.{ext}"
    path = UPLOAD_DIR / name
    file_storage.save(str(path))
    return str(path)


def _output_url(abs_path: str) -> str:
    """Convert absolute output path to a URL the browser can fetch."""
    fname = Path(abs_path).name
    return f"/outputs/{fname}"


# ── Static file serving ────────────────────────────────────────────────────────

@app.route("/outputs/<path:filename>")
def serve_output(filename):
    return send_from_directory(str(OUTPUT_DIR), filename)


# ── Pages ──────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


def _run_model_isolated(model_module: str, img_path: str, out_dir: str) -> dict:
    """Run model inference in a clean subprocess to prevent native PyTorch/TF window threading crashes."""
    script = f'''
import sys, json, os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
try:
    import {model_module}
    res = {model_module}.run_inference(r"{img_path}", r"{out_dir}")
    print(json.dumps(res))
except Exception as e:
    import traceback
    print(json.dumps({{"error": str(e), "trace": traceback.format_exc(), "prediction": "Inference failed subprocess"}}))
'''
    try:
        proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=90)
        stdout = proc.stdout.strip()
        
        # 1. Try to find JSON in stdout (even if there are other prints)
        result_data = None
        for line in reversed(stdout.splitlines()):
            line = line.strip()
            if line.startswith('{') and line.endswith('}'):
                try:
                    result_data = json.loads(line)
                    break 
                except:
                    pass
        
        if result_data:
            return result_data

        # 2. If no JSON found, check if it actually crashed
        if proc.returncode != 0:
            err_msg = proc.stderr if proc.stderr else stdout
            return {"error": "Subprocess crash", "details": err_msg[:500], "code": proc.returncode}
            
        # 3. If it didn't crash but no JSON, it's an invalid output error
        return {"error": "Invalid output from subprocess", "details": stdout[:500]}
        
    except Exception as e:
        return {"error": f"Failed to run inference process: {e}"}


# ── POST /leaf ──────────────────────────────────────────────────────────────────

@app.route("/leaf", methods=["POST"])
def leaf_endpoint():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    f = request.files["file"]
    if not _allowed(f.filename):
        return jsonify({"error": "Invalid file type. Please upload an image."}), 400
    try:
        img_path = _save_upload(f)
        result   = _run_model_isolated("leaf_model", img_path, str(OUTPUT_DIR))
        if isinstance(result, dict) and "output_image" in result:
            result["image_url"] = _output_url(result["output_image"])
            result.pop("output_image", None)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e), "prediction": "Inference failed"}), 500


# ── POST /vari ──────────────────────────────────────────────────────────────────

@app.route("/vari", methods=["POST"])
def vari_endpoint():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    f = request.files["file"]
    if not _allowed(f.filename):
        return jsonify({"error": "Invalid file type. Please upload an image."}), 400
    try:
        img_path = _save_upload(f)
        result   = vari_model.run_inference(img_path, str(OUTPUT_DIR))
        if "output_image" in result:
            result["image_url"] = _output_url(result["output_image"])
            del result["output_image"]
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e), "prediction": "Inference failed"}), 500


# ── POST /obstacle ──────────────────────────────────────────────────────────────

@app.route("/obstacle", methods=["POST"])
def obstacle_endpoint():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    f = request.files["file"]
    if not _allowed(f.filename):
        return jsonify({"error": "Invalid file type. Please upload an image."}), 400
    try:
        img_path = _save_upload(f)
        result   = _run_model_isolated("obstacle_model", img_path, str(OUTPUT_DIR))
        if isinstance(result, dict) and "output_image" in result:
            result["image_url"] = _output_url(result["output_image"])
            result.pop("output_image", None)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e), "prediction": "Inference failed"}), 500


# ── POST /rag ───────────────────────────────────────────────────────────────────

@app.route("/rag", methods=["POST"])
def rag_endpoint():
    data = request.get_json(silent=True)
    if data is None:
        try:
            import json
            data = json.loads(request.get_data(as_text=True))
        except:
            data = request.form

    query = data.get("query", "").strip() if hasattr(data, "get") else ""
    if not query:
        return jsonify({"error": "No query provided"}), 400
    try:
        result = rag_module.query(query)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── Dev server ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  DRONAI – AI Agricultural Drone Intelligence Platform")
    print("  Running at  http://127.0.0.1:5000")
    print("  (Models run in isolated subprocesses for safety)")
    print("=" * 60)
    # Run in single-threaded mode to prevent Windows native PyTorch crashes
    app.run(debug=True, use_reloader=False, threaded=False, host="0.0.0.0", port=5000)
