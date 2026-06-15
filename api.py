"""
FastAPI web backend for Dinomaly inference.

To run this backend, you need `fastapi`, `uvicorn`, and `python-multipart` installed:
    pip install fastapi uvicorn python-multipart

Run locally:
    uvicorn api:app --reload --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import json
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.inference import (
    compute_anomaly_score,
    load_default_threshold,
    load_model_from_checkpoint,
    preprocess_image,
)
from src.utils.device import configure_cuda_runtime, resolve_device

DEFAULT_CHECKPOINT = ROOT / "outputs" / "best_model.pt"
DEFAULT_THRESHOLD = load_default_threshold(ROOT / "outputs", default=0.5)

# Global variables for model, config, and device
MODEL = None
CONFIG = None
DEVICE = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model into memory when the server starts."""
    global MODEL, CONFIG, DEVICE
    configure_cuda_runtime(benchmark=True)
    DEVICE = resolve_device(require_cuda=False)

    if not DEFAULT_CHECKPOINT.exists():
        raise RuntimeError(f"Checkpoint not found at {DEFAULT_CHECKPOINT}. Please ensure the model is trained.")

    print(f"Loading model from {DEFAULT_CHECKPOINT} on {DEVICE}...")
    MODEL, CONFIG = load_model_from_checkpoint(str(DEFAULT_CHECKPOINT), device=DEVICE, require_cuda=False)
    print("Model loaded successfully.")
    yield


# Initialize FastAPI app
app = FastAPI(
    title="Dinomaly Inference API",
    description="API for detecting anomalies in bottle caps using Dinomaly model.",
    lifespan=lifespan,
)


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Upload an image for anomaly detection.
    """
    if not file.filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        raise HTTPException(status_code=400, detail="Unsupported file format. Use PNG, JPG, or JPEG.")

    try:
        # Read the uploaded file into a PIL image
        image = Image.open(file.file).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {e}")

    uid = str(uuid.uuid4())

    # Start timer to calculate exact inference time
    start_time = time.perf_counter()

    # Preprocess and inference
    tensor = preprocess_image(image, CONFIG)

    with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=DEVICE.type == "cuda"):
        score, _ = compute_anomaly_score(
            MODEL,
            tensor,
            DEVICE,
            max_ratio=CONFIG.max_ratio,
        )

    is_bad = float(score) >= DEFAULT_THRESHOLD
    label = "BAD" if is_bad else "GOOD"

    # End timer
    end_time = time.perf_counter()
    inference_ms = (end_time - start_time) * 1000.0

    # Save metrics to JSON
    metrics_dir = ROOT / "saved_results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    metrics_data = {
        "uid": uid,
        "inference_time_ms": round(inference_ms, 2),
        "prediction_label": label,
        "anomaly_score": float(score),
        "threshold": float(DEFAULT_THRESHOLD),
        "original_filename": file.filename,
    }

    metrics_path = metrics_dir / f"{uid}_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics_data, f, indent=4)

    return JSONResponse(content=metrics_data)


if __name__ == "__main__":
    import uvicorn
    # Allow running directly via `python api.py`
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
