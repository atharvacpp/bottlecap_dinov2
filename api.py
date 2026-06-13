"""
FastAPI web backend for Dinomaly inference.

To run this backend, you need `fastapi`, `uvicorn`, and `python-multipart` installed:
    pip install fastapi uvicorn python-multipart

Run locally:
    uvicorn api:app --reload --host 0.0.0.0 --port 8000
"""

import json
import sys
import time
import uuid
from pathlib import Path

import matplotlib.pyplot as plt
from fastapi import FastAPI, File, UploadFile, HTTPException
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

# Initialize FastAPI app
app = FastAPI(
    title="Dinomaly Inference API",
    description="API for detecting anomalies in bottle caps using Dinomaly model.",
)

# Global variables for model, config, and device
MODEL = None
CONFIG = None
DEVICE = None

@app.on_event("startup")
def startup_event():
    """Load the model into memory when the server starts."""
    global MODEL, CONFIG, DEVICE
    configure_cuda_runtime(benchmark=True)
    DEVICE = resolve_device(require_cuda=False)
    
    if not DEFAULT_CHECKPOINT.exists():
        raise RuntimeError(f"Checkpoint not found at {DEFAULT_CHECKPOINT}. Please ensure the model is trained.")
        
    print(f"Loading model from {DEFAULT_CHECKPOINT} on {DEVICE}...")
    MODEL, CONFIG = load_model_from_checkpoint(str(DEFAULT_CHECKPOINT), device=DEVICE, require_cuda=False)
    print("Model loaded successfully.")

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
    
    # 1. Start timer to calculate exact inference time
    start_time = time.perf_counter()
    
    # Preprocess and inference
    tensor = preprocess_image(image, CONFIG)
    
    with torch.no_grad():
        score, anomaly_map = compute_anomaly_score(
            MODEL,
            tensor,
            DEVICE,
            max_ratio=CONFIG.max_ratio,
        )
        
    is_bad = float(score) >= DEFAULT_THRESHOLD
    label = "BAD" if is_bad else "GOOD"
    
    # 2. End timer
    end_time = time.perf_counter()
    inference_time = end_time - start_time
    
    # Setup directories
    images_dir = ROOT / "saved_results" / "images"
    metrics_dir = ROOT / "saved_results" / "metrics"
    images_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    
    # 3. Save the resulting heatmap
    # Convert anomaly map tensor to numpy array
    heatmap_np = anomaly_map.cpu().numpy()
    heatmap_path = images_dir / f"{uid}_heatmap.png"
    # Using 'viridis' colormap to make heatmap visible. It will save directly as a PNG.
    plt.imsave(heatmap_path, heatmap_np, cmap="viridis")
    
    # 4. Save metrics to JSON
    metrics_data = {
        "uid": uid,
        "inference_time_seconds": inference_time,
        "prediction_label": label,
        "anomaly_score": float(score),
        "threshold": float(DEFAULT_THRESHOLD),
        "heatmap_path": str(heatmap_path.relative_to(ROOT)),
        "original_filename": file.filename
    }
    
    metrics_path = metrics_dir / f"{uid}_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics_data, f, indent=4)
        
    return JSONResponse(content=metrics_data)

if __name__ == "__main__":
    import uvicorn
    # Allow running directly via `python api.py`
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
