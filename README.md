# Bottle Cap Quality Inspector (Dinomaly)

Visual inspection for defective bottle caps using **Dinomaly** (frozen DINOv2 encoder + lightweight decoder). The pipeline detects each cap with OpenCV Hough circles, scores anomaly heatmaps globally and per-zone (inner / middle / outer), and surfaces results in a notebook, Streamlit UI, or FastAPI endpoint.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS

# Install PyTorch for your platform (CPU or CUDA): https://pytorch.org
pip install torch torchvision

pip install -r requirements.txt
```

**GPU inference:** activate the project venv before launching Streamlit or Jupyter so CUDA is used when available.

## Dataset layout

```
dataset/
├── train/good/
├── val/good/  val/bad/
└── test/good/ test/bad/
```

Place cap images under `good/` or `bad/` as appropriate. The `dataset/` folder is gitignored.

## 1. Train the model

```bash
python train.py --data-root dataset --skip-tune --epochs 50
```

Optional hyperparameter search:

```bash
python train.py --data-root dataset --tune --n-trials 20
```

Writes `outputs/best_model.pt`, evaluation plots, and metric reports.

## 2. Inspect with heatmaps (Jupyter)

```bash
jupyter notebook inspect_caps.ipynb
```

The notebook loads the checkpoint, configures per-zone thresholds, and for each image shows:

- Detected cap · anomaly heatmap · overlay
- Per-zone scores vs thresholds (inner / middle / outer)
- Global score, label, and inference time

Edit `IMAGE_PATHS` in the last cell to point at your test images.

## 3. Streamlit web UI

```bash
streamlit run app.py
# or double-click run_app.bat (Windows)
```

Upload a cap image to get:

- Hough circle detection and cap radius
- Zone-based pass/fail with adjustable thresholds in the sidebar
- Three-panel heatmap view (detected cap, heatmap, overlay)

## 4. FastAPI backend

```bash
uvicorn api:app --reload --host 0.0.0.0 --port 8000
```

`POST /predict` — upload a PNG/JPG; returns JSON with anomaly score, label, and inference time. Metrics are saved under `saved_results/metrics/`.

## Inspection API (Python)

```python
from src.inspection import CapInspector, plot_inspection, plot_zone_thresholds, print_zone_thresholds
from src.vision import ZoneThresholds, compute_anomaly_statistics, detect_bottle_cap, image_to_rgb_array

inspector = CapInspector("outputs/best_model.pt")
result = inspector.inspect("dataset/test/bad/scratch (1).jpg")

rgb = image_to_rgb_array(result.path)
cap = detect_bottle_cap(rgb)
zone_stats = compute_anomaly_statistics(
    result.heatmap,
    center=cap.center,
    radius=cap.radius,
    image_size=(rgb.shape[1], rgb.shape[0]),
    thresholds=ZoneThresholds(inner=40, middle=55, outer=85),
)

print_zone_thresholds(zone_stats)
plot_inspection(result, cap_center=cap.center, cap_radius=cap.radius, zone_stats=zone_stats)
plot_zone_thresholds(zone_stats)
```

## Project structure

```
dinomaly/
├── app.py                 # Streamlit UI
├── api.py                 # FastAPI inference server
├── train.py               # Training & evaluation CLI
├── inspect_caps.ipynb     # Notebook inspection workflow
├── run_app.bat            # Windows launcher for Streamlit
├── requirements.txt
├── src/
│   ├── data/              # Dataset loaders & transforms
│   ├── inference.py       # Model load, scoring, heatmap overlay
│   ├── inspection/        # CapInspector + matplotlib visualization
│   ├── models/            # Dinomaly model & DINOv2 encoder
│   ├── utils/             # Loss, metrics, scheduler, device helpers
│   └── vision/            # Cap detection (OpenCV) & zone scoring
└── outputs/               # Checkpoints & eval reports (gitignored)
```

## Tools summary

| File | Purpose |
|------|---------|
| `train.py` | Train Dinomaly; optional Optuna tuning |
| `inspect_caps.ipynb` | Interactive heatmap + zone inspection |
| `app.py` / `run_app.bat` | Streamlit upload UI with heatmaps |
| `api.py` | REST API for batch / service integration |
