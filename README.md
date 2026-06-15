# Bottle Cap Quality Inspector (Dinomaly)

This repository contains the complete pipeline for a visual inspection system that detects defects in bottle caps using Dinomaly (based on DINOv2). It provides high-speed threaded inference designed for PLC integration, an interactive Streamlit application for visualization, and a FastAPI backend for RESTful deployments.

## Features

- **Training & Hyperparameter Tuning**: Complete training pipeline (`train.py`) with support for Optuna to find the best hyperparameters.
- **High-Speed Threaded Inference**: A dedicated pipeline (`threaded_inference.py`) optimized for high-throughput scenarios, running predictions and logging in separate threads to achieve minimal latency.
- **FastAPI Backend**: A ready-to-deploy backend (`api.py`) for serving predictions over HTTP.
- **Streamlit Web App**: An interactive GUI (`app.py`) for local testing and visualization of individual bottle caps.

## Installation

1. Clone the repository.
2. Create and activate a virtual environment.
3. Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### 1. Training the Model

To train the model and search for optimal hyperparameters using Optuna:
```bash
python train.py --data-root dataset --tune --n-trials 20
```

To skip tuning and use default hyperparameters:
```bash
python train.py --data-root dataset --skip-tune
```
Checkpoints will be saved in the `outputs/` directory.

### 2. High-Speed Inference (PLC/Industrial)

For industrial deployment where maximum throughput is critical, use the threaded inference pipeline:
```bash
python threaded_inference.py --image-dir dataset/test/bad --checkpoint outputs/best_model.pt
```
Results are instantly printed to the console and asynchronously logged to a CSV file.

### 3. Running the FastAPI Server

To run the REST API:
```bash
uvicorn api:app --reload --host 0.0.0.0 --port 8000
```
Then send a POST request with an image to `http://127.0.0.1:8000/predict`.

### 4. Running the Streamlit App

For an interactive web interface:
```bash
streamlit run app.py
```
This will open a web application where you can upload bottle cap images and see the inspection results instantly.

## Project Structure

- `src/`: Core source code including model definitions, data loaders, and inference utilities.
- `dataset/`: Training, validation, and test images (not tracked in Git).
- `outputs/`: Saved checkpoints and evaluation reports.
- `saved_results/`: Inference logs and API metrics.
