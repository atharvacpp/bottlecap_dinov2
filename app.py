"""
Bottle Cap Quality Inspector — Streamlit web app for Dinomaly inference.

Run locally:
    streamlit run app.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import streamlit as st
import torch

from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.inference import (
    compute_anomaly_score,
    load_default_threshold,
    load_model_from_checkpoint,
    preprocess_image,
)
from src.utils.device import configure_cuda_runtime, format_device_label, resolve_device

DEFAULT_CHECKPOINT = ROOT / "outputs" / "best_model.pt"
DEFAULT_THRESHOLD = load_default_threshold(ROOT / "outputs", default=0.5)

st.set_page_config(
    page_title="Bottle Cap Quality Inspector",
    page_icon="🧴",
    layout="centered",
)

st.markdown(
    """
    <style>
    .good-result {
        font-size: 2rem;
        font-weight: 700;
        color: #1b8a3e;
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #e8f7ed;
        text-align: center;
    }
    .bad-result {
        font-size: 2rem;
        font-weight: 700;
        color: #c0392b;
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #fdecea;
        text-align: center;
    }
    .score-debug {
        font-size: 1rem;
        color: #555;
        text-align: center;
        margin-top: 0.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading Dinomaly model (first run may download DINOv2 weights)...")
def get_model(checkpoint_path: str) -> tuple[torch.nn.Module, object, torch.device]:
    configure_cuda_runtime(benchmark=True)
    device = resolve_device(require_cuda=False)
    model, config = load_model_from_checkpoint(checkpoint_path, device=device, require_cuda=False)
    # GPU warmup — first CUDA call is always slow due to kernel JIT compilation
    if device.type == "cuda":
        dummy = torch.randn(1, 3, config.image_size, config.image_size)
        with torch.inference_mode():
            _ = compute_anomaly_score(model, dummy, device, max_ratio=config.max_ratio)
        torch.cuda.synchronize()
    return model, config, device


def main() -> None:
    st.title("Bottle Cap Quality Inspector")
    st.caption("Upload a bottle cap image to detect defects using your trained Dinomaly model.")

    with st.sidebar:
        st.header("Settings")
        checkpoint_input = st.text_input(
            "Model checkpoint path",
            value=str(DEFAULT_CHECKPOINT),
            help="Path to best_model.pt (or another .pt/.pth checkpoint from training).",
        )
        threshold = st.slider(
            "Anomaly threshold",
            min_value=0.0,
            max_value=1.0,
            value=float(DEFAULT_THRESHOLD),
            step=0.001,
            format="%.4f",
            help="Scores at or above this value are classified as BAD. "
            "Use the optimal threshold from your evaluation report.",
        )
        st.divider()
        device = resolve_device(require_cuda=False)
        st.info(f"Inference device: **{format_device_label(device)}**")
        if device.type == "cpu":
            st.caption(
                "Running on CPU. For GPU inference, activate the project venv and run: "
                "`.venv\\Scripts\\streamlit run app.py`"
            )

    checkpoint_path = Path(checkpoint_input)
    if not checkpoint_path.exists():
        st.warning(
            f"Checkpoint not found at `{checkpoint_path}`. "
            "Train the model first (`python train.py`) or update the path in the sidebar."
        )
        st.stop()

    try:
        model, config, device = get_model(str(checkpoint_path.resolve()))
    except Exception as exc:
        st.error(f"Failed to load model: {exc}")
        st.stop()

    uploaded = st.file_uploader(
        "Upload a bottle cap image",
        type=["png", "jpg", "jpeg"],
        help="Supported formats: PNG, JPG, JPEG",
    )

    if uploaded is None:
        st.info("Choose an image file to begin inspection.")
        return

    image = Image.open(uploaded)
    st.subheader("Uploaded Image")
    st.image(image, width="stretch")

    with st.spinner("Analyzing cap quality..."):
        tensor = preprocess_image(image, config)

        # Time ONLY the model inference — not preprocessing
        if device.type == "cuda":
            torch.cuda.synchronize()
        start_time = time.perf_counter()

        with torch.inference_mode():
            score, _ = compute_anomaly_score(
                model,
                tensor,
                device,
                max_ratio=config.max_ratio,
            )

        if device.type == "cuda":
            torch.cuda.synchronize()
        inference_time = time.perf_counter() - start_time

    is_bad = score >= threshold
    st.subheader("Inspection Result")
    if is_bad:
        st.markdown('<div class="bad-result">❌ BAD CAP (Defect Detected)</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="good-result">✅ GOOD CAP</div>', unsafe_allow_html=True)

    st.markdown(
        f'<div class="score-debug">Anomaly score: <b>{score:.6f}</b> &nbsp;|&nbsp; Threshold: <b>{threshold:.4f}</b> &nbsp;|&nbsp; Inference time: <b>{inference_time * 1000:.1f} ms</b></div>',
        unsafe_allow_html=True,
    )

    with st.expander("Debug details"):
        st.write(
            {
                "classification": "BAD" if is_bad else "GOOD",
                "anomaly_score": float(score),
                "threshold": float(threshold),
                "inference_time_ms": round(inference_time * 1000, 2),
                "max_ratio": config.max_ratio,
                "image_size": config.image_size,
                "crop_size": config.crop_size,
                "encoder": config.encoder_name,
                "device": str(device),
            }
        )


if __name__ == "__main__":
    main()
