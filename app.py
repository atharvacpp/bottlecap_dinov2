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
from matplotlib import cm

from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.inference import (
    compute_anomaly_score,
    load_model_from_checkpoint,
    overlay_heatmap,
    preprocess_image,
)
from src.utils.device import configure_cuda_runtime, format_device_label, resolve_device
from src.vision import (
    ZoneThresholds,
    compute_anomaly_statistics,
    detect_bottle_cap,
    draw_detected_cap,
    image_to_rgb_array,
)

DEFAULT_CHECKPOINT = ROOT / "outputs" / "best_model.pt"
DEFAULT_ZONE_THRESHOLDS = ZoneThresholds()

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
        st.subheader("Zone thresholds")
        st.caption("Scores are on a 0–100 scale. A zone fails when its score ≥ threshold.")
        inner_thresh = st.slider(
            "Inner — text / logo",
            min_value=0.0,
            max_value=100.0,
            value=float(DEFAULT_ZONE_THRESHOLDS.inner),
            step=1.0,
        )
        middle_thresh = st.slider(
            "Middle — shoulder",
            min_value=0.0,
            max_value=100.0,
            value=float(DEFAULT_ZONE_THRESHOLDS.middle),
            step=1.0,
        )
        outer_thresh = st.slider(
            "Outer — lip / edge",
            min_value=0.0,
            max_value=100.0,
            value=float(DEFAULT_ZONE_THRESHOLDS.outer),
            step=1.0,
        )
        zone_thresholds = ZoneThresholds(
            inner=inner_thresh,
            middle=middle_thresh,
            outer=outer_thresh,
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
            "Place your trained weights at `outputs/best_model.pt` or update the path in the sidebar."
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

    image = Image.open(uploaded).convert("RGB")
    rgb = image_to_rgb_array(image)

    try:
        cap = detect_bottle_cap(rgb)
    except Exception as exc:
        st.error(f"Cap detection failed: {exc}")
        return

    radius = cap.radius if cap is not None else 0
    st.metric("Detected Cap Radius", f"{radius} pixels")

    if radius <= 0:
        st.warning("No bottle cap detected. Please upload a clear photo with the cap visible.")
        st.image(image, width="stretch", caption="Uploaded image (no cap detected)")
        return

    annotated = draw_detected_cap(rgb, cap.center, cap.radius)

    with st.spinner("Analyzing cap quality..."):
        tensor = preprocess_image(image, config)

        # Time ONLY the model inference — not preprocessing
        if device.type == "cuda":
            torch.cuda.synchronize()
        start_time = time.perf_counter()

        with torch.inference_mode():
            score, anomaly_map = compute_anomaly_score(
                model,
                tensor,
                device,
                max_ratio=config.max_ratio,
            )

        zone_stats = compute_anomaly_statistics(
            anomaly_map,
            center=cap.center,
            radius=cap.radius,
            image_size=(rgb.shape[1], rgb.shape[0]),
            thresholds=zone_thresholds,
            top_ratio=0.05,
        )

        if device.type == "cuda":
            torch.cuda.synchronize()
        inference_time = time.perf_counter() - start_time

    is_defective = zone_stats.is_defective
    st.subheader("Inspection Result")
    if is_defective:
        st.markdown(
            '<div class="bad-result">❌ DEFECTIVE CAP (Zone threshold exceeded)</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown('<div class="good-result">✅ GOOD CAP</div>', unsafe_allow_html=True)

    st.markdown(
        f'<div class="score-debug">Inference time: <b>{inference_time * 1000:.1f} ms</b> &nbsp;|&nbsp; '
        f"Global score (ref): <b>{score:.4f}</b></div>",
        unsafe_allow_html=True,
    )

    st.subheader("Zone thresholds")
    thresh_cols = st.columns(3)
    threshold_rows = [
        ("Inner — text / logo", zone_stats.inner_threshold),
        ("Middle — shoulder", zone_stats.middle_threshold),
        ("Outer — lip / edge", zone_stats.outer_threshold),
    ]
    for col, (label, thresh) in zip(thresh_cols, threshold_rows):
        with col:
            st.metric(label, f"{thresh:.0f}")

    st.subheader("Zone scores")
    zone_cols = st.columns(3)
    zones = [
        ("Inner", zone_stats.inner_score, zone_stats.inner_passed),
        ("Middle", zone_stats.middle_score, zone_stats.middle_passed),
        ("Outer", zone_stats.outer_score, zone_stats.outer_passed),
    ]
    for col, (name, zscore, passed) in zip(zone_cols, zones):
        with col:
            st.metric(f"{name} score", f"{zscore:.1f}")
            status = "✅ Pass" if passed else "❌ Fail"
            st.caption(status)

    heatmap_np = anomaly_map.squeeze().cpu().numpy()
    overlay = overlay_heatmap(image, heatmap_np)
    hm_norm = heatmap_np.astype("float32")
    hm_norm = (hm_norm - hm_norm.min()) / (hm_norm.max() - hm_norm.min() + 1e-8)
    heatmap_rgb = (cm.jet(hm_norm)[..., :3] * 255).astype("uint8")
    heatmap_display = Image.fromarray(heatmap_rgb).resize(image.size, Image.BILINEAR)

    st.subheader("Anomaly heatmaps")
    heatmap_cols = st.columns(3)
    with heatmap_cols[0]:
        st.image(
            annotated,
            width="stretch",
            caption=f"Detected cap (center={cap.center}, radius={cap.radius}px)",
        )
    with heatmap_cols[1]:
        st.image(heatmap_display, width="stretch", caption="Anomaly heatmap")
    with heatmap_cols[2]:
        st.image(overlay, width="stretch", caption="Heatmap overlay")

    with st.expander("Debug details"):
        st.write(
            {
                "overall_status": zone_stats.status,
                "global_anomaly_score": float(score),
                "inference_time_ms": round(inference_time * 1000, 2),
                "cap_center": cap.center,
                "cap_radius_px": cap.radius,
                "zone_thresholds": zone_thresholds.as_dict(),
                "zone_statistics": zone_stats.to_dict(),
                "max_ratio": config.max_ratio,
                "image_size": config.image_size,
                "crop_size": config.crop_size,
                "encoder": config.encoder_name,
                "device": str(device),
            }
        )


if __name__ == "__main__":
    main()
