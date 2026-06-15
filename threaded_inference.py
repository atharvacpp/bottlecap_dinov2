#!/usr/bin/env python3
"""
Threaded Inference Pipeline for High-Speed Bottle Cap Inspection.

Architecture:
  - Thread 1 (_processing_loop): FAST defect prediction path.
    Runs the Dinomaly model on GPU, outputs GOOD/BAD label with
    isolated inference timing. Designed for sub-100ms PLC signaling.

  - Thread 2 (_logging_loop): Lightweight async logger.
    Receives results from Thread 1 via a bounded queue and logs
    them to a file without blocking the prediction thread.

Usage:
    python threaded_inference.py --image-dir dataset/test/bad
    python threaded_inference.py --image-dir dataset/test/bad --checkpoint outputs/best_model.pt
"""

from __future__ import annotations

import argparse
import logging
import queue
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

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
from src.utils.device import configure_cuda_runtime, resolve_device

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("pipeline")

IMAGE_EXTENSIONS = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.PNG", "*.JPG", "*.JPEG")


@dataclass
class PredictionResult:
    """Container for a single prediction passed between threads."""
    image_path: str
    label: str
    score: float
    inference_ms: float


def _processing_loop(
    image_paths: list[Path],
    checkpoint_path: Path,
    result_queue: queue.Queue,
    stop_event: threading.Event,
) -> None:
    """
    Thread 1 — The FAST Path (Prediction & Logic).

    Loads the model once, warms up the GPU, then processes every image
    as fast as possible. Only the model forward pass and score
    thresholding happen here — no OpenCV, no heatmap, no visualization.
    """
    # ---- Model Setup ----
    configure_cuda_runtime(benchmark=True)
    device = resolve_device(require_cuda=False)
    logger.info("[Thread 1] Loading model on %s ...", device)

    model, config = load_model_from_checkpoint(
        checkpoint_path, device=device, require_cuda=False,
    )
    threshold = load_default_threshold(ROOT / "outputs", default=0.5)
    logger.info("[Thread 1] Threshold: %.4f", threshold)

    # ---- GPU Warmup (first CUDA call is always slow) ----
    if device.type == "cuda":
        logger.info("[Thread 1] Warming up GPU ...")
        dummy = torch.randn(1, 3, config.image_size, config.image_size)
        with torch.autocast(device_type=device.type, dtype=torch.float16):
            _ = compute_anomaly_score(model, dummy, device, max_ratio=config.max_ratio)
        torch.cuda.synchronize()

    logger.info("[Thread 1] Ready — processing %d images.\n", len(image_paths))

    for path in image_paths:
        if stop_event.is_set():
            break

        pil_image = Image.open(path).convert("RGB")
        tensor = preprocess_image(pil_image, config)

        # ── START timed prediction ──────────────────────────────
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        with torch.autocast(device_type=device.type, dtype=torch.float16):
            score, _ = compute_anomaly_score(
                model, tensor, device, max_ratio=config.max_ratio,
            )

        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        # ── END timed prediction ────────────────────────────────

        inference_ms = (t1 - t0) * 1000.0
        label = "BAD" if score >= threshold else "GOOD"

        # Instant console output (simulates PLC signal)
        print(
            f"[Thread 1 - PREDICTION] "
            f"Exact Inference Time: {inference_ms:.2f} ms | "
            f"Score: {score:.4f} | Label: {label} | "
            f"File: {path.name}"
        )

        # Push result to logging thread — never block
        result = PredictionResult(
            image_path=str(path),
            label=label,
            score=score,
            inference_ms=inference_ms,
        )
        try:
            result_queue.put_nowait(result)
        except queue.Full:
            # Drop the oldest stale result and insert the newest
            try:
                result_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                result_queue.put_nowait(result)
            except queue.Full:
                pass

    logger.info("[Thread 1] Finished processing all images.")
    stop_event.set()


def _logging_loop(
    result_queue: queue.Queue,
    stop_event: threading.Event,
    log_path: Path | None = None,
) -> None:
    """
    Thread 2 — Lightweight Async Logger.

    Pulls prediction results from the queue and writes a structured
    log line. No heavy computation — just formatting and I/O.
    """
    log_file = None
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_file = open(log_path, "w", encoding="utf-8")
        log_file.write("image_path,label,score,inference_ms\n")

    logger.info("[Thread 2] Logger thread started.\n")

    processed = 0
    total_ms = 0.0

    while not stop_event.is_set() or not result_queue.empty():
        try:
            result: PredictionResult = result_queue.get(timeout=0.1)
        except queue.Empty:
            continue

        processed += 1
        total_ms += result.inference_ms

        print(
            f"[Thread 2 - LOGGER  ] "
            f"Logged #{processed:04d} | {result.label:4s} | "
            f"{result.inference_ms:.2f} ms | {Path(result.image_path).name}"
        )

        if log_file is not None:
            log_file.write(
                f"{result.image_path},{result.label},"
                f"{result.score:.6f},{result.inference_ms:.2f}\n"
            )
            log_file.flush()

    if log_file is not None:
        log_file.close()

    avg_ms = total_ms / max(processed, 1)
    print(
        f"\n{'=' * 60}\n"
        f"  Pipeline Summary\n"
        f"{'=' * 60}\n"
        f"  Total images processed : {processed}\n"
        f"  Avg inference time     : {avg_ms:.2f} ms\n"
        f"  Throughput             : {1000.0 / max(avg_ms, 0.01):.1f} images/sec\n"
        f"{'=' * 60}"
    )
    logger.info("[Thread 2] Logger thread exiting.")


def _collect_images(image_dir: Path) -> list[Path]:
    """Collect all image files from a directory."""
    paths: list[Path] = []
    for ext in IMAGE_EXTENSIONS:
        paths.extend(image_dir.glob(ext))
    return sorted(set(paths))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="High-Speed Threaded Inference Pipeline for Bottle Cap Inspection",
    )
    parser.add_argument(
        "--image-dir", type=str, default="dataset/test/bad",
        help="Directory containing test images",
    )
    parser.add_argument(
        "--checkpoint", type=str, default="outputs/best_model.pt",
        help="Path to best_model.pt",
    )
    parser.add_argument(
        "--log-file", type=str, default="outputs/inference_log.csv",
        help="Path to save CSV log of predictions",
    )
    args = parser.parse_args()

    image_dir = Path(args.image_dir)
    if not image_dir.exists():
        logger.error("Image directory not found: %s", image_dir)
        sys.exit(1)

    image_paths = _collect_images(image_dir)
    if not image_paths:
        logger.error("No images found in %s", image_dir)
        sys.exit(1)

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        logger.error("Checkpoint not found: %s", checkpoint_path)
        sys.exit(1)

    print(f"\nFound {len(image_paths)} images to process.\n")

    # Bounded queue — maxsize=3 prevents memory buildup
    result_queue: queue.Queue[PredictionResult] = queue.Queue(maxsize=3)
    stop_event = threading.Event()

    t1 = threading.Thread(
        target=_processing_loop,
        args=(image_paths, checkpoint_path, result_queue, stop_event),
        name="PredictionThread",
        daemon=True,
    )
    t2 = threading.Thread(
        target=_logging_loop,
        args=(result_queue, stop_event, Path(args.log_file)),
        name="LoggerThread",
        daemon=True,
    )

    # Start logger first so it's ready to receive
    t2.start()
    t1.start()

    t1.join()
    t2.join()

    print("\nPipeline finished successfully.")


if __name__ == "__main__":
    main()
