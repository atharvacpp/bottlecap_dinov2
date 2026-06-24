"""CapInspector — load a trained model and run single-threaded inspection."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch
from PIL import Image

from src.inference import (
    InferenceConfig,
    collect_images,
    inspect_image,
    load_default_threshold,
    load_model_from_checkpoint,
)
from src.utils.device import configure_cuda_runtime, resolve_device

from .result import InspectionResult


class CapInspector:
    """
    Load a trained Dinomaly checkpoint and inspect bottle-cap images.

    Example (notebook):
        inspector = CapInspector("outputs/best_model.pt")
        result = inspector.inspect("dataset/test/bad/scratch (1).jpg")
        plot_inspection(result)
    """

    def __init__(
        self,
        checkpoint_path: str | Path = "outputs/best_model.pt",
        threshold: float | None = None,
        device: str | torch.device | None = None,
        require_cuda: bool = False,
    ) -> None:
        configure_cuda_runtime(benchmark=True)
        self.device = resolve_device(device, require_cuda=require_cuda)
        self.checkpoint_path = Path(checkpoint_path)
        self.model, self.config = load_model_from_checkpoint(
            self.checkpoint_path, device=self.device, require_cuda=require_cuda
        )
        self.threshold = (
            threshold
            if threshold is not None
            else load_default_threshold(self.checkpoint_path.parent, default=0.5)
        )

    def inspect(self, image: str | Path | Image.Image) -> InspectionResult:
        """Run inference on one image path or PIL image."""
        if isinstance(image, Image.Image):
            return self._inspect_pil(image, source_name="uploaded_image")

        raw = inspect_image(
            self.model,
            self.config,
            self.device,
            Path(image),
            threshold=self.threshold,
        )
        return InspectionResult(**raw)

    def inspect_many(self, images: Sequence[str | Path | Image.Image]) -> list[InspectionResult]:
        return [self.inspect(path) for path in images]

    def inspect_folder(self, folder: str | Path, limit: int | None = None) -> list[InspectionResult]:
        paths = collect_images(folder, limit=limit)
        if not paths:
            raise FileNotFoundError(f"No images found in {folder}")
        return self.inspect_many(paths)

    def _inspect_pil(self, pil_image: Image.Image, source_name: str = "image") -> InspectionResult:
        import time

        from src.inference import compute_anomaly_score, overlay_heatmap, preprocess_image

        pil_image = pil_image.convert("RGB")
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        tensor = preprocess_image(pil_image, self.config)
        score, heatmap = compute_anomaly_score(
            self.model, tensor, self.device, max_ratio=self.config.max_ratio
        )

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        inference_ms = (time.perf_counter() - t0) * 1000.0

        heatmap_np = heatmap.numpy()
        label = "BAD" if score >= self.threshold else "GOOD"
        return InspectionResult(
            path=Path(source_name),
            label=label,
            score=score,
            threshold=self.threshold,
            inference_ms=inference_ms,
            image=pil_image,
            heatmap=heatmap_np,
            overlay=overlay_heatmap(pil_image, heatmap_np),
        )
