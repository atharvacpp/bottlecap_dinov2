"""Load checkpoints and run single-image inference."""

from __future__ import annotations

import re
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image

from src.data.dataset import get_dinov2_transforms
from src.models.dinomaly import build_dinomaly_model
from src.utils.device import resolve_device
from src.utils.metrics import cal_anomaly_maps, get_gaussian_kernel


@dataclass
class InferenceConfig:
    encoder_name: str = "dinov2_vits14"
    bottleneck_hidden_ratio: int = 4
    bottleneck_dropout: float = 0.2
    decoder_depth: int = 8
    target_layer_start: int = 2
    target_layer_count: int = 8
    use_context_recentering: bool = False
    image_size: int = 224
    crop_size: int = 224
    max_ratio: float = 0.01

    @property
    def target_layers(self) -> list[int]:
        return list(range(self.target_layer_start, self.target_layer_start + self.target_layer_count))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "InferenceConfig":
        field_names = {f.name for f in fields(cls)}
        filtered = {key: value for key, value in data.items() if key in field_names}
        return cls(**filtered)


def load_model_from_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device | None = None,
    require_cuda: bool = False,
) -> tuple[torch.nn.Module, InferenceConfig]:
    """Load Dinomaly weights from a .pt/.pth checkpoint."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    device = resolve_device(device, require_cuda=require_cuda)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        config = InferenceConfig.from_dict(checkpoint.get("config", {}))
    elif isinstance(checkpoint, dict):
        state_dict = checkpoint
        config = InferenceConfig()
    else:
        raise ValueError(f"Unsupported checkpoint format: {checkpoint_path}")

    model = build_dinomaly_model(
        encoder_name=config.encoder_name,
        target_layers=config.target_layers,
        bottleneck_hidden_ratio=config.bottleneck_hidden_ratio,
        bottleneck_dropout=config.bottleneck_dropout,
        decoder_depth=config.decoder_depth,
        use_context_recentering=config.use_context_recentering,
        device=device,
    )
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    model.bottleneck.to(device)
    model.decoder.to(device)
    return model, config


def load_default_threshold(outputs_dir: str | Path = "outputs", default: float = 0.5) -> float:
    """Read optimal threshold from a training evaluation report, if available."""
    outputs_dir = Path(outputs_dir)
    for report_name in ("evaluation_val.txt", "evaluation_test.txt"):
        report_path = outputs_dir / report_name
        if not report_path.exists():
            continue
        text = report_path.read_text(encoding="utf-8")
        match = re.search(r"Optimal threshold:\s+([0-9.]+)", text)
        if match:
            return float(match.group(1))
    return default


def preprocess_image(image: Image.Image, config: InferenceConfig) -> torch.Tensor:
    """Apply the same DINOv2 preprocessing used during training."""
    transform = get_dinov2_transforms(image_size=config.image_size, crop_size=config.crop_size)
    tensor = transform(image.convert("RGB"))
    return tensor.unsqueeze(0)


@torch.no_grad()
def compute_anomaly_score(
    model: torch.nn.Module,
    image_tensor: torch.Tensor,
    device: torch.device,
    max_ratio: float = 0.01,
) -> tuple[float, torch.Tensor]:
    """
    Run inference and return (image-level anomaly score, anomaly heatmap).

    Higher score means more anomalous (matches training evaluation).
    """
    model.eval()
    image_tensor = image_tensor.to(device, non_blocking=True)
    encoder_features, decoder_features = model(image_tensor)
    anomaly_map, _ = cal_anomaly_maps(encoder_features, decoder_features, out_size=image_tensor.shape[-1])
    anomaly_map = F.interpolate(anomaly_map, size=256, mode="bilinear", align_corners=False)

    gaussian_kernel = get_gaussian_kernel(kernel_size=5, sigma=4.0).to(device)
    anomaly_map = F.conv2d(anomaly_map, gaussian_kernel, padding=2, groups=1)

    flat_map = anomaly_map.flatten(1)
    if max_ratio <= 0:
        score = float(torch.max(flat_map, dim=1)[0].item())
    else:
        top_k = max(1, int(flat_map.shape[1] * max_ratio))
        score = float(torch.sort(flat_map, dim=1, descending=True)[0][:, :top_k].mean(dim=1).item())

    return score, anomaly_map.squeeze().cpu()
