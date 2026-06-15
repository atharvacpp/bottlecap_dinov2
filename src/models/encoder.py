"""DINOv2 encoder loader."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.utils.device import resolve_device


def load_dinov2_encoder(
    encoder_name: str = "dinov2_vits14",
    device: torch.device | None = None,
) -> nn.Module:
    """Load a frozen DINOv2 backbone via torch.hub and place it on GPU."""
    hub_models = {
        "dinov2_vits14_reg": "dinov2_vits14_reg",
        "dinov2_vitb14_reg": "dinov2_vitb14_reg",
        "dinov2_vitl14_reg": "dinov2_vitl14_reg",
        "dinov2_vits14": "dinov2_vits14",
        "dinov2_vitb14": "dinov2_vitb14",
        "dinov2_vitl14": "dinov2_vitl14",
    }
    if encoder_name not in hub_models:
        raise ValueError(f"Unsupported encoder '{encoder_name}'. Choose from {list(hub_models)}")

    if device is None:
        device = resolve_device(require_cuda=False)
    elif not isinstance(device, torch.device):
        device = torch.device(device)
    encoder = torch.hub.load("facebookresearch/dinov2", hub_models[encoder_name])
    encoder.eval()
    encoder.to(device)
    for param in encoder.parameters():
        param.requires_grad = False

    if not hasattr(encoder, "num_register_tokens"):
        encoder.num_register_tokens = 0
    return encoder


def get_encoder_config(encoder_name: str) -> dict[str, int | list[int]]:
    if "small" in encoder_name or "vits" in encoder_name:
        return {"embed_dim": 384, "num_heads": 6, "default_target_layers": list(range(2, 10))}
    if "large" in encoder_name or "vitl" in encoder_name:
        return {"embed_dim": 1024, "num_heads": 16, "default_target_layers": [4, 6, 8, 10, 12, 14, 16, 18]}
    return {"embed_dim": 768, "num_heads": 12, "default_target_layers": list(range(2, 10))}
