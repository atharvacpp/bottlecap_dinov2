"""GPU device selection and CUDA runtime configuration."""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)


def resolve_device(device: str | torch.device | None = None, require_cuda: bool = True) -> torch.device:
    """Return a CUDA device; raise if GPU is required but unavailable."""
    if device is not None:
        resolved = torch.device(device)
    elif require_cuda:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA GPU is required but not available. Install a CUDA-enabled PyTorch build "
                "(https://pytorch.org/get-started/locally/) and verify with:\n"
                '  python -c "import torch; print(torch.cuda.is_available())"'
            )
        resolved = torch.device("cuda:0")
    else:
        resolved = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if require_cuda and resolved.type != "cuda":
        raise RuntimeError(f"Expected a CUDA device, got '{resolved}'.")
    return resolved


def configure_cuda_runtime(*, benchmark: bool = True) -> None:
    """Enable GPU performance settings for training/inference."""
    if not torch.cuda.is_available():
        return
    torch.backends.cudnn.benchmark = benchmark
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def format_device_label(device: torch.device) -> str:
    if device.type == "cuda":
        index = device.index if device.index is not None else 0
        return f"GPU — {torch.cuda.get_device_name(index)}"
    return "CPU"


def log_device_info(device: torch.device) -> None:
    if device.type != "cuda":
        logger.info("Using device: %s", device)
        return
    index = device.index if device.index is not None else 0
    props = torch.cuda.get_device_properties(index)
    logger.info(
        "Using GPU: %s (%s) — %.1f GB VRAM",
        props.name,
        device,
        props.total_memory / (1024**3),
    )
