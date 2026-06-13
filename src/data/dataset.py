"""Data loading for bottle-cap anomaly detection."""

from __future__ import annotations

import glob
from pathlib import Path
from typing import Literal

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_EXTENSIONS = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff", "*.webp", "*.PNG", "*.JPG", "*.JPEG")


def get_dinov2_transforms(image_size: int = 448, crop_size: int = 392):
    """Resize, center-crop, and normalize images for DINOv2."""
    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.CenterCrop(crop_size),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return transform


def _collect_images(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    paths: list[Path] = []
    for pattern in IMAGE_EXTENSIONS:
        paths.extend(folder.glob(pattern))
    return sorted(set(paths))


class BottleCapDataset(Dataset):
    """Train on good samples only; evaluate on good (0) and bad (1) samples."""

    def __init__(
        self,
        root: str | Path,
        split: Literal["train", "val", "test"],
        transform: transforms.Compose | None = None,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.transform = transform or get_dinov2_transforms()
        self.samples: list[tuple[Path, int]] = []
        self._load_samples()

    def _load_samples(self) -> None:
        split_dir = self.root / self.split
        if self.split == "train":
            good_paths = _collect_images(split_dir / "good")
            self.samples = [(path, 0) for path in good_paths]
        else:
            good_paths = _collect_images(split_dir / "good")
            bad_paths = _collect_images(split_dir / "bad")
            self.samples = [(path, 0) for path in good_paths] + [(path, 1) for path in bad_paths]

        if not self.samples:
            raise FileNotFoundError(
                f"No images found under {split_dir}. "
                f"Expected {'train/good' if self.split == 'train' else f'{self.split}/good and {self.split}/bad'}."
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, str]:
        path, label = self.samples[index]
        image = Image.open(path).convert("RGB")
        image = self.transform(image)
        return image, label, str(path)


def get_dataloaders(
    data_root: str | Path,
    batch_size: int = 16,
    num_workers: int = 4,
    image_size: int = 448,
    crop_size: int = 392,
    eval_split: Literal["val", "test"] = "val",
) -> tuple[DataLoader, DataLoader]:
    transform = get_dinov2_transforms(image_size=image_size, crop_size=crop_size)
    train_dataset = BottleCapDataset(data_root, split="train", transform=transform)
    eval_dataset = BottleCapDataset(data_root, split=eval_split, transform=transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=len(train_dataset) >= batch_size,
    )
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, eval_loader
