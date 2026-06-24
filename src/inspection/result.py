"""Structured result from a single cap inspection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass
class InspectionResult:
    path: Path
    label: str
    score: float
    threshold: float
    inference_ms: float
    image: Image.Image
    heatmap: np.ndarray
    overlay: np.ndarray

    @property
    def is_bad(self) -> bool:
        return self.label == "BAD"

    def summary(self) -> str:
        return (
            f"{self.path.name} | {self.label} | "
            f"score={self.score:.4f} | threshold={self.threshold:.4f} | "
            f"{self.inference_ms:.1f} ms"
        )
