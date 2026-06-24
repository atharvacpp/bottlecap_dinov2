"""
Zone-wise anomaly scoring for bottle caps.

Divides the cap into three concentric rings (inner / middle / outer) using
NumPy masks derived from the Hough-circle center and radius, then scores each
zone independently with top-k-mean pooling before applying per-zone thresholds.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np
import torch


@dataclass(frozen=True)
class ZoneThresholds:
    """Per-zone anomaly thresholds on a 0–100 display scale (calibrate on validation data)."""

    inner: float = 40.0
    middle: float = 55.0
    outer: float = 85.0

    def as_dict(self) -> dict[str, float]:
        return {"inner": self.inner, "middle": self.middle, "outer": self.outer}

    @classmethod
    def from_dict(cls, data: dict[str, float]) -> ZoneThresholds:
        """Build from a mapping, e.g. ``{\"inner\": 42, \"middle\": 58, \"outer\": 90}``."""
        return cls(
            inner=float(data.get("inner", 40.0)),
            middle=float(data.get("middle", 55.0)),
            outer=float(data.get("outer", 85.0)),
        )


@dataclass
class ZoneAnomalyStatistics:
    """Result of zone-wise anomaly evaluation for one cap."""

    status: str
    inner_score: float
    middle_score: float
    outer_score: float
    inner_threshold: float
    middle_threshold: float
    outer_threshold: float
    inner_passed: bool
    middle_passed: bool
    outer_passed: bool
    inner_score_raw: float
    middle_score_raw: float
    outer_score_raw: float

    @property
    def is_defective(self) -> bool:
        return self.status == "Defective"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _to_numpy_map(anomaly_map: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(anomaly_map, torch.Tensor):
        array = anomaly_map.detach().cpu().numpy()
    else:
        array = np.asarray(anomaly_map, dtype=np.float32)
    return np.squeeze(array).astype(np.float32, copy=False)


def _resize_map_to_image(
    anomaly_map: np.ndarray,
    image_size: tuple[int, int],
) -> np.ndarray:
    """Resize heatmap (H, W) to match original image (width, height)."""
    img_w, img_h = image_size
    map_h, map_w = anomaly_map.shape[:2]
    if (map_h, map_w) == (img_h, img_w):
        return anomaly_map
    return cv2.resize(anomaly_map, (img_w, img_h), interpolation=cv2.INTER_LINEAR)


def create_cap_zone_masks(
    height: int,
    width: int,
    center: tuple[float, float],
    radius: float,
) -> dict[str, np.ndarray]:
    """
    Build three concentric boolean masks from the cap center and radius.

    Zones (by radial distance from center):
      - inner:  0% – 80%  (text / logo)
      - middle: 80% – 90% (shoulder)
      - outer:  90% – 100% (lip / edge)
    """
    if radius <= 0:
        empty = np.zeros((height, width), dtype=bool)
        return {"inner": empty.copy(), "middle": empty.copy(), "outer": empty.copy()}

    yy, xx = np.ogrid[:height, :width]
    distance = np.sqrt((xx - center[0]) ** 2 + (yy - center[1]) ** 2)
    r = float(radius)

    inner = distance <= 0.80 * r
    middle = (distance > 0.80 * r) & (distance <= 0.90 * r)
    outer = (distance > 0.90 * r) & (distance <= 1.00 * r)
    return {"inner": inner, "middle": middle, "outer": outer}


def top_k_mean(values: np.ndarray, top_ratio: float = 0.05) -> float:
    """
    Mean of the hottest ``top_ratio`` fraction of values (default top 5%).

    Matches the pooling strategy used for global Dinomaly image scores.
    """
    flat = np.asarray(values, dtype=np.float32).ravel()
    if flat.size == 0:
        return 0.0
    if top_ratio <= 0:
        return float(flat.max())
    k = max(1, int(flat.size * top_ratio))
    top_values = np.partition(flat, -k)[-k:]
    return float(top_values.mean())


def _zone_score(anomaly_map: np.ndarray, mask: np.ndarray, top_ratio: float) -> float:
    if not np.any(mask):
        return 0.0
    return top_k_mean(anomaly_map[mask], top_ratio=top_ratio)


def compute_anomaly_statistics(
    anomaly_map: np.ndarray | torch.Tensor,
    center: tuple[int, int],
    radius: int,
    *,
    image_size: tuple[int, int] | None = None,
    thresholds: ZoneThresholds | None = None,
    top_ratio: float = 0.05,
    score_scale: float = 100.0,
) -> ZoneAnomalyStatistics:
    """
    Score three cap zones independently and decide overall Good / Defective.

    Args:
        anomaly_map: 2-D raw anomaly heatmap (e.g. from ``compute_anomaly_score``).
        center: Cap center ``(x, y)`` in original image pixel coordinates.
        radius: Cap radius in original image pixels (0 if detection failed).
        image_size: ``(width, height)`` of the source image. When provided, the
            heatmap is resized to this size so masks align with Hough detection.
        thresholds: Per-zone limits on the 0–100 display scale.
        top_ratio: Fraction of hottest pixels averaged per zone (default 5%).
        score_scale: Multiplier applied to raw 0–1 scores before thresholding.

    Returns:
        ZoneAnomalyStatistics with overall status, per-zone scores, thresholds,
        and pass/fail flags. A zone **passes** when its score is below its threshold.
        The cap is **Defective** if any zone fails.
    """
    thresholds = thresholds or ZoneThresholds()
    heatmap = _to_numpy_map(anomaly_map)

    if image_size is not None:
        heatmap = _resize_map_to_image(heatmap, image_size)

    height, width = heatmap.shape[:2]
    masks = create_cap_zone_masks(height, width, center=center, radius=radius)

    inner_raw = _zone_score(heatmap, masks["inner"], top_ratio)
    middle_raw = _zone_score(heatmap, masks["middle"], top_ratio)
    outer_raw = _zone_score(heatmap, masks["outer"], top_ratio)

    inner_score = inner_raw * score_scale
    middle_score = middle_raw * score_scale
    outer_score = outer_raw * score_scale

    inner_passed = inner_score < thresholds.inner
    middle_passed = middle_score < thresholds.middle
    outer_passed = outer_score < thresholds.outer

    status = "Good" if (inner_passed and middle_passed and outer_passed) else "Defective"

    return ZoneAnomalyStatistics(
        status=status,
        inner_score=inner_score,
        middle_score=middle_score,
        outer_score=outer_score,
        inner_threshold=thresholds.inner,
        middle_threshold=thresholds.middle,
        outer_threshold=thresholds.outer,
        inner_passed=inner_passed,
        middle_passed=middle_passed,
        outer_passed=outer_passed,
        inner_score_raw=inner_raw,
        middle_score_raw=middle_raw,
        outer_score_raw=outer_raw,
    )
