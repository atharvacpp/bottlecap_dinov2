"""OpenCV utilities for bottle-cap localization."""

from .cap_detection import (
    CapCircle,
    CapNotDetectedError,
    detect_bottle_cap,
    detect_bottle_cap_or_raise,
    draw_detected_cap,
    image_to_rgb_array,
)
from .zone_scoring import (
    ZoneAnomalyStatistics,
    ZoneThresholds,
    compute_anomaly_statistics,
    create_cap_zone_masks,
    top_k_mean,
)

__all__ = [
    "CapCircle",
    "CapNotDetectedError",
    "ZoneAnomalyStatistics",
    "ZoneThresholds",
    "compute_anomaly_statistics",
    "create_cap_zone_masks",
    "detect_bottle_cap",
    "detect_bottle_cap_or_raise",
    "draw_detected_cap",
    "image_to_rgb_array",
    "top_k_mean",
]
