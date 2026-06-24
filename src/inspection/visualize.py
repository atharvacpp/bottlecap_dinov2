"""Matplotlib helpers for anomaly heatmap visualization."""

from __future__ import annotations

from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from src.vision.cap_detection import draw_detected_cap, image_to_rgb_array
from src.vision.zone_scoring import ZoneAnomalyStatistics

from .result import InspectionResult


def print_zone_thresholds(stats: ZoneAnomalyStatistics) -> None:
    """Print each zone score and threshold on separate lines."""
    print(f"Overall status: {stats.status}")
    print(f"  Inner threshold:  {stats.inner_threshold:.0f}  |  score: {stats.inner_score:.1f}  |  {'PASS' if stats.inner_passed else 'FAIL'}")
    print(f"  Middle threshold: {stats.middle_threshold:.0f}  |  score: {stats.middle_score:.1f}  |  {'PASS' if stats.middle_passed else 'FAIL'}")
    print(f"  Outer threshold:  {stats.outer_threshold:.0f}  |  score: {stats.outer_score:.1f}  |  {'PASS' if stats.outer_passed else 'FAIL'}")


def plot_zone_thresholds(
    stats: ZoneAnomalyStatistics,
    figsize: tuple[float, float] = (9, 3),
) -> Figure:
    """Bar chart comparing each zone score against its own threshold."""
    names = ["Inner", "Middle", "Outer"]
    scores = [stats.inner_score, stats.middle_score, stats.outer_score]
    thresholds = [stats.inner_threshold, stats.middle_threshold, stats.outer_threshold]
    passed = [stats.inner_passed, stats.middle_passed, stats.outer_passed]
    colors = ["#1b8a3e" if ok else "#c0392b" for ok in passed]

    fig, ax = plt.subplots(figsize=figsize)
    x = np.arange(len(names))
    bars = ax.bar(x, scores, color=colors, alpha=0.85, width=0.55, label="Zone score")
    for i, (score, thresh) in enumerate(zip(scores, thresholds)):
        ax.hlines(thresh, i - 0.28, i + 0.28, colors="#333333", linewidth=2)
        ax.text(i, thresh + 1.5, f"thr={thresh:.0f}", ha="center", va="bottom", fontsize=9)
        ax.text(i, max(score, thresh) + 6, f"{score:.1f}", ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_xticks(x, names)
    ax.set_ylabel("Score (0–100)")
    ax.set_ylim(0, max(max(scores), max(thresholds)) * 1.25 + 5)
    ax.set_title(f"Zone scores vs thresholds — {stats.status}")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    return fig


def plot_inspection(
    result: InspectionResult,
    figsize: tuple[float, float] = (14, 4),
    *,
    cap_center: tuple[int, int] | None = None,
    cap_radius: int | None = None,
    zone_stats: ZoneAnomalyStatistics | None = None,
) -> Figure:
    """Show cap detection overlay, heatmap, and anomaly overlay for one image."""
    color = "#c0392b" if result.is_bad else "#1b8a3e"
    if zone_stats is not None:
        color = "#c0392b" if zone_stats.is_defective else "#1b8a3e"

    fig, axes = plt.subplots(1, 3, figsize=figsize)
    title = result.summary()
    if zone_stats is not None:
        title = f"{result.path.name} | {zone_stats.status} | {result.inference_ms:.1f} ms"
    fig.suptitle(title, fontsize=12, fontweight="bold", color=color)

    if cap_radius is not None and cap_radius > 0 and cap_center is not None:
        original_view = draw_detected_cap(result.image, cap_center, cap_radius)
        original_title = f"Detected cap (radius={cap_radius}px)"
    else:
        original_view = image_to_rgb_array(result.image)
        original_title = "Original (no cap detected)" if cap_radius == 0 else "Original"

    axes[0].imshow(original_view)
    axes[0].set_title(original_title)
    axes[0].axis("off")

    axes[1].imshow(result.heatmap, cmap="jet")
    axes[1].set_title("Anomaly heatmap")
    axes[1].axis("off")

    axes[2].imshow(result.overlay)
    axes[2].set_title("Overlay")
    axes[2].axis("off")

    plt.tight_layout()
    return fig


def plot_inspections(results: Sequence[InspectionResult], figsize: tuple[float, float] = (14, 4)) -> None:
    """Plot each inspection result in sequence."""
    for result in results:
        plot_inspection(result, figsize=figsize)
        plt.show()
