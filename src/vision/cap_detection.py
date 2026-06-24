"""
Bottle-cap circle detection using OpenCV HoughCircles.

Designed for Streamlit uploads (NumPy RGB arrays) and Jupyter/PIL workflows.
"""

from __future__ import annotations

from dataclasses import dataclass

from pathlib import Path

import cv2
import numpy as np
from PIL import Image


class CapNotDetectedError(Exception):
    """Raised when HoughCircles cannot find a prominent bottle cap."""


@dataclass(frozen=True)
class CapCircle:
    """Detected bottle cap circle in pixel coordinates."""

    center: tuple[int, int]
    radius: int

    @property
    def x(self) -> int:
        return self.center[0]

    @property
    def y(self) -> int:
        return self.center[1]


def image_to_rgb_array(image: Image.Image | np.ndarray | str | Path) -> np.ndarray:
    """Convert a PIL image, file path, or array to an RGB uint8 NumPy array."""
    if isinstance(image, (str, Path)):
        return np.asarray(Image.open(image).convert("RGB"))
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"))
    array = np.asarray(image)
    if array.ndim == 2:
        return cv2.cvtColor(array, cv2.COLOR_GRAY2RGB)
    if array.ndim == 3 and array.shape[2] == 4:
        return array[:, :, :3]
    return array


def _to_grayscale_blurred(rgb: np.ndarray, blur_ksize: int = 9) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    ksize = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1
    return cv2.GaussianBlur(gray, (ksize, ksize), 2)


def detect_bottle_cap(
    image: np.ndarray,
    *,
    min_radius_ratio: float = 0.12,
    max_radius_ratio: float = 0.50,
    param1: int = 100,
    param2: int = 30,
    blur_ksize: int = 9,
) -> CapCircle | None:
    """
    Detect the single largest prominent circle (bottle cap) in an image.

    Args:
        image: RGB or grayscale NumPy array (H, W) or (H, W, 3/4).
        min_radius_ratio: Minimum cap radius as a fraction of min(height, width).
        max_radius_ratio: Maximum cap radius as a fraction of min(height, width).
        param1: Upper threshold passed to the Canny edge detector inside HoughCircles.
        param2: Accumulator threshold — lower values detect more circles (more false positives).

    Returns:
        CapCircle with integer (x, y) center and radius, or None if no cap is found.
    """
    rgb = image_to_rgb_array(image)
    height, width = rgb.shape[:2]
    short_side = min(height, width)

    gray = _to_grayscale_blurred(rgb, blur_ksize=blur_ksize)
    min_radius = max(8, int(short_side * min_radius_ratio))
    max_radius = max(min_radius + 1, int(short_side * max_radius_ratio))
    min_dist = max(20, int(short_side * 0.35))

    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=min_dist,
        param1=param1,
        param2=param2,
        minRadius=min_radius,
        maxRadius=max_radius,
    )

    if circles is None:
        return None

    # Pick the largest radius — most prominent cap in the frame.
    best = max(circles[0], key=lambda c: c[2])
    x, y, radius = best
    return CapCircle(center=(int(round(x)), int(round(y))), radius=int(round(radius)))


def detect_bottle_cap_or_raise(image: np.ndarray, **kwargs) -> CapCircle:
    """Like detect_bottle_cap, but raises CapNotDetectedError when no cap is found."""
    cap = detect_bottle_cap(image, **kwargs)
    if cap is None:
        raise CapNotDetectedError("No bottle cap detected in the uploaded image.")
    return cap


def draw_detected_cap(
    image: np.ndarray,
    center: tuple[int, int],
    radius: int,
    *,
    circle_color: tuple[int, int, int] = (46, 204, 113),
    center_color: tuple[int, int, int] = (231, 76, 60),
    circle_thickness: int = 3,
    center_radius: int = 6,
) -> np.ndarray:
    """
    Draw a bounding circle and center dot on a copy of the image.

    Args:
        image: RGB NumPy array.
        center: (x, y) pixel coordinates.
        radius: Cap radius in pixels.
        circle_color: RGB color for the outer circle.
        center_color: RGB color for the center marker.

    Returns:
        New RGB image with annotations (safe to pass to st.image or plt.imshow).
    """
    rgb = image_to_rgb_array(image).copy()
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    cv2.circle(bgr, center, radius, circle_color[::-1], circle_thickness, lineType=cv2.LINE_AA)
    cv2.circle(bgr, center, center_radius, center_color[::-1], thickness=-1, lineType=cv2.LINE_AA)

    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
