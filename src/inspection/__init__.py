"""High-level inspection API for notebooks and apps."""

from .inspector import CapInspector
from .result import InspectionResult
from .visualize import plot_inspection, plot_inspections, plot_zone_thresholds, print_zone_thresholds

__all__ = [
    "CapInspector",
    "InspectionResult",
    "plot_inspection",
    "plot_inspections",
    "plot_zone_thresholds",
    "print_zone_thresholds",
]
