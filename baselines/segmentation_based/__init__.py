"""
Segmentation-based floor detection methods.

Refactored version with unified configuration and simplified structure.
"""

from .detector import FloorDetector
from .wrapper import Florence2SAM2Baseline
from .config import FloorDetectorConfig

# Backward compatibility aliases
Florence2SAM2Existing = Florence2SAM2Baseline
Florence2SAM2Method = Florence2SAM2Baseline

__all__ = [
    'FloorDetector',
    'Florence2SAM2Baseline',
    'Florence2SAM2Existing',
    'Florence2SAM2Method',
    'FloorDetectorConfig'
]

__version__ = "2.0.0-refactored"
