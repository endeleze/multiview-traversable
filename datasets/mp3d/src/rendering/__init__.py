"""
Rendering module for walkable mask generation.

Provides three backends:
1. PyTorch3D (GPU rasterization) - fastest, requires pytorch3d
2. Improved Open3D (CPU raycast) - fallback, no extra dependencies
3. Depth-based projection - uses ground truth depth, most accurate
"""

try:
    from .pytorch3d_renderer import WalkableMaskRenderer, PYTORCH3D_AVAILABLE
except ImportError:
    PYTORCH3D_AVAILABLE = False
    WalkableMaskRenderer = None

from .improved_raycast import ImprovedRaycastRenderer
from .depth_projection import DepthProjectionRenderer

__all__ = [
    "WalkableMaskRenderer",
    "ImprovedRaycastRenderer",
    "DepthProjectionRenderer",
    "PYTORCH3D_AVAILABLE",
]
