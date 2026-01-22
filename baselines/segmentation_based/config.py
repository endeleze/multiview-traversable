"""
Unified configuration for Florence-2 + SAM2 floor detection.

All parameters are loaded from config.yaml to avoid duplication.
"""

from dataclasses import dataclass, field
from typing import List, Optional
from pathlib import Path


@dataclass
class FloorDetectorConfig:
    """
    Configuration for Florence-2 + SAM2 floor detection.
    
    This is the SINGLE source of configuration. All parameters should be
    defined in config.yaml and loaded through this class.
    """
    
    # ============================================================
    # Model Paths
    # ============================================================
    florence_model: str = "microsoft/Florence-2-large"
    sam2_checkpoint: str = "checkpoints/sam2.1_hiera_large.pt"
    sam2_config: str = "configs/sam2.1/sam2.1_hiera_l.yaml"
    
    # ============================================================
    # Detection Parameters
    # ============================================================
    prompt: str = "walkable floor area"
    box_threshold: float = 0.35
    min_box_area: int = 2000
    
    # ============================================================
    # Keyword Filtering
    # ============================================================
    negative_keywords: List[str] = field(default_factory=lambda: [
        # Structural
        "wall", "ceiling", "roof", "sky", "skylight", "beam", "column",
        # Openings
        "door", "window", "curtain", "blind", "glass", "frame",
        # Lighting (critical for ceiling detection)
        "lamp", "light", "lighting", "chandelier", "fixture", "bulb",
        "spotlight", "downlight", "led", "fluorescent",
        # Furniture
        "furniture", "table", "chair", "sofa", "cabinet", "shelf", "desk", "bed",
        # Decorations
        "decoration", "picture", "painting", "artwork", "mirror", "plant",
        # People
        "person", "people", "human", "man", "woman", "child",
        # HVAC
        "vent", "grill", "diffuser", "duct", "sprinkler", "detector", "sensor",
    ])
    
    required_floor_keywords: List[str] = field(default_factory=lambda: [
        "floor", "ground", "walkable", "walking", "surface",
        "tile", "wood", "flooring", "carpet", "rug"
    ])
    
    # ============================================================
    # Geometric Filtering
    # ============================================================
    enable_position_filter: bool = True
    min_vertical_position: float = 0.40  # Floor should be in lower 60%
    max_vertical_position: float = 0.95  # But not at very bottom
    min_aspect_ratio: float = 1.2        # Floor is usually wide
    min_width_ratio: float = 0.30        # Minimum width span
    
    # ============================================================
    # Strict Mode (Global Validation)
    # ============================================================
    enable_strict_mode: bool = True
    max_coverage_ratio: float = 0.85     # Max 85% of image can be floor
    min_bottom_coverage: float = 0.15    # At least 15% in bottom 20%
    
    # ============================================================
    # Device and Misc
    # ============================================================
    device: str = "cuda"
    verbose: bool = False
    
    def __post_init__(self):
        """Validate configuration."""
        if not (0 <= self.box_threshold <= 1):
            raise ValueError(f"box_threshold must be in [0,1], got {self.box_threshold}")
        if self.min_box_area < 0:
            raise ValueError(f"min_box_area must be non-negative, got {self.min_box_area}")
        if not (0 <= self.min_vertical_position <= 1):
            raise ValueError(f"min_vertical_position must be in [0,1]")
        if not (0 <= self.max_vertical_position <= 1):
            raise ValueError(f"max_vertical_position must be in [0,1]")
        if self.min_vertical_position >= self.max_vertical_position:
            raise ValueError("min_vertical_position must be < max_vertical_position")
    
    @classmethod
    def from_dict(cls, config_dict: dict) -> 'FloorDetectorConfig':
        """
        Create config from dictionary (e.g., loaded from YAML).
        
        Example:
            config_dict = yaml.safe_load(open('config.yaml'))
            baseline_config = config_dict['baselines']['florence2_sam2']
            cfg = FloorDetectorConfig.from_dict(baseline_config)
        """
        # Only use keys that match our dataclass fields
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_dict = {k: v for k, v in config_dict.items() if k in valid_keys}
        return cls(**filtered_dict)
    
    @classmethod
    def from_yaml(cls, yaml_path: Path, baseline_name: str = "florence2_sam2") -> 'FloorDetectorConfig':
        """
        Load config directly from YAML file.
        
        Args:
            yaml_path: Path to config.yaml
            baseline_name: Name under baselines section
        
        Example:
            cfg = FloorDetectorConfig.from_yaml('config.yaml')
        """
        import yaml
        with open(yaml_path) as f:
            data = yaml.safe_load(f)
        
        baseline_config = data.get('baselines', {}).get(baseline_name, {})
        return cls.from_dict(baseline_config)
    
    def to_dict(self) -> dict:
        """Export config as dictionary."""
        from dataclasses import asdict
        return asdict(self)
    
    def summary(self) -> str:
        """Get human-readable summary of key settings."""
        lines = [
            "FloorDetectorConfig Summary:",
            f"  Model: {self.florence_model}",
            f"  Detection threshold: {self.box_threshold}",
            f"  Min box area: {self.min_box_area}",
            f"  Negative keywords: {len(self.negative_keywords)} terms",
            f"  Geometric filtering: {'enabled' if self.enable_position_filter else 'disabled'}",
            f"  Strict mode: {'enabled' if self.enable_strict_mode else 'disabled'}",
            f"  Device: {self.device}",
        ]
        return "\n".join(lines)


# ============================================================
# Legacy Support (for backward compatibility)
# ============================================================

# Alias for backward compatibility
WalkableFloorConfig = FloorDetectorConfig


if __name__ == "__main__":
    # Example usage
    cfg = FloorDetectorConfig()
    print(cfg.summary())
    print("\nConfig dict:")
    print(cfg.to_dict())
