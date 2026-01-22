"""
Baseline wrapper for evaluation framework.

This is a thin wrapper around FloorDetector to conform to
the FloorReconstructionMethod interface.

FIXED: Added use_small_models parameter for backward compatibility
"""

import sys
from pathlib import Path
import numpy as np
from typing import List, Optional

# Import base class
sys.path.append(str(Path(__file__).parent.parent))
from base import FloorReconstructionMethod

# Import our detector
from .detector import FloorDetector
from .config import FloorDetectorConfig


class Florence2SAM2Baseline(FloorReconstructionMethod):
    """
    Florence-2 + SAM2 baseline for evaluation.
    
    This is a THIN WRAPPER - all logic is in FloorDetector.
    """
    
    # Singleton pattern - share detector across instances
    _shared_detector = None
    _detector_config_hash = None
    
    def __init__(
        self,
        prompt: Optional[str] = None,
        box_threshold: Optional[float] = None,
        min_box_area: Optional[int] = None,
        enable_strict_mode: Optional[bool] = None,
        use_small_models: bool = False,
        verbose: bool = False,
        device: str = "auto",
        config: Optional[FloorDetectorConfig] = None
    ):
        """
        Initialize baseline.
        
        Args:
            prompt: Detection prompt (overrides config)
            box_threshold: Confidence threshold (overrides config)
            min_box_area: Minimum box area (overrides config)
            enable_strict_mode: Enable strict validation (overrides config)
            use_small_models: Use small models (backward compatibility)
            verbose: Verbose logging
            device: "cuda", "cpu", or "auto"
            config: Full config object (if provided, individual args ignored)
        """
        # Create or override config
        if config is None:
            config = FloorDetectorConfig()
            
            # Handle small models (backward compatibility)
            if use_small_models:
                # Use small model variants
                config.florence_model = "microsoft/Florence-2-base"
                config.sam2_checkpoint = "checkpoints/sam2.1_hiera_tiny.pt"
                config.sam2_config = "configs/sam2.1/sam2.1_hiera_t.yaml"
            
            # Override with provided arguments
            if prompt is not None:
                config.prompt = prompt
            if box_threshold is not None:
                config.box_threshold = box_threshold
            if min_box_area is not None:
                config.min_box_area = min_box_area
            if enable_strict_mode is not None:
                config.enable_strict_mode = enable_strict_mode
            
            config.verbose = verbose
            
            if device == "auto":
                import torch
                config.device = "cuda" if torch.cuda.is_available() else "cpu"
            else:
                config.device = device
        
        # Store for FloorReconstructionMethod base class
        config_dict = {
            'prompt': config.prompt,
            'box_threshold': config.box_threshold,
            'min_box_area': config.min_box_area,
            'enable_strict_mode': config.enable_strict_mode,
            'use_small_models': use_small_models,
            'verbose': config.verbose,
            'device': config.device
        }
        super().__init__(config_dict)
        
        # Create config hash for singleton
        config_hash = (
            config.device,
            config.florence_model,
            config.sam2_checkpoint,
        )
        
        # Reuse detector if config matches
        if (Florence2SAM2Baseline._shared_detector is None or
            Florence2SAM2Baseline._detector_config_hash != config_hash):
            
            if verbose:
                print("[Baseline] Creating new detector...")
            
            Florence2SAM2Baseline._shared_detector = FloorDetector(config)
            Florence2SAM2Baseline._detector_config_hash = config_hash
            
            if verbose:
                print("[Baseline] ✓ Detector cached")
        elif verbose:
            print("[Baseline] ✓ Reusing cached detector")
        
        self.detector = Florence2SAM2Baseline._shared_detector
        self.prompt = config.prompt
    
    def predict(self, image_path: str) -> np.ndarray:
        """
        Predict floor mask for single image.
        
        Args:
            image_path: Path to RGB image
        
        Returns:
            Binary mask [H, W] uint8 {0, 255}
        """
        # Use detector
        mask = self.detector.detect(
            image_path=str(image_path),
            prompt=self.prompt,
            return_mask=True,
            save_path=None
        )
        
        if mask is None:
            # Fallback: return empty mask matching image size
            import cv2
            img = cv2.imread(str(image_path))
            if img is not None:
                h, w = img.shape[:2]
                return np.zeros((h, w), dtype=np.uint8)
            else:
                raise ValueError(f"Failed to load image: {image_path}")
        
        # Convert bool to uint8 {0, 255}
        return (mask.astype(np.uint8) * 255)
    
    def predict_batch(self, image_paths: List[str]) -> List[np.ndarray]:
        """
        Batch prediction.
        
        Args:
            image_paths: List of image paths
        
        Returns:
            List of binary masks
        """
        return [self.predict(img_path) for img_path in image_paths]


# ============================================================
# Aliases for backward compatibility
# ============================================================

Florence2SAM2Existing = Florence2SAM2Baseline
Florence2SAM2Method = Florence2SAM2Baseline


if __name__ == "__main__":
    # Quick test
    baseline = Florence2SAM2Baseline(verbose=True)
    
    # Test on single image
    test_image = "test.jpg"
    if Path(test_image).exists():
        mask = baseline.predict(test_image)
        print(f"\nMask shape: {mask.shape}")
        print(f"Coverage: {(mask > 0).sum() / mask.size * 100:.2f}%")
    else:
        print(f"Test image not found: {test_image}")