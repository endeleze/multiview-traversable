"""
Florence-2 + SAM2 baseline wrapper.

Uses singleton pattern to avoid reloading models for each image.
Directly uses WalkableFloorDetector for efficient inference.
"""

import sys
from pathlib import Path
import numpy as np
import cv2
from typing import List

sys.path.append(str(Path(__file__).parent.parent))
from base import FloorReconstructionMethod

# Import from same directory
from .walkable_floor_api import WalkableFloorDetector, WalkableFloorConfig


class Florence2SAM2Existing(FloorReconstructionMethod):
    """
    Florence-2 + SAM2 baseline for floor segmentation.
    
    Features:
    - Singleton pattern: model loaded once and shared across instances
    - Direct detector API: no intermediate file I/O
    - Efficient batch processing
    """
    
    # Class-level shared detector (singleton)
    _shared_detector = None
    _detector_config = None
    
    def __init__(self, 
                 prompt: str = "walkable floor area",
                 use_small_models: bool = False,
                 verbose: bool = False,
                 device: str = "auto"):
        """
        Initialize Florence-2 + SAM2 baseline.
        
        Args:
            prompt: Text prompt for floor detection
            use_small_models: Use smaller/faster models
            verbose: Enable verbose logging
            device: Device to use ('cuda', 'cpu', or 'auto')
        """
        config = {
            'prompt': prompt,
            'use_small_models': use_small_models,
            'verbose': verbose,
            'device': device
        }
        super().__init__(config)
        
        # Initialize or reuse shared detector
        current_config = (use_small_models, device)
        
        if (Florence2SAM2Existing._shared_detector is None or 
            Florence2SAM2Existing._detector_config != current_config):
            
            if verbose:
                print(f"[Florence2SAM2] Initializing detector (device={device}, small={use_small_models})...")
            
            # Create detector config
            detector_config = WalkableFloorConfig()
            
            # Set device
            if device == "auto":
                import torch
                detector_config.device = "cuda" if torch.cuda.is_available() else "cpu"
            else:
                detector_config.device = device
            
            # Set model sizes based on use_small_models flag
            if use_small_models:
                detector_config.florence2_model_id = "microsoft/Florence-2-base"
                detector_config.sam2_checkpoint = "checkpoints/sam2.1_hiera_small.pt"
                detector_config.sam2_config = "configs/sam2.1/sam2.1_hiera_s.yaml"
            else:
                detector_config.florence2_model_id = "microsoft/Florence-2-large"
                detector_config.sam2_checkpoint = "checkpoints/sam2.1_hiera_large.pt"
                detector_config.sam2_config = "configs/sam2.1/sam2.1_hiera_l.yaml"
            
            # Set verbosity
            detector_config.verbose = verbose
            
            # Create and cache detector
            Florence2SAM2Existing._shared_detector = WalkableFloorDetector(detector_config)
            Florence2SAM2Existing._detector_config = current_config
            
            if verbose:
                print("[Florence2SAM2] ✓ Detector initialized and cached")
        elif verbose:
            print("[Florence2SAM2] ✓ Reusing cached detector")
        
        self.detector = Florence2SAM2Existing._shared_detector
        self.prompt = prompt
    
    def predict(self, image_path: str) -> np.ndarray:
        """
        Predict floor mask for a single image.
        
        Args:
            image_path: Path to input RGB image
            
        Returns:
            Binary floor mask [H, W] with dtype np.uint8 {0, 255}
        """
        # Use detector's detect method (takes image path directly)
        mask = self.detector.detect(
            image_path=str(image_path),
            prompt=self.prompt,
            return_mask=True,
            save_path=None
        )
        
        if mask is None:
            # If detection failed, return empty mask
            image = cv2.imread(str(image_path))
            if image is not None:
                H, W = image.shape[:2]
                return np.zeros((H, W), dtype=np.uint8)
            else:
                raise ValueError(f"Failed to load image: {image_path}")
        
        # Ensure correct format: uint8 with values {0, 255}
        mask = self._normalize_mask(mask)
        
        return mask
    
    def predict_batch(self, image_paths: List[str]) -> List[np.ndarray]:
        """
        Batch prediction - calls predict() for each image.
        Model is cached so this is efficient.
        
        Args:
            image_paths: List of paths to input images
            
        Returns:
            List of binary masks
        """
        return [self.predict(img_path) for img_path in image_paths]
    
    def _normalize_mask(self, mask: np.ndarray) -> np.ndarray:
        """
        Normalize mask to uint8 {0, 255} format.
        
        Args:
            mask: Input mask (bool, float, or uint8)
            
        Returns:
            Normalized mask [H, W] uint8 {0, 255}
        """
        if mask.dtype == bool:
            return (mask.astype(np.uint8) * 255)
        elif mask.dtype in [np.float32, np.float64]:
            if mask.max() <= 1.0:
                return (mask * 255).astype(np.uint8)
            else:
                return mask.astype(np.uint8)
        elif mask.dtype == np.uint8:
            if mask.max() == 1:
                return mask * 255
            else:
                return mask
        else:
            # Fallback: convert to uint8
            if mask.max() <= 1:
                return (mask * 255).astype(np.uint8)
            else:
                return mask.astype(np.uint8)