"""
Base class for all floor reconstruction methods.
Ensures consistent interface for fair evaluation.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any
import numpy as np
from pathlib import Path


class FloorReconstructionMethod(ABC):
    """
    Abstract base class for floor/walkable area segmentation methods.
    
    All baseline and proposed methods should inherit from this class
    to ensure consistent evaluation.
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        """
        Initialize the method.
        
        Args:
            config: Method-specific configuration dictionary
        """
        self.config = config or {}
        self.name = self.__class__.__name__
    
    @abstractmethod
    def predict(self, image_path: str) -> np.ndarray:
        """
        Predict floor mask for a single image.
        
        Args:
            image_path: Path to input RGB image
            
        Returns:
            Binary mask as numpy array with shape [H, W]
            dtype should be np.uint8 with values {0, 255}
            where 255 indicates walkable/floor area
        """
        raise NotImplementedError(
            f"{self.name} must implement predict() method"
        )
    
    def predict_batch(self, image_paths: List[str]) -> List[np.ndarray]:
        """
        Predict floor masks for a batch of images.
        
        Default implementation: sequential processing.
        Subclasses can override for efficient batch processing.
        
        Args:
            image_paths: List of paths to input RGB images
            
        Returns:
            List of binary masks, each with shape [H, W] and dtype np.uint8
        """
        return [self.predict(path) for path in image_paths]
    
    def get_runtime_stats(self) -> Dict[str, float]:
        """
        Return runtime statistics (optional).
        
        Returns:
            Dictionary with keys like 'mean_time_ms', 'std_time_ms', etc.
        """
        return {}
    
    def __str__(self) -> str:
        return f"{self.name}(config={self.config})"


class DummyMethod(FloorReconstructionMethod):
    """
    Dummy method for testing the evaluation framework.
    Always predicts center region as floor.
    """
    
    def predict(self, image_path: str) -> np.ndarray:
        from PIL import Image
        img = Image.open(image_path)
        H, W = img.size[1], img.size[0]
        
        # Create mask with center region as floor
        mask = np.zeros((H, W), dtype=np.uint8)
        h_start, h_end = H // 4, 3 * H // 4
        w_start, w_end = W // 4, 3 * W // 4
        mask[h_start:h_end, w_start:w_end] = 255
        
        return mask
