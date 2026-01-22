"""
Florence-2 + SAM2 baseline for floor segmentation.

This method uses:
1. Florence-2 for object detection/grounding with text prompts
2. SAM2 for precise segmentation of detected regions

Pipeline: Image → Florence-2 (detect floor) → SAM2 (segment) → Binary Mask
"""

import sys
from pathlib import Path
import numpy as np
import cv2
from typing import Optional, List, Dict, Any
import warnings

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))
from base import FloorReconstructionMethod


class Florence2SAM2Method(FloorReconstructionMethod):
    """
    Floor segmentation using Florence-2 for detection and SAM2 for segmentation.
    
    This is a two-stage approach:
    1. Florence-2 detects floor regions based on text prompt
    2. SAM2 segments the detected regions with high precision
    
    Advantages:
    - Zero-shot capability with text prompts
    - High segmentation quality from SAM2
    - Language-guided detection
    
    Disadvantages:
    - Requires both models (larger memory footprint)
    - Two-stage approach (slower than single-stage)
    - Depends on text prompt quality
    """
    
    def __init__(self, 
                 florence_model: str = "microsoft/Florence-2-base",
                 sam2_checkpoint: str = "facebook/sam2-hiera-large",
                 prompt: str = "walkable floor area",
                 confidence_threshold: float = 0.3,
                 use_small_models: bool = False,
                 device: str = "cuda"):
        """
        Initialize Florence-2 + SAM2 method.
        
        Args:
            florence_model: Florence-2 model identifier
            sam2_checkpoint: SAM2 checkpoint identifier  
            prompt: Text prompt for floor detection
            confidence_threshold: Minimum confidence for detections
            use_small_models: Use smaller models for faster inference
            device: Device to run models on ('cuda' or 'cpu')
        """
        config = {
            'florence_model': florence_model,
            'sam2_checkpoint': sam2_checkpoint,
            'prompt': prompt,
            'confidence_threshold': confidence_threshold,
            'use_small_models': use_small_models,
            'device': device
        }
        super().__init__(config)
        
        self.device = device
        self.prompt = prompt
        self.confidence_threshold = confidence_threshold
        
        # Lazy loading - models initialized on first prediction
        self._florence_model = None
        self._florence_processor = None
        self._sam2_predictor = None
        self._models_loaded = False
    
    def _load_models(self):
        """Load Florence-2 and SAM2 models (lazy initialization)"""
        if self._models_loaded:
            return
        
        print(f"[INFO] Loading Florence-2 + SAM2 models...")
        
        try:
            # Import here to avoid dependency issues if not used
            from transformers import AutoProcessor, AutoModelForCausalLM
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
            import torch
            
            # Load Florence-2
            model_id = self.config['florence_model']
            if self.config['use_small_models']:
                model_id = "microsoft/Florence-2-base"
            
            print(f"  Loading Florence-2: {model_id}")
            self._florence_processor = AutoProcessor.from_pretrained(
                model_id, 
                trust_remote_code=True
            )
            self._florence_model = AutoModelForCausalLM.from_pretrained(
                model_id,
                trust_remote_code=True,
                torch_dtype=torch.float16 if self.device == 'cuda' else torch.float32
            ).to(self.device)
            
            # Load SAM2
            sam2_checkpoint = self.config['sam2_checkpoint']
            if self.config['use_small_models']:
                sam2_checkpoint = "facebook/sam2-hiera-tiny"
            
            print(f"  Loading SAM2: {sam2_checkpoint}")
            sam2_model = build_sam2(
                sam2_checkpoint,
                device=self.device
            )
            self._sam2_predictor = SAM2ImagePredictor(sam2_model)
            
            self._models_loaded = True
            print(f"[INFO] Models loaded successfully")
            
        except ImportError as e:
            raise ImportError(
                f"Required packages not installed. "
                f"Install with: pip install transformers sam2 torch\n"
                f"Error: {e}"
            )
        except Exception as e:
            raise RuntimeError(f"Failed to load models: {e}")
    
    def _detect_with_florence(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Run Florence-2 detection.
        
        Args:
            image: RGB image [H, W, 3]
            
        Returns:
            Detection results with bboxes and labels
        """
        import torch
        from PIL import Image
        
        # Convert to PIL
        pil_image = Image.fromarray(image)
        
        # Prepare prompt
        task_prompt = f"<CAPTION_TO_PHRASE_GROUNDING> {self.prompt}"
        
        # Run Florence-2
        inputs = self._florence_processor(
            text=task_prompt,
            images=pil_image,
            return_tensors="pt"
        ).to(self.device)
        
        with torch.no_grad():
            generated_ids = self._florence_model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=1024,
                num_beams=3,
            )
        
        # Decode results
        generated_text = self._florence_processor.batch_decode(
            generated_ids, 
            skip_special_tokens=False
        )[0]
        
        # Parse Florence output
        result = self._florence_processor.post_process_generation(
            generated_text,
            task=task_prompt,
            image_size=(pil_image.width, pil_image.height)
        )
        
        return result
    
    def _segment_with_sam2(self, 
                           image: np.ndarray, 
                           bboxes: List[List[float]]) -> np.ndarray:
        """
        Run SAM2 segmentation on detected boxes.
        
        Args:
            image: RGB image [H, W, 3]
            bboxes: List of bounding boxes [x1, y1, x2, y2]
            
        Returns:
            Binary mask [H, W] with dtype np.uint8
        """
        if len(bboxes) == 0:
            return np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)
        
        # Set image for SAM2
        self._sam2_predictor.set_image(image)
        
        # Convert boxes to SAM2 format (xyxy)
        boxes_xyxy = np.array(bboxes)
        
        # Predict masks
        masks, scores, _ = self._sam2_predictor.predict(
            point_coords=None,
            point_labels=None,
            box=boxes_xyxy,
            multimask_output=False
        )
        
        # Merge all masks
        merged_mask = np.zeros((image.shape[0], image.shape[1]), dtype=bool)
        for mask in masks:
            merged_mask = merged_mask | mask[0]  # masks shape: [1, H, W]
        
        return (merged_mask.astype(np.uint8) * 255)
    
    def predict(self, image_path: str) -> np.ndarray:
        """
        Full pipeline: detect floor regions → segment with SAM2.
        
        Args:
            image_path: Path to input RGB image
            
        Returns:
            Binary floor mask [H, W] with dtype np.uint8 {0, 255}
        """
        # Lazy load models
        self._load_models()
        
        # Load image
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Failed to load image: {image_path}")
        
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        H, W = image.shape[:2]
        
        try:
            # Step 1: Detect with Florence-2
            detection_result = self._detect_with_florence(image_rgb)
            
            # Extract bounding boxes
            bboxes = detection_result.get('<CAPTION_TO_PHRASE_GROUNDING>', {}).get('bboxes', [])
            
            if len(bboxes) == 0:
                warnings.warn(f"No floor regions detected in {image_path}")
                return np.zeros((H, W), dtype=np.uint8)
            
            # Filter by confidence if available
            if 'scores' in detection_result:
                scores = detection_result['scores']
                bboxes = [
                    bbox for bbox, score in zip(bboxes, scores)
                    if score >= self.confidence_threshold
                ]
            
            # Step 2: Segment with SAM2
            mask = self._segment_with_sam2(image_rgb, bboxes)
            
            # Post-process: morphological closing
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            
            return mask
            
        except Exception as e:
            print(f"[ERROR] Prediction failed for {image_path}: {e}")
            return np.zeros((H, W), dtype=np.uint8)
    
    def predict_batch(self, image_paths: List[str]) -> List[np.ndarray]:
        """
        Batch prediction with progress tracking.
        
        Args:
            image_paths: List of paths to input images
            
        Returns:
            List of binary masks
        """
        from tqdm import tqdm
        
        # Load models once
        self._load_models()
        
        results = []
        for path in tqdm(image_paths, desc=f"Florence2-SAM2"):
            mask = self.predict(path)
            results.append(mask)
        
        return results


# Convenience function for integration
def create_florence2_sam2_method(**kwargs) -> Florence2SAM2Method:
    """
    Factory function to create Florence-2 + SAM2 method.
    
    Args:
        **kwargs: Arguments passed to Florence2SAM2Method constructor
        
    Returns:
        Initialized method instance
    """
    return Florence2SAM2Method(**kwargs)


if __name__ == '__main__':
    # Example usage
    import argparse
    
    parser = argparse.ArgumentParser(description='Florence-2 + SAM2 floor segmentation')
    parser.add_argument('--image', type=str, required=True, help='Input image path')
    parser.add_argument('--output', type=str, required=True, help='Output mask path')
    parser.add_argument('--prompt', type=str, default='walkable floor area',
                       help='Text prompt for detection')
    parser.add_argument('--small', action='store_true',
                       help='Use smaller models for faster inference')
    parser.add_argument('--device', type=str, default='cuda',
                       choices=['cuda', 'cpu'], help='Device to run on')
    
    args = parser.parse_args()
    
    # Create method
    method = Florence2SAM2Method(
        prompt=args.prompt,
        use_small_models=args.small,
        device=args.device
    )
    
    # Predict
    print(f"Processing {args.image}...")
    mask = method.predict(args.image)
    
    # Save
    cv2.imwrite(args.output, mask)
    coverage = (mask > 0).sum() / mask.size * 100
    print(f"Saved mask to {args.output}")
    print(f"Floor coverage: {coverage:.1f}%")
