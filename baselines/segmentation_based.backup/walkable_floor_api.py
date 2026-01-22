# roomsketch/walkable_floor_api.py

"""
Walkable Floor Detection API using Florence-2 + SAM2

Enhanced version with comprehensive filtering:
- Negative keyword filtering
- Geometric constraints (position, aspect ratio)
- Configurable thresholds
- Better error handling
"""

import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple, List

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
from transformers import AutoProcessor, AutoModelForCausalLM


# ============================================================
# Path Setup
# ============================================================

_THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = _THIS_FILE.parents[1]  # .../RoomSketch
GROUNDED_SAM2_ROOT = PROJECT_ROOT / "third_party" / "Grounded-SAM-2"

if not GROUNDED_SAM2_ROOT.exists():
    raise FileNotFoundError(
        f"Grounded-SAM-2 not found at: {GROUNDED_SAM2_ROOT}\n"
        f"Please ensure the submodule is initialized."
    )

# Add to sys.path
if str(GROUNDED_SAM2_ROOT) not in sys.path:
    sys.path.insert(0, str(GROUNDED_SAM2_ROOT))


# ============================================================
# Context Manager for Working Directory
# ============================================================

@contextmanager
def working_directory(path: Path):
    """Temporarily change working directory."""
    prev_cwd = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(prev_cwd)


# ============================================================
# Image Loading with EXIF Support
# ============================================================

def load_image_with_exif(image_path: str) -> Tuple[Image.Image, np.ndarray]:
    """
    Load image and apply EXIF orientation.
    
    Args:
        image_path: Path to image file
    
    Returns:
        image_pil: PIL Image (RGB) with correct orientation
        image_np: Numpy array (H, W, 3) RGB uint8
    """
    # Load with PIL
    image_pil = Image.open(image_path).convert("RGB")
    
    # Apply EXIF orientation
    image_pil = ImageOps.exif_transpose(image_pil)
    
    # Convert to numpy
    image_np = np.array(image_pil)
    
    return image_pil, image_np


# ============================================================
# Configuration
# ============================================================

@dataclass
class WalkableFloorConfig:
    """Configuration for WalkableFloorDetector with enhanced filtering."""
    
    # Model paths
    sam2_checkpoint: str = "checkpoints/sam2.1_hiera_large.pt"
    sam2_config: str = "configs/sam2.1/sam2.1_hiera_l.yaml"
    florence2_model_id: str = "microsoft/Florence-2-large"
    
    # Detection parameters
    min_box_area: int = 2000  # Minimum bounding box area in pixels
    box_threshold: float = 0.95  # Confidence threshold for Florence-2 detection
    
    # Label filtering
    label_must_contain_prompt: bool = True
    
    # Negative keyword filtering
    negative_keywords: List[str] = field(default_factory=lambda: [
        # Structural elements
        "wall", "ceiling", "roof", "sky",
        # Furniture
        "furniture", "table", "chair", "sofa", "couch", "cabinet", 
        "shelf", "desk", "bed", "dresser",
        # Openings
        "door", "window", "curtain", "blind", "drape",
        # Decorations
        "object", "decoration", "picture", "frame", "painting", 
        "artwork", "mirror", "plant", "vase",
        # People and animals
        "person", "people", "human", "man", "woman", "child",
        "pet", "dog", "cat", "animal",
        # Lighting
        "lamp", "light", "chandelier", "fixture",
        # Electronics
        "tv", "television", "screen", "monitor", "computer",
    ])
    
    # Geometric filtering
    enable_position_filter: bool = True  # Enable position-based filtering
    min_vertical_position: float = 0.35  # Floor should be in lower part (0.35 = 35% from top)
    max_vertical_position: float = 0.95  # But not at the very bottom (to avoid bottom trim)
    
    min_aspect_ratio: float = 0.8  # Minimum width/height ratio for floor (floor is usually wide)
    min_width_ratio: float = 0.25  # Minimum width relative to image width
    
    # SAM2 parameters
    sam2_multimask_output: bool = False  # Use single mask per detection
    
    # Device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Verbosity
    verbose: bool = True
    
    def __post_init__(self):
        """Validate configuration."""
        if self.min_box_area < 0:
            raise ValueError("min_box_area must be non-negative")
        if not (0 <= self.box_threshold <= 1):
            raise ValueError("box_threshold must be between 0 and 1")
        if not (0 <= self.min_vertical_position <= 1):
            raise ValueError("min_vertical_position must be between 0 and 1")
        if not (0 <= self.max_vertical_position <= 1):
            raise ValueError("max_vertical_position must be between 0 and 1")
        if self.min_vertical_position >= self.max_vertical_position:
            raise ValueError("min_vertical_position must be less than max_vertical_position")


# ============================================================
# Main Detector Class
# ============================================================

class WalkableFloorDetector:
    """
    Walkable floor detection using Florence-2 (open-vocab detection) + SAM2 (segmentation).
    
    Enhanced with:
    - Negative keyword filtering
    - Geometric position constraints
    - Aspect ratio filtering
    - Configurable thresholds
    
    This class lazily loads the models on first use to avoid slow imports.
    """
    
    def __init__(self, cfg: Optional[WalkableFloorConfig] = None):
        self.cfg = cfg or WalkableFloorConfig()
        
        # Models will be loaded lazily
        self._florence_model = None
        self._florence_processor = None
        self._sam2_predictor = None
        
        # Task prompt for Florence-2 open vocabulary detection
        self._ovd_task = "<OPEN_VOCABULARY_DETECTION>"
        
        if self.cfg.verbose:
            print(f"[WalkableFloorDetector] Initialized (device: {self.cfg.device})")
            print(f"[WalkableFloorDetector] Detection threshold: {self.cfg.box_threshold}")
            print(f"[WalkableFloorDetector] Min box area: {self.cfg.min_box_area}")
            print(f"[WalkableFloorDetector] Negative keywords: {len(self.cfg.negative_keywords)} terms")
            print(f"[WalkableFloorDetector] Geometric filtering: {'enabled' if self.cfg.enable_position_filter else 'disabled'}")
            print(f"[WalkableFloorDetector] Models will be loaded on first use")
    
    def _ensure_models_loaded(self):
        """Lazy loading of Florence-2 and SAM2 models."""
        if self._florence_model is not None:
            return  # Already loaded
        
        if self.cfg.verbose:
            print("[WalkableFloorDetector] Loading models...")
        
        # Change to Grounded-SAM-2 directory for loading
        with working_directory(GROUNDED_SAM2_ROOT):
            # Check checkpoint exists
            ckpt_path = GROUNDED_SAM2_ROOT / self.cfg.sam2_checkpoint
            if not ckpt_path.exists():
                raise FileNotFoundError(
                    f"SAM2 checkpoint not found: {ckpt_path}\n"
                    f"Please download it to: {GROUNDED_SAM2_ROOT / 'checkpoints'}"
                )
            
            # Load Florence-2
            if self.cfg.verbose:
                print(f"[WalkableFloorDetector] Loading Florence-2: {self.cfg.florence2_model_id}")
            
            self._florence_model = AutoModelForCausalLM.from_pretrained(
                self.cfg.florence2_model_id,
                trust_remote_code=True,
                torch_dtype=torch.float16 if self.cfg.device == "cuda" else torch.float32,
            ).to(self.cfg.device)
            
            self._florence_processor = AutoProcessor.from_pretrained(
                self.cfg.florence2_model_id,
                trust_remote_code=True
            )
            
            # Load SAM2
            if self.cfg.verbose:
                print(f"[WalkableFloorDetector] Loading SAM2: {self.cfg.sam2_checkpoint}")
            
            sam2_model = build_sam2(
                self.cfg.sam2_config,
                str(ckpt_path),
                device=self.cfg.device
            )
            self._sam2_predictor = SAM2ImagePredictor(sam2_model)
        
        if self.cfg.verbose:
            print("[WalkableFloorDetector] ✓ Models loaded successfully")
    
    def _run_florence2(
        self,
        image: Image.Image,
        text_prompt: str
    ) -> dict:
        """
        Run Florence-2 open vocabulary detection with negative keyword filtering.
        
        Args:
            image: PIL Image
            text_prompt: Detection prompt (e.g., "walkable floor area")
        
        Returns:
            dict with keys: 'bboxes', 'bboxes_labels', 'scores' (if available)
        """
        self._ensure_models_loaded()
        
        prompt = self._ovd_task + text_prompt
        
        inputs = self._florence_processor(
            text=prompt,
            images=image,
            return_tensors="pt"
        )
        
        # Ensure input data types match model
        inputs = {
            k: v.to(self.cfg.device, dtype=torch.float16 if self.cfg.device == "cuda" else torch.float32)
            if v.dtype == torch.float32 else v.to(self.cfg.device)
            for k, v in inputs.items()
        }
        
        with torch.no_grad():
            generated_ids = self._florence_model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=1024,
                num_beams=3,
            )
        
        generated_text = self._florence_processor.batch_decode(
            generated_ids,
            skip_special_tokens=False
        )[0]
        
        # Post-process to extract bboxes and labels
        response = self._florence_processor.post_process_generation(
            generated_text,
            task=self._ovd_task,
            image_size=(image.width, image.height)
        )
        
        results = response.get(self._ovd_task, {})
        
        # Apply negative keyword filtering
        if self.cfg.negative_keywords and len(self.cfg.negative_keywords) > 0:
            original_bboxes = results.get('bboxes', [])
            original_labels = results.get('bboxes_labels', [])
            original_count = len(original_bboxes)
            
            filtered_bboxes = []
            filtered_labels = []
            filtered_out = []
            
            for bbox, label in zip(original_bboxes, original_labels):
                # Check if label contains any negative keyword (case-insensitive)
                label_lower = label.lower()
                contains_negative = False
                matched_keyword = None
                
                for neg_word in self.cfg.negative_keywords:
                    if neg_word.lower() in label_lower:
                        contains_negative = True
                        matched_keyword = neg_word
                        break
                
                if not contains_negative:
                    filtered_bboxes.append(bbox)
                    filtered_labels.append(label)
                else:
                    filtered_out.append((label, matched_keyword))
            
            results['bboxes'] = filtered_bboxes
            results['bboxes_labels'] = filtered_labels
            
            if self.cfg.verbose and filtered_out:
                print(f"[Florence-2] Filtered out {len(filtered_out)}/{original_count} detections by negative keywords:")
                for label, keyword in filtered_out[:5]:  # Show first 5
                    print(f"  - '{label}' (matched: '{keyword}')")
                if len(filtered_out) > 5:
                    print(f"  ... and {len(filtered_out) - 5} more")
        
        return results
    
    def _run_sam2(
        self,
        image_np: np.ndarray,
        bboxes: np.ndarray
    ) -> np.ndarray:
        """
        Run SAM2 segmentation given bounding boxes.
        
        Args:
            image_np: (H, W, 3) RGB uint8
            bboxes: (N, 4) [x1, y1, x2, y2]
        
        Returns:
            masks: (N, H, W) bool
        """
        self._ensure_models_loaded()
        
        self._sam2_predictor.set_image(image_np)
        
        with torch.no_grad():
            masks, scores, logits = self._sam2_predictor.predict(
                point_coords=None,
                point_labels=None,
                box=bboxes,
                multimask_output=self.cfg.sam2_multimask_output,
            )
        
        # masks shape: (N, 1, H, W) or (N, H, W)
        if masks.ndim == 4:
            masks = masks.squeeze(1)
        
        return masks.astype(bool)
    
    def _filter_detections(
        self,
        bboxes: np.ndarray,
        labels: List[str],
        prompt: str,
        image_height: int,
        image_width: int,
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Filter detections by multiple criteria:
        1. Minimum area
        2. Label matching
        3. Vertical position (geometric)
        4. Aspect ratio (geometric)
        5. Width ratio (geometric)
        
        Args:
            bboxes: (N, 4) [x1, y1, x2, y2]
            labels: List of N labels
            prompt: Original text prompt
            image_height: Image height in pixels
            image_width: Image width in pixels
        
        Returns:
            filtered_bboxes: (M, 4) where M <= N
            filtered_labels: List of M labels
        """
        if len(bboxes) == 0:
            return bboxes, labels
        
        keep_indices = []
        filter_reasons = []
        
        for i, (bbox, label) in enumerate(zip(bboxes, labels)):
            x1, y1, x2, y2 = bbox
            
            # Calculate properties
            width = x2 - x1
            height = y2 - y1
            area = width * height
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2
            
            # Normalized metrics
            vertical_position = center_y / image_height
            aspect_ratio = width / max(height, 1)
            width_ratio = width / image_width
            
            reasons = []
            
            # Filter 1: Minimum area
            if area < self.cfg.min_box_area:
                reasons.append(f"area={area:.0f}<{self.cfg.min_box_area}")
            
            # Filter 2: Label matching
            if self.cfg.label_must_contain_prompt:
                prompt_keywords = prompt.lower().split()
                label_lower = label.lower()
                if not any(kw in label_lower for kw in prompt_keywords):
                    reasons.append(f"label_mismatch(prompt='{prompt}')")
            
            # Filter 3: Vertical position (geometric)
            if self.cfg.enable_position_filter:
                if vertical_position < self.cfg.min_vertical_position:
                    reasons.append(f"too_high(pos={vertical_position:.2f}<{self.cfg.min_vertical_position})")
                elif vertical_position > self.cfg.max_vertical_position:
                    reasons.append(f"too_low(pos={vertical_position:.2f}>{self.cfg.max_vertical_position})")
            
            # Filter 4: Aspect ratio (geometric)
            if self.cfg.enable_position_filter:
                if aspect_ratio < self.cfg.min_aspect_ratio:
                    reasons.append(f"too_narrow(ratio={aspect_ratio:.2f}<{self.cfg.min_aspect_ratio})")
            
            # Filter 5: Width ratio (geometric)
            if self.cfg.enable_position_filter:
                if width_ratio < self.cfg.min_width_ratio:
                    reasons.append(f"width_too_small(ratio={width_ratio:.2f}<{self.cfg.min_width_ratio})")
            
            # Decision
            if len(reasons) == 0:
                keep_indices.append(i)
            else:
                filter_reasons.append((label, ", ".join(reasons)))
        
        # Apply filtering
        filtered_bboxes = bboxes[keep_indices] if keep_indices else np.array([])
        filtered_labels = [labels[i] for i in keep_indices]
        
        # Verbose output
        if self.cfg.verbose:
            print(f"[Filter] Kept {len(keep_indices)}/{len(bboxes)} detections")
            if filter_reasons:
                print(f"[Filter] Filtered out {len(filter_reasons)} detections:")
                for label, reason in filter_reasons[:5]:  # Show first 5
                    print(f"  - '{label}': {reason}")
                if len(filter_reasons) > 5:
                    print(f"  ... and {len(filter_reasons) - 5} more")
        
        return filtered_bboxes, filtered_labels
    
    def detect(
        self,
        image_path: str,
        prompt: str = "walkable floor area",
        return_mask: bool = True,
        save_path: Optional[str] = None,
    ) -> Optional[np.ndarray]:
        """
        Detect walkable floor regions in an image.
        
        Args:
            image_path: Path to input image
            prompt: Text prompt for detection (e.g., "floor", "ground", "walkable floor area")
            return_mask: If True, return the binary mask
            save_path: If provided, save visualization overlay to this path
        
        Returns:
            floor_mask: (H, W) bool array if return_mask=True, otherwise None
        """
        if self.cfg.verbose:
            print(f"\n[WalkableFloorDetector] Processing: {image_path}")
            print(f"[WalkableFloorDetector] Prompt: '{prompt}'")
        
        # Load image with EXIF orientation correction
        image_pil, image_np = load_image_with_exif(image_path)
        h, w = image_np.shape[:2]
        
        if self.cfg.verbose:
            print(f"[WalkableFloorDetector] Image size: {w}x{h}")
        
        # Run Florence-2 detection
        florence_results = self._run_florence2(image_pil, prompt)
        
        bboxes = np.array(florence_results.get("bboxes", []), dtype=np.float32)
        labels = florence_results.get("bboxes_labels", [])
        
        if self.cfg.verbose:
            print(f"[Florence-2] Detected {len(bboxes)} objects")
        
        if len(bboxes) == 0:
            if self.cfg.verbose:
                print("[WalkableFloorDetector] No detections, returning empty mask")
            floor_mask = np.zeros((h, w), dtype=bool)
            if save_path:
                self._save_overlay(image_np, floor_mask, save_path)
            return floor_mask if return_mask else None
        
        # Filter detections
        bboxes, labels = self._filter_detections(bboxes, labels, prompt, h, w)
        
        if len(bboxes) == 0:
            if self.cfg.verbose:
                print("[WalkableFloorDetector] All detections filtered out, returning empty mask")
            floor_mask = np.zeros((h, w), dtype=bool)
            if save_path:
                self._save_overlay(image_np, floor_mask, save_path)
            return floor_mask if return_mask else None
        
        if self.cfg.verbose:
            print(f"[SAM2] Running segmentation on {len(bboxes)} filtered detections")
        
        # Run SAM2 segmentation
        masks = self._run_sam2(image_np, bboxes)  # (N, H, W)
        
        # Combine all masks
        floor_mask = np.any(masks, axis=0)  # (H, W)
        
        coverage = floor_mask.sum() / (h * w) * 100
        if self.cfg.verbose:
            print(f"[WalkableFloorDetector] ✓ Floor coverage: {coverage:.1f}%")
        
        # Save visualization
        if save_path:
            self._save_overlay(image_np, floor_mask, save_path, bboxes, labels)
        
        return floor_mask if return_mask else None
    
    def _save_overlay(
        self,
        image_np: np.ndarray,
        mask: np.ndarray,
        save_path: str,
        bboxes: Optional[np.ndarray] = None,
        labels: Optional[List[str]] = None,
    ):
        """
        Save visualization with mask overlay and optional bounding boxes.
        
        Args:
            image_np: (H, W, 3) RGB image
            mask: (H, W) bool mask
            save_path: Output path
            bboxes: Optional (N, 4) bounding boxes
            labels: Optional list of N labels
        """
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        
        # Create overlay
        overlay = image_np.copy()
        
        # Add green mask overlay
        color = np.array([0, 255, 0], dtype=np.uint8)
        alpha = 0.4
        
        mask_idx = mask > 0
        overlay[mask_idx] = (
            alpha * overlay[mask_idx].astype(np.float32) +
            (1 - alpha) * color.astype(np.float32)
        ).astype(np.uint8)
        
        # Draw bounding boxes and labels if provided
        if bboxes is not None and len(bboxes) > 0:
            for i, bbox in enumerate(bboxes):
                x1, y1, x2, y2 = bbox.astype(int)
                
                # Draw box
                cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 0, 0), 2)
                
                # Draw label if available
                if labels is not None and i < len(labels):
                    label_text = labels[i]
                    # Add text background
                    (text_w, text_h), baseline = cv2.getTextSize(
                        label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
                    )
                    cv2.rectangle(
                        overlay, 
                        (x1, y1 - text_h - baseline - 5), 
                        (x1 + text_w, y1), 
                        (255, 0, 0), 
                        -1
                    )
                    # Add text
                    cv2.putText(
                        overlay, 
                        label_text, 
                        (x1, y1 - baseline - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 
                        0.5, 
                        (255, 255, 255), 
                        1
                    )
        
        # Save
        overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
        cv2.imwrite(save_path, overlay_bgr)
        
        if self.cfg.verbose:
            print(f"[WalkableFloorDetector] Saved visualization: {save_path}")


# ============================================================
# Geometric Floor Detector
# ============================================================

class GeometricFloorDetector:
    """
    Use SAM2 automatic segmentation + geometric filtering for floor detection.
    
    This approach doesn't rely on Florence-2's open-vocabulary detection,
    instead using pure geometric heuristics to find floor regions.
    """
    
    def __init__(self, cfg: Optional[WalkableFloorConfig] = None):
        self.cfg = cfg or WalkableFloorConfig()
        self._sam2_predictor = None
        self._sam2_generator = None
        
        if self.cfg.verbose:
            print(f"[GeometricFloorDetector] Initialized (device: {self.cfg.device})")
    
    def _ensure_sam2_loaded(self):
        """Lazy loading of SAM2."""
        if self._sam2_predictor is not None:
            return
        
        if self.cfg.verbose:
            print("[GeometricFloorDetector] Loading SAM2...")
        
        with working_directory(GROUNDED_SAM2_ROOT):
            ckpt_path = GROUNDED_SAM2_ROOT / self.cfg.sam2_checkpoint
            if not ckpt_path.exists():
                raise FileNotFoundError(f"SAM2 checkpoint not found: {ckpt_path}")
            
            sam2_model = build_sam2(
                self.cfg.sam2_config,
                str(ckpt_path),
                device=self.cfg.device
            )
            
            self._sam2_predictor = SAM2ImagePredictor(sam2_model)
            self._sam2_generator = SAM2AutomaticMaskGenerator(
                sam2_model,
                points_per_side=32,
                pred_iou_thresh=0.7,
                stability_score_thresh=0.92,
                crop_n_layers=1,
                crop_n_points_downscale_factor=2,
            )
        
        if self.cfg.verbose:
            print("[GeometricFloorDetector] SAM2 loaded")
    
    def _filter_floor_masks(
        self,
        masks: List[dict],
        image_height: int,
        image_width: int,
    ) -> List[dict]:
        """Filter masks to find floor regions using geometric heuristics."""
        
        floor_masks = []
        
        for mask_dict in masks:
            mask = mask_dict['segmentation']
            bbox = mask_dict['bbox']  # [x, y, w, h]
            area = mask_dict['area']
            
            # Calculate properties
            x, y, w, h = bbox
            center_y = y + h / 2
            aspect_ratio = w / max(h, 1)
            area_ratio = area / (image_width * image_height)
            width_ratio = w / image_width
            
            # Geometric filters for floor
            is_large_enough = area_ratio > 0.05  # At least 5% of image
            is_in_bottom = center_y > image_height * 0.5  # In bottom half
            is_wide = aspect_ratio > 1.5  # Wide, not tall
            is_not_too_thin = width_ratio > 0.3  # Spans good width
            
            if is_large_enough and is_in_bottom and is_wide and is_not_too_thin:
                # Calculate a score
                score = (
                    area_ratio * 0.4 +  # Prefer larger areas
                    (center_y / image_height) * 0.3 +  # Prefer lower regions
                    min(aspect_ratio / 3, 1.0) * 0.3  # Prefer wide shapes
                )
                mask_dict['floor_score'] = score
                floor_masks.append(mask_dict)
        
        # Sort by score and take top candidates
        floor_masks.sort(key=lambda x: x['floor_score'], reverse=True)
        
        return floor_masks[:3]  # Keep top 3 candidates
    
    def detect(
        self,
        image_path: str,
        return_mask: bool = True,
        save_path: Optional[str] = None,
    ) -> Optional[np.ndarray]:
        """
        Detect floor using geometric heuristics.
        
        Args:
            image_path: Path to input image
            return_mask: If True, return binary mask
            save_path: If provided, save visualization
        
        Returns:
            floor_mask: (H, W) bool array if return_mask=True
        """
        if self.cfg.verbose:
            print(f"\n[GeometricFloorDetector] Processing: {image_path}")
        
        self._ensure_sam2_loaded()
        
        # Load image with EXIF orientation correction
        image_pil, image = load_image_with_exif(image_path)
        h, w = image.shape[:2]
        
        # Generate all masks
        if self.cfg.verbose:
            print("[GeometricFloorDetector] Generating masks with SAM2...")
        
        masks = self._sam2_generator.generate(image)
        
        if self.cfg.verbose:
            print(f"[GeometricFloorDetector] Generated {len(masks)} masks")
        
        # Filter for floor
        floor_candidates = self._filter_floor_masks(masks, h, w)
        
        if len(floor_candidates) == 0:
            if self.cfg.verbose:
                print("[GeometricFloorDetector] No floor candidates found")
            floor_mask = np.zeros((h, w), dtype=bool)
        else:
            if self.cfg.verbose:
                print(f"[GeometricFloorDetector] Found {len(floor_candidates)} floor candidates")
            
            # Combine top candidates
            floor_mask = np.zeros((h, w), dtype=bool)
            for candidate in floor_candidates:
                floor_mask |= candidate['segmentation']
        
        if self.cfg.verbose:
            coverage = floor_mask.sum() / (h * w) * 100
            print(f"[GeometricFloorDetector] Floor coverage: {coverage:.1f}%")
        
        # Save visualization
        if save_path:
            self._save_overlay(image, floor_mask, save_path)
        
        return floor_mask if return_mask else None
    
    def _save_overlay(self, image_np, mask, save_path):
        """Save visualization overlay."""
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        
        overlay = image_np.copy()
        color = np.array([0, 255, 0], dtype=np.uint8)
        alpha = 0.4
        
        mask_idx = mask > 0
        overlay[mask_idx] = (
            alpha * overlay[mask_idx].astype(np.float32) +
            (1 - alpha) * color.astype(np.float32)
        ).astype(np.uint8)
        
        overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(save_path), overlay_bgr)
        
        if self.cfg.verbose:
            print(f"[GeometricFloorDetector] Saved: {save_path}")


# ============================================================
# Batch Processing
# ============================================================

def batch_detect(
    input_folder: str,
    output_folder: str,
    prompt: str = "walkable floor area",
    config: Optional[WalkableFloorConfig] = None,
) -> None:
    """
    Batch process all images in a folder.
    
    Args:
        input_folder: Input image folder
        output_folder: Output folder for visualizations
        prompt: Detection prompt
        config: Optional configuration
    """
    detector = WalkableFloorDetector(config)
    
    input_folder = Path(input_folder).resolve()
    output_folder = Path(output_folder).resolve()
    output_folder.mkdir(parents=True, exist_ok=True)
    
    # Find all images
    supported_ext = {".jpg", ".jpeg", ".png", ".bmp"}
    image_files = sorted([
        f for f in input_folder.iterdir()
        if f.suffix.lower() in supported_ext
    ])
    
    if len(image_files) == 0:
        print(f"[batch_detect] No images found in {input_folder}")
        return
    
    print(f"[batch_detect] Found {len(image_files)} images")
    print(f"[batch_detect] Output folder: {output_folder}")
    
    for img_path in image_files:
        out_path = output_folder / f"{img_path.stem}_floor_overlay.png"
        detector.detect(
            str(img_path),
            prompt=prompt,
            return_mask=False,
            save_path=str(out_path)
        )
    
    print("[batch_detect] Done!")


# ============================================================
# CLI Entry Point
# ============================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Walkable floor detection using Florence-2 + SAM2",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--image", type=str, help="Single image path")
    parser.add_argument("--input_folder", type=str, help="Input folder for batch processing")
    parser.add_argument("--output_folder", type=str, default="walkable_floor_outputs", 
                       help="Output folder")
    parser.add_argument("--prompt", type=str, default="walkable floor area", 
                       help="Detection prompt")
    parser.add_argument("--device", type=str, 
                       default="cuda" if torch.cuda.is_available() else "cpu",
                       help="Device (cuda/cpu)")
    parser.add_argument("--box_threshold", type=float, default=0.35,
                       help="Detection confidence threshold")
    parser.add_argument("--min_box_area", type=int, default=2000,
                       help="Minimum detection area in pixels")
    parser.add_argument("--no_position_filter", action="store_true",
                       help="Disable geometric position filtering")
    parser.add_argument("--verbose", action="store_true", default=True,
                       help="Enable verbose output")
    
    args = parser.parse_args()
    
    # Create config
    config = WalkableFloorConfig(
        device=args.device,
        box_threshold=args.box_threshold,
        min_box_area=args.min_box_area,
        enable_position_filter=not args.no_position_filter,
        verbose=args.verbose
    )
    
    if args.image:
        detector = WalkableFloorDetector(config)
        output_path = Path(args.output_folder) / f"{Path(args.image).stem}_floor_overlay.png"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        detector.detect(args.image, prompt=args.prompt, save_path=str(output_path))
    elif args.input_folder:
        batch_detect(args.input_folder, args.output_folder, prompt=args.prompt, config=config)
    else:
        parser.print_help()