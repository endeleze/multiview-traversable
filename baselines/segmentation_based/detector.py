"""
Unified Floor Detector using Florence-2 + SAM2.

This is the MAIN implementation. All other files should use this.
"""

import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Optional, Tuple, List

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

# ============================================================
# Path Setup - MUST BE BEFORE SAM2 IMPORTS
# ============================================================

_THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = _THIS_FILE.parents[2]  # Go up to project root
GROUNDED_SAM2_ROOT = PROJECT_ROOT / "baselines" / "third_party" / "Grounded-SAM-2"

if GROUNDED_SAM2_ROOT.exists() and str(GROUNDED_SAM2_ROOT) not in sys.path:
    sys.path.insert(0, str(GROUNDED_SAM2_ROOT))

# Now import SAM2 after path is set
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
from transformers import AutoProcessor, AutoModelForCausalLM

from .config import FloorDetectorConfig


# ============================================================
# Helper Functions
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


def load_image_with_exif(image_path: str) -> Tuple[Image.Image, np.ndarray]:
    """Load image and apply EXIF orientation."""
    image_pil = Image.open(image_path).convert("RGB")
    image_pil = ImageOps.exif_transpose(image_pil)
    image_np = np.array(image_pil)
    return image_pil, image_np


# ============================================================
# Main Detector Class
# ============================================================

class FloorDetector:
    """
    Unified floor detection using Florence-2 + SAM2.
    
    This is the SINGLE implementation. Configuration comes from config.yaml.
    """
    
    def __init__(self, cfg: Optional[FloorDetectorConfig] = None):
        self.cfg = cfg or FloorDetectorConfig()
        
        # Models loaded lazily
        self._florence_model = None
        self._florence_processor = None
        self._sam2_predictor = None
        
        self._ovd_task = "<OPEN_VOCABULARY_DETECTION>"
        
        if self.cfg.verbose:
            print(f"\n{'='*60}")
            print(self.cfg.summary())
            print(f"{'='*60}\n")
    
    def _ensure_models_loaded(self):
        """Lazy load models."""
        if self._florence_model is not None:
            return
        
        if self.cfg.verbose:
            print("[FloorDetector] Loading models...")
        
        if not GROUNDED_SAM2_ROOT.exists():
            raise FileNotFoundError(
                f"Grounded-SAM-2 not found at: {GROUNDED_SAM2_ROOT}\n"
                f"Please initialize the submodule."
            )
        
        with working_directory(GROUNDED_SAM2_ROOT):
            # Load Florence-2
            if self.cfg.verbose:
                print(f"  Loading Florence-2: {self.cfg.florence_model}")
            
            self._florence_model = AutoModelForCausalLM.from_pretrained(
                self.cfg.florence_model,
                trust_remote_code=True,
                torch_dtype=torch.float16 if self.cfg.device == "cuda" else torch.float32,
            ).to(self.cfg.device)
            
            self._florence_processor = AutoProcessor.from_pretrained(
                self.cfg.florence_model,
                trust_remote_code=True
            )
            
            # Load SAM2
            ckpt_path = GROUNDED_SAM2_ROOT / self.cfg.sam2_checkpoint
            if not ckpt_path.exists():
                raise FileNotFoundError(f"SAM2 checkpoint not found: {ckpt_path}")
            
            if self.cfg.verbose:
                print(f"  Loading SAM2: {self.cfg.sam2_checkpoint}")
            
            sam2_model = build_sam2(
                self.cfg.sam2_config,
                str(ckpt_path),
                device=self.cfg.device
            )
            self._sam2_predictor = SAM2ImagePredictor(sam2_model)
        
        if self.cfg.verbose:
            print("[FloorDetector] ✓ Models loaded\n")
    
    def _detect_with_florence(self, image: Image.Image, prompt: str) -> dict:
        """Run Florence-2 detection with filtering."""
        self._ensure_models_loaded()
        
        full_prompt = self._ovd_task + prompt
        
        inputs = self._florence_processor(
            text=full_prompt,
            images=image,
            return_tensors="pt"
        )
        
        inputs = {
            k: v.to(self.cfg.device, 
                   dtype=torch.float16 if self.cfg.device == "cuda" else torch.float32)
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
        
        response = self._florence_processor.post_process_generation(
            generated_text,
            task=self._ovd_task,
            image_size=(image.width, image.height)
        )
        
        results = response.get(self._ovd_task, {})
        
        # Apply negative keyword filtering
        if self.cfg.negative_keywords:
            bboxes = results.get('bboxes', [])
            labels = results.get('bboxes_labels', [])
            
            filtered_bboxes, filtered_labels = [], []
            filtered_out = []
            
            for bbox, label in zip(bboxes, labels):
                label_lower = label.lower()
                matched = next((kw for kw in self.cfg.negative_keywords 
                              if kw.lower() in label_lower), None)
                
                if matched is None:
                    filtered_bboxes.append(bbox)
                    filtered_labels.append(label)
                else:
                    filtered_out.append((label, matched))
            
            results['bboxes'] = filtered_bboxes
            results['bboxes_labels'] = filtered_labels
            
            if self.cfg.verbose and filtered_out:
                print(f"[Florence-2] Filtered {len(filtered_out)}/{len(bboxes)} by negative keywords")
                for label, kw in filtered_out[:3]:
                    print(f"  - '{label}' (matched: '{kw}')")
        
        return results
    
    def _segment_with_sam2(self, image_np: np.ndarray, bboxes: np.ndarray) -> np.ndarray:
        """Run SAM2 segmentation."""
        self._ensure_models_loaded()
        
        self._sam2_predictor.set_image(image_np)
        
        with torch.no_grad():
            masks, _, _ = self._sam2_predictor.predict(
                point_coords=None,
                point_labels=None,
                box=bboxes,
                multimask_output=False,
            )
        
        if masks.ndim == 4:
            masks = masks.squeeze(1)
        
        return masks.astype(bool)
    
    def _filter_detections(
        self,
        bboxes: np.ndarray,
        labels: List[str],
        prompt: str,
        h: int,
        w: int
    ) -> Tuple[np.ndarray, List[str]]:
        """Filter detections by multiple criteria."""
        if len(bboxes) == 0:
            return bboxes, labels
        
        keep = []
        reasons = []
        
        for i, (bbox, label) in enumerate(zip(bboxes, labels)):
            x1, y1, x2, y2 = bbox
            area = (x2 - x1) * (y2 - y1)
            center_y = (y1 + y2) / 2
            aspect = (x2 - x1) / max(y2 - y1, 1)
            width_ratio = (x2 - x1) / w
            vpos = center_y / h
            
            rejects = []
            
            # Area check
            if area < self.cfg.min_box_area:
                rejects.append(f"area={area:.0f}<{self.cfg.min_box_area}")
            
            # Positive keyword check (strict mode)
            if self.cfg.enable_strict_mode:
                label_lower = label.lower()
                has_floor_kw = any(kw in label_lower for kw in self.cfg.required_floor_keywords)
                if not has_floor_kw:
                    rejects.append("no_floor_keyword")
            
            # Geometric checks
            if self.cfg.enable_position_filter:
                if vpos < self.cfg.min_vertical_position:
                    rejects.append(f"too_high(y={vpos:.2f})")
                if vpos > self.cfg.max_vertical_position:
                    rejects.append(f"too_low(y={vpos:.2f})")
                if aspect < self.cfg.min_aspect_ratio:
                    rejects.append(f"narrow(ratio={aspect:.2f})")
                if width_ratio < self.cfg.min_width_ratio:
                    rejects.append(f"thin(w={width_ratio:.2f})")
            
            # Bbox position check (strict mode)
            if self.cfg.enable_strict_mode and y2 < h * 0.6:
                rejects.append(f"bbox_in_upper({y2/h:.2f}<0.6)")
            
            if not rejects:
                keep.append(i)
            else:
                reasons.append((label, ", ".join(rejects)))
        
        filtered_bboxes = bboxes[keep] if keep else np.array([])
        filtered_labels = [labels[i] for i in keep]
        
        if self.cfg.verbose:
            print(f"[Filter] Kept {len(keep)}/{len(bboxes)} detections")
            if reasons:
                for label, reason in reasons[:3]:
                    print(f"  - '{label}': {reason}")
        
        return filtered_bboxes, filtered_labels
    
    def _validate_mask(self, mask: np.ndarray, h: int, w: int) -> Tuple[bool, str]:
        """Validate final mask (strict mode)."""
        if not self.cfg.enable_strict_mode:
            return True, ""
        
        total = h * w
        mask_pixels = mask.sum()
        
        if mask_pixels == 0:
            return True, ""
        
        coverage = mask_pixels / total
        
        # Check 1: Total coverage
        if coverage > self.cfg.max_coverage_ratio:
            return False, f"coverage_too_high({coverage:.2f})"
        
        # Check 2: Bottom concentration
        bottom_20 = mask[int(h * 0.8):, :].sum()
        bottom_ratio = bottom_20 / mask_pixels
        if bottom_ratio < self.cfg.min_bottom_coverage:
            return False, f"not_in_bottom({bottom_ratio:.2f})"
        
        # Check 3: Not primarily in top half (ceiling detection)
        top_half = mask[:h//2, :].sum()
        top_ratio = top_half / mask_pixels
        if top_ratio > 0.6:
            return False, f"primarily_in_top({top_ratio:.2f})"
        
        return True, ""
    
    def detect(
        self,
        image_path: str,
        prompt: Optional[str] = None,
        return_mask: bool = True,
        save_path: Optional[str] = None,
    ) -> Optional[np.ndarray]:
        """
        Detect floor in image.
        
        Args:
            image_path: Path to image
            prompt: Text prompt (uses config default if None)
            return_mask: Return binary mask
            save_path: Save visualization
        
        Returns:
            Binary mask (H, W) bool, or None
        """
        if prompt is None:
            prompt = self.cfg.prompt
        
        if self.cfg.verbose:
            print(f"\n[FloorDetector] Processing: {Path(image_path).name}")
            print(f"[FloorDetector] Prompt: '{prompt}'")
        
        # Load image
        image_pil, image_np = load_image_with_exif(image_path)
        h, w = image_np.shape[:2]
        
        # Detect
        results = self._detect_with_florence(image_pil, prompt)
        bboxes = np.array(results.get('bboxes', []), dtype=np.float32)
        labels = results.get('bboxes_labels', [])
        
        if self.cfg.verbose:
            print(f"[Florence-2] Detected {len(bboxes)} objects")
        
        if len(bboxes) == 0:
            if self.cfg.verbose:
                print("[FloorDetector] No detections → empty mask")
            mask = np.zeros((h, w), dtype=bool)
            if save_path:
                self._save_visualization(image_np, mask, save_path)
            return mask if return_mask else None
        
        # Filter
        bboxes, labels = self._filter_detections(bboxes, labels, prompt, h, w)
        
        if len(bboxes) == 0:
            if self.cfg.verbose:
                print("[FloorDetector] All filtered → empty mask")
            mask = np.zeros((h, w), dtype=bool)
            if save_path:
                self._save_visualization(image_np, mask, save_path)
            return mask if return_mask else None
        
        # Segment
        if self.cfg.verbose:
            print(f"[SAM2] Segmenting {len(bboxes)} detections")
        
        masks = self._segment_with_sam2(image_np, bboxes)
        mask = np.any(masks, axis=0)
        
        # Validate
        valid, reason = self._validate_mask(mask, h, w)
        if not valid:
            if self.cfg.verbose:
                print(f"[StrictMode] Mask rejected: {reason} → empty mask")
            mask = np.zeros((h, w), dtype=bool)
        
        coverage = mask.sum() / (h * w) * 100
        if self.cfg.verbose:
            status = "✓" if coverage > 0 else "⚠"
            print(f"[FloorDetector] {status} Coverage: {coverage:.1f}%")
        
        if save_path:
            self._save_visualization(image_np, mask, save_path, bboxes, labels)
        
        return mask if return_mask else None
    
    def _save_visualization(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        path: str,
        bboxes: Optional[np.ndarray] = None,
        labels: Optional[List[str]] = None
    ):
        """Save overlay visualization."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        
        overlay = image.copy()
        
        # Add mask overlay
        if mask.any():
            color = np.array([0, 255, 0], dtype=np.uint8)
            alpha = 0.4
            mask_idx = mask > 0
            overlay[mask_idx] = (
                alpha * overlay[mask_idx].astype(np.float32) +
                (1 - alpha) * color.astype(np.float32)
            ).astype(np.uint8)
        
        # Draw boxes and labels
        if bboxes is not None and len(bboxes) > 0:
            for i, bbox in enumerate(bboxes):
                x1, y1, x2, y2 = bbox.astype(int)
                cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 0, 0), 2)
                
                if labels and i < len(labels):
                    label = labels[i]
                    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                    cv2.rectangle(overlay, (x1, y1-th-5), (x1+tw, y1), (255,0,0), -1)
                    cv2.putText(overlay, label, (x1, y1-2), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        
        cv2.imwrite(path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        
        if self.cfg.verbose:
            print(f"[FloorDetector] Saved: {path}")


# ============================================================
# Batch Processing
# ============================================================

def batch_detect(
    input_folder: str,
    output_folder: str,
    config: Optional[FloorDetectorConfig] = None,
    prompt: Optional[str] = None
):
    """Batch process images."""
    detector = FloorDetector(config)
    
    input_path = Path(input_folder)
    output_path = Path(output_folder)
    output_path.mkdir(parents=True, exist_ok=True)
    
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    images = sorted([f for f in input_path.iterdir() if f.suffix.lower() in exts])
    
    if not images:
        print(f"No images found in {input_folder}")
        return
    
    print(f"Processing {len(images)} images...")
    
    for img_path in images:
        out_path = output_path / f"{img_path.stem}_floor.png"
        detector.detect(str(img_path), prompt=prompt, save_path=str(out_path))
    
    print("Done!")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Floor detection")
    parser.add_argument("--image", help="Single image")
    parser.add_argument("--folder", help="Batch process folder")
    parser.add_argument("--output", default="outputs", help="Output folder")
    parser.add_argument("--config", help="Path to config.yaml")
    parser.add_argument("--prompt", help="Detection prompt")
    parser.add_argument("--verbose", action="store_true")
    
    args = parser.parse_args()
    
    # Load config
    if args.config:
        cfg = FloorDetectorConfig.from_yaml(args.config)
    else:
        cfg = FloorDetectorConfig()
    
    if args.verbose:
        cfg.verbose = True
    
    if args.image:
        detector = FloorDetector(cfg)
        out_path = Path(args.output) / f"{Path(args.image).stem}_floor.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        detector.detect(args.image, prompt=args.prompt, save_path=str(out_path))
    elif args.folder:
        batch_detect(args.folder, args.output, cfg, args.prompt)
    else:
        parser.print_help()
