"""
Walkable Floor Detection using Grounded-SAM2
Placed under: roomsketch/walkable_floor.py

You must have installed Grounded-SAM-2 using:
    pip install -e third_party/Grounded-SAM-2
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import cv2
import numpy as np
import torch
import supervision as sv
from torchvision.ops import box_convert

# Grounded-SAM2 APIs (installed via pip -e)
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

import sys
sys.path.insert(0, '/home/unav/Desktop/research/floorplan-reconstruction/RoomSketch/third_party/GroundingDINO')

from groundingdino.util.inference import (
    load_model,
    load_image,
    predict,
)


# ===============================
# CONFIG
# ===============================

@dataclass
class GroundedSam2Config:
    # SAM2
    sam2_checkpoint: str = "./checkpoints/sam2.1_hiera_large.pt"
    sam2_config: str = "configs/sam2.1/sam2.1_hiera_l.yaml"

    # GroundingDINO
    gdino_config: str = (
        "grounding_dino/groundingdino/config/GroundingDINO_SwinT_OGC.py"
    )
    gdino_checkpoint: str = (
        "gdino_checkpoints/groundingdino_swint_ogc.pth"
    )

    # Default floor prompt
    text_prompt: str = (
        "floor.\n"
        "ground.\n"
        "walkway.\n"
        "corridor.\n"
        "path.\n"
        "hallway.\n"
        "stair.\n"
        "ramp."
    )

    box_threshold: float = 0.3
    text_threshold: float = 0.25

    device: str = "cuda"

    floor_keywords: Tuple[str, ...] = (
        "floor", "ground", "walkway", "corridor",
        "path", "hallway", "stair", "ramp",
    )


# ===============================
# MAIN DETECTOR
# ===============================

class GroundedSam2FloorDetector:
    """
    High-level API for Walkable Floor Detection (GroundingDINO + SAM2)
    """

    def __init__(self, cfg: GroundedSam2Config):
        self.cfg = cfg
        self.device = cfg.device if torch.cuda.is_available() else "cpu"
        self._init_env()
        self._init_models()

    # ---------- init ----------

    def _init_env(self):
        if torch.cuda.is_available() and torch.cuda.get_device_properties(0).major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

    def _init_models(self):
        self.sam2_model = build_sam2(
            self.cfg.sam2_config,
            self.cfg.sam2_checkpoint,
            device=self.device,
        )
        self.sam2_predictor = SAM2ImagePredictor(self.sam2_model)

        self.gdino_model = load_model(
            model_config_path=self.cfg.gdino_config,
            model_checkpoint_path=self.cfg.gdino_checkpoint,
            device=self.device,
        )

    # ---------- inference ----------

    def infer_image(self, img_path: str, multimask_output: bool = False) -> Dict[str, Any]:
        image_source, image = load_image(img_path)
        self.sam2_predictor.set_image(image_source)

        boxes, confidences, labels = predict(
            model=self.gdino_model,
            image=image,
            caption=self.cfg.text_prompt.lower(),
            box_threshold=self.cfg.box_threshold,
            text_threshold=self.cfg.text_threshold,
            device=self.device,
        )

        h, w, _ = image_source.shape

        if boxes.numel() == 0:
            return {
                "image_path": img_path,
                "image_shape": (h, w, 3),
                "boxes": np.zeros((0, 4), dtype=np.float32),
                "scores": np.zeros((0,), dtype=np.float32),
                "labels": [],
                "masks": np.zeros((0, h, w), dtype=bool),
            }

        # cxcywh -> xyxy
        boxes = boxes * torch.Tensor([w, h, w, h])
        xyxy = box_convert(boxes, "cxcywh", "xyxy").cpu().numpy()

        # SAM2 segmentation
        with torch.autocast("cuda" if torch.cuda.is_available() else "cpu", dtype=torch.bfloat16):
            masks, scores, logits = self.sam2_predictor.predict(
                box=xyxy,
                multimask_output=multimask_output,
            )

        if multimask_output:
            best = np.argmax(scores, axis=1)
            masks = masks[np.arange(masks.shape[0]), best]

        masks = masks.squeeze(1) if masks.ndim == 4 else masks
        scores = confidences.cpu().numpy()

        return {
            "image_path": img_path,
            "image_shape": (h, w, 3),
            "boxes": xyxy.astype(np.float32),
            "scores": scores.astype(np.float32),
            "labels": list(labels),
            "masks": masks.astype(bool),
        }

    # ---------- merge floor masks ----------

    def to_floor_mask(self, result: Dict[str, Any]) -> np.ndarray:
        labels = result["labels"]
        masks = result["masks"]
        h, w, _ = result["image_shape"]

        if len(labels) == 0:
            return np.zeros((h, w), dtype=bool)

        idx = [
            i for i, lab in enumerate(labels)
            if any(k in lab.lower() for k in self.cfg.floor_keywords)
        ]

        if not idx:
            return np.zeros((h, w), dtype=bool)

        return np.any(masks[idx], axis=0)

    # ---------- visualization ----------

    def visualize(self, result: Dict[str, Any], out_path: str):
        img = cv2.imread(result["image_path"])
        floor_mask = self.to_floor_mask(result)

        overlay = img.copy()
        overlay[floor_mask] = (0, 255, 0)  # green

        alpha = 0.5
        blended = cv2.addWeighted(img, 1 - alpha, overlay, alpha, 0)

        cv2.imwrite(out_path, blended)

    # ---------- batch processing ----------

    def process_folder(self, input_dir: str, output_dir: str):
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True, parents=True)

        imgs = sorted([p for p in input_dir.iterdir() if p.suffix.lower() in {".jpg", ".png"}])

        for img in imgs:
            print(f"[GSAM2] Processing {img}")
            res = self.infer_image(str(img))
            out_path = output_dir / f"{img.stem}_floor.png"
            self.visualize(res, str(out_path))
