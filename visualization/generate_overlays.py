#!/usr/bin/env python3
"""Generate separate overlay images for cleaner comparison."""

import json
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm

# Paths
SCANS_ROOT = Path('/mnt/data/floorplan-reconstruction/public_data/matterport3D/v1/scans')
GT_MASKS_ROOT = Path('/mnt/data/floorplan-reconstruction/outputs/walkable_masks_tokenmatch/masks')
SAM3_PREDS_ROOT = Path('/mnt/data/floorplan-reconstruction/outputs/sam3_mp3d_eval/predictions')
OURS_PREDS_ROOT = Path('/mnt/data/floorplan-reconstruction/outputs/ours_eval/predictions')
OUTPUT_ROOT = Path('/home/unav/Desktop/research/floorplan-reconstruction/multiview-traversable/visualization/images')


def find_image_path(scan_id: str, pano_id: str, image_id: str) -> Path:
    """Find the undistorted color image path."""
    scan_dir = SCANS_ROOT / scan_id
    image_filename = f"{pano_id}_{image_id}.jpg"
    candidates = [
        scan_dir / scan_id / "undistorted_color_images" / image_filename,
        scan_dir / "undistorted_color_images" / image_filename,
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Image not found: {scan_id}/{pano_id}/{image_id}")


def create_overlay(image: np.ndarray, mask: np.ndarray, color=(0, 255, 0), alpha=0.4) -> np.ndarray:
    """Create mask overlay on image."""
    h, w = image.shape[:2]
    if mask.shape[:2] != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

    overlay = image.copy()
    mask_binary = mask > 127
    overlay[mask_binary] = (
        overlay[mask_binary] * (1 - alpha) +
        np.array(color) * alpha
    ).astype(np.uint8)
    return overlay


def main():
    # Load SAM3 results to get image list
    with open('/mnt/data/floorplan-reconstruction/outputs/sam3_mp3d_eval/results.json') as f:
        sam3_data = json.load(f)

    # Create output directories
    (OUTPUT_ROOT / 'original').mkdir(parents=True, exist_ok=True)
    (OUTPUT_ROOT / 'gt').mkdir(parents=True, exist_ok=True)
    (OUTPUT_ROOT / 'sam2').mkdir(parents=True, exist_ok=True)
    (OUTPUT_ROOT / 'sam3').mkdir(parents=True, exist_ok=True)
    (OUTPUT_ROOT / 'ours').mkdir(parents=True, exist_ok=True)

    # Load SAM2 visualizations to extract predictions (since no separate masks)
    sam2_vis_dir = Path('/mnt/data/floorplan-reconstruction/outputs/florence2_sam2_mp3d_test/visualizations')

    for r in tqdm(sam3_data['per_image'], desc="Generating overlays"):
        try:
            scan_id = r['scan_id']
            pano_id = r['pano_id']
            image_id = r['image_id']
            key = f"{scan_id}_{pano_id}_{image_id}"

            # Load original image
            image_path = find_image_path(scan_id, pano_id, image_id)
            image = cv2.imread(str(image_path))
            h, w = image.shape[:2]

            # Save original (resized for web)
            orig_resized = cv2.resize(image, (w // 2, h // 2))
            cv2.imwrite(str(OUTPUT_ROOT / 'original' / f"{key}.jpg"), orig_resized)

            # Load and save GT overlay
            gt_mask_path = GT_MASKS_ROOT / scan_id / pano_id / f"{image_id}.png"
            if gt_mask_path.exists():
                gt_mask = cv2.imread(str(gt_mask_path), cv2.IMREAD_GRAYSCALE)
                gt_overlay = create_overlay(image, gt_mask, color=(0, 255, 0))
                gt_resized = cv2.resize(gt_overlay, (w // 2, h // 2))
                cv2.imwrite(str(OUTPUT_ROOT / 'gt' / f"{key}.jpg"), gt_resized)

            # SAM2: Extract from visualization (middle panel)
            sam2_vis_path = sam2_vis_dir / f"{key}_vis.png"
            if sam2_vis_path.exists():
                sam2_vis = cv2.imread(str(sam2_vis_path))
                vis_h, vis_w = sam2_vis.shape[:2]
                panel_w = vis_w // 3
                sam2_pred_panel = sam2_vis[:, panel_w:2*panel_w]
                sam2_resized = cv2.resize(sam2_pred_panel, (w // 2, h // 2))
                cv2.imwrite(str(OUTPUT_ROOT / 'sam2' / f"{key}.jpg"), sam2_resized)

            # SAM3: Load prediction and create overlay
            sam3_pred_path = SAM3_PREDS_ROOT / f"{key}_pred.png"
            if sam3_pred_path.exists():
                sam3_mask = cv2.imread(str(sam3_pred_path), cv2.IMREAD_GRAYSCALE)
                sam3_overlay = create_overlay(image, sam3_mask, color=(0, 255, 0))
                sam3_resized = cv2.resize(sam3_overlay, (w // 2, h // 2))
                cv2.imwrite(str(OUTPUT_ROOT / 'sam3' / f"{key}.jpg"), sam3_resized)

            # Ours: Load prediction and create overlay
            ours_pred_path = OURS_PREDS_ROOT / f"{key}_pred.png"
            if ours_pred_path.exists():
                ours_mask = cv2.imread(str(ours_pred_path), cv2.IMREAD_GRAYSCALE)
                ours_overlay = create_overlay(image, ours_mask, color=(0, 255, 0))
                ours_resized = cv2.resize(ours_overlay, (w // 2, h // 2))
                cv2.imwrite(str(OUTPUT_ROOT / 'ours' / f"{key}.jpg"), ours_resized)

        except Exception as e:
            print(f"Error processing {key}: {e}")

    print(f"\nDone! Images saved to {OUTPUT_ROOT}")


if __name__ == '__main__':
    main()
