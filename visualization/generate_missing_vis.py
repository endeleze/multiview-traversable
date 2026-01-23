#!/usr/bin/env python3
"""Generate missing visualizations for SAM2 and SAM3."""

import json
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm

# Paths
SCANS_ROOT = Path('/mnt/data/floorplan-reconstruction/public_data/matterport3D/v1/scans')
GT_MASKS_ROOT = Path('/mnt/data/floorplan-reconstruction/outputs/walkable_masks_tokenmatch/masks')
SAM2_PREDS_ROOT = Path('/mnt/data/floorplan-reconstruction/outputs/florence2_sam2_mp3d_test/predictions')
SAM3_PREDS_ROOT = Path('/mnt/data/floorplan-reconstruction/outputs/sam3_mp3d_eval/predictions')
SAM2_VIS_DIR = Path('/mnt/data/floorplan-reconstruction/outputs/florence2_sam2_mp3d_test/visualizations')
SAM3_VIS_DIR = Path('/mnt/data/floorplan-reconstruction/outputs/sam3_mp3d_eval/visualizations')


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


def find_gt_mask_path(scan_id: str, pano_id: str, image_id: str) -> Path:
    """Find the ground truth mask path."""
    mask_path = GT_MASKS_ROOT / scan_id / pano_id / f"{image_id}.png"
    if mask_path.exists():
        return mask_path
    raise FileNotFoundError(f"GT mask not found: {mask_path}")


def find_pred_mask(preds_root: Path, scan_id: str, pano_id: str, image_id: str) -> np.ndarray:
    """Find and load prediction mask."""
    # Try different naming patterns
    patterns = [
        f"{scan_id}_{pano_id}_{image_id}_pred.png",
        f"{scan_id}_{pano_id}_{image_id}.png",
    ]

    for pattern in patterns:
        path = preds_root / pattern
        if path.exists():
            mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if mask is not None:
                return mask

    # Return empty mask if not found
    return None


def create_visualization(image_path: Path, pred_mask: np.ndarray, gt_mask: np.ndarray,
                        method_name: str, metrics: dict) -> np.ndarray:
    """Create side-by-side visualization."""
    # Load image
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Cannot load image: {image_path}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w = image.shape[:2]

    # Resize masks if needed
    if pred_mask is not None and pred_mask.shape[:2] != (h, w):
        pred_mask = cv2.resize(pred_mask, (w, h), interpolation=cv2.INTER_NEAREST)
    if gt_mask.shape[:2] != (h, w):
        gt_mask = cv2.resize(gt_mask, (w, h), interpolation=cv2.INTER_NEAREST)

    # Create empty pred mask if none
    if pred_mask is None:
        pred_mask = np.zeros((h, w), dtype=np.uint8)

    # Create visualization
    vis = np.zeros((h, w*3, 3), dtype=np.uint8)

    # Original image
    vis[:, :w] = image

    # Prediction overlay
    pred_overlay = image.copy()
    pred_mask_rgb = np.stack([np.zeros_like(pred_mask), pred_mask, np.zeros_like(pred_mask)], axis=-1)
    pred_overlay = cv2.addWeighted(pred_overlay, 0.6, pred_mask_rgb, 0.4, 0)
    vis[:, w:2*w] = pred_overlay

    # Ground truth overlay
    gt_overlay = image.copy()
    gt_mask_rgb = np.stack([np.zeros_like(gt_mask), gt_mask, np.zeros_like(gt_mask)], axis=-1)
    gt_overlay = cv2.addWeighted(gt_overlay, 0.6, gt_mask_rgb, 0.4, 0)
    vis[:, 2*w:] = gt_overlay

    # Add text
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(vis, 'Original', (10, 30), font, 1, (255, 255, 255), 2)
    cv2.putText(vis, f'{method_name} Prediction', (w+10, 30), font, 1, (255, 255, 255), 2)
    cv2.putText(vis, 'Ground Truth', (2*w+10, 30), font, 1, (255, 255, 255), 2)

    # Add metrics
    y_offset = h - 80
    iou = metrics.get('iou', 0)
    f1 = metrics.get('f1', 0)
    prec = metrics.get('precision', 0)
    cv2.putText(vis, f"IoU: {iou:.3f}", (10, y_offset), font, 0.7, (255, 255, 255), 2)
    cv2.putText(vis, f"F1: {f1:.3f}", (10, y_offset+30), font, 0.7, (255, 255, 255), 2)
    cv2.putText(vis, f"Precision: {prec:.3f}", (10, y_offset+60), font, 0.7, (255, 255, 255), 2)

    return cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)


def main():
    # Load results
    with open('/mnt/data/floorplan-reconstruction/outputs/sam3_mp3d_eval/results.json') as f:
        sam3_data = json.load(f)

    with open('/mnt/data/floorplan-reconstruction/outputs/florence2_sam2_mp3d_test/results.json') as f:
        sam2_data = json.load(f)

    # Build lookups
    sam2_lookup = {f"{r['scan_id']}_{r['pano_id']}_{r['image_id']}": r for r in sam2_data['per_image']}
    sam3_lookup = {f"{r['scan_id']}_{r['pano_id']}_{r['image_id']}": r for r in sam3_data['per_image']}

    # Get all keys from SAM3 results
    all_keys = list(sam3_lookup.keys())

    # Check existing visualizations
    sam2_vis_exists = set(p.stem.replace('_vis', '') for p in SAM2_VIS_DIR.glob('*_vis.png'))
    sam3_vis_exists = set(p.stem.replace('_vis', '') for p in SAM3_VIS_DIR.glob('*_vis.png'))

    # Find missing
    missing_sam2 = [k for k in all_keys if k not in sam2_vis_exists and k in sam2_lookup]
    missing_sam3 = [k for k in all_keys if k not in sam3_vis_exists]

    print(f"Generating {len(missing_sam2)} SAM2 visualizations...")
    print(f"Generating {len(missing_sam3)} SAM3 visualizations...")

    # Generate SAM2 visualizations
    for key in tqdm(missing_sam2, desc="SAM2"):
        try:
            r = sam2_lookup[key]
            scan_id, pano_id, image_id = r['scan_id'], r['pano_id'], r['image_id']

            image_path = find_image_path(scan_id, pano_id, image_id)
            gt_mask_path = find_gt_mask_path(scan_id, pano_id, image_id)
            gt_mask = cv2.imread(str(gt_mask_path), cv2.IMREAD_GRAYSCALE)
            pred_mask = find_pred_mask(SAM2_PREDS_ROOT, scan_id, pano_id, image_id)

            vis = create_visualization(image_path, pred_mask, gt_mask, 'SAM2', r)

            output_path = SAM2_VIS_DIR / f"{key}_vis.png"
            cv2.imwrite(str(output_path), vis)
        except Exception as e:
            print(f"Error processing {key}: {e}")

    # Generate SAM3 visualizations
    for key in tqdm(missing_sam3, desc="SAM3"):
        try:
            r = sam3_lookup[key]
            scan_id, pano_id, image_id = r['scan_id'], r['pano_id'], r['image_id']

            image_path = find_image_path(scan_id, pano_id, image_id)
            gt_mask_path = find_gt_mask_path(scan_id, pano_id, image_id)
            gt_mask = cv2.imread(str(gt_mask_path), cv2.IMREAD_GRAYSCALE)
            pred_mask = find_pred_mask(SAM3_PREDS_ROOT, scan_id, pano_id, image_id)

            vis = create_visualization(image_path, pred_mask, gt_mask, 'SAM3', r)

            output_path = SAM3_VIS_DIR / f"{key}_vis.png"
            cv2.imwrite(str(output_path), vis)
        except Exception as e:
            print(f"Error processing {key}: {e}")

    print("\nDone!")


if __name__ == '__main__':
    main()
