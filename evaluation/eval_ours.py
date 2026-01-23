#!/usr/bin/env python3
"""
Evaluate our Multiview Traversable Segmentation model on Matterport3D.
"""

import sys
from pathlib import Path
import argparse
import json
import time
from tqdm import tqdm
import numpy as np
import cv2
import torch

# Add paths
PROJECT_ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from mvtrav.models import create_model
from evaluation.mp3d_dataset import MP3DDataset


def compute_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray) -> dict:
    """Compute evaluation metrics."""
    # Convert to binary
    pred_binary = (pred_mask > 127).astype(bool)
    gt_binary = (gt_mask > 127).astype(bool)

    # Intersection and Union
    intersection = np.logical_and(pred_binary, gt_binary).sum()
    union = np.logical_or(pred_binary, gt_binary).sum()

    # True/False Positives/Negatives
    tp = intersection
    fp = pred_binary.sum() - tp
    fn = gt_binary.sum() - tp
    tn = (~pred_binary & ~gt_binary).sum()

    # Metrics
    iou = intersection / (union + 1e-10)
    precision = tp / (tp + fp + 1e-10)
    recall = tp / (tp + fn + 1e-10)
    f1 = 2 * precision * recall / (precision + recall + 1e-10)
    accuracy = (tp + tn) / (tp + tn + fp + fn + 1e-10)

    return {
        'iou': float(iou),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'accuracy': float(accuracy),
    }


def save_visualization(image: np.ndarray, pred_mask: np.ndarray, gt_mask: np.ndarray,
                       output_path: Path, metrics: dict):
    """Save side-by-side visualization."""
    h, w = image.shape[:2]

    # Resize masks if needed
    if pred_mask.shape[:2] != (h, w):
        pred_mask = cv2.resize(pred_mask, (w, h), interpolation=cv2.INTER_NEAREST)
    if gt_mask.shape[:2] != (h, w):
        gt_mask = cv2.resize(gt_mask, (w, h), interpolation=cv2.INTER_NEAREST)

    # Create visualization
    vis = np.zeros((h, w*3, 3), dtype=np.uint8)

    # Original image (BGR to RGB for consistency)
    vis[:, :w] = image

    # Prediction overlay
    pred_overlay = image.copy()
    pred_mask_rgb = np.stack([np.zeros_like(pred_mask), pred_mask, np.zeros_like(pred_mask)], axis=-1)
    pred_overlay = cv2.addWeighted(pred_overlay, 0.6, pred_mask_rgb.astype(np.uint8), 0.4, 0)
    vis[:, w:2*w] = pred_overlay

    # Ground truth overlay
    gt_overlay = image.copy()
    gt_mask_rgb = np.stack([np.zeros_like(gt_mask), gt_mask, np.zeros_like(gt_mask)], axis=-1)
    gt_overlay = cv2.addWeighted(gt_overlay, 0.6, gt_mask_rgb.astype(np.uint8), 0.4, 0)
    vis[:, 2*w:] = gt_overlay

    # Add text
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(vis, 'Original', (10, 30), font, 1, (255, 255, 255), 2)
    cv2.putText(vis, 'Ours Prediction', (w+10, 30), font, 1, (255, 255, 255), 2)
    cv2.putText(vis, 'Ground Truth', (2*w+10, 30), font, 1, (255, 255, 255), 2)

    # Add metrics
    y_offset = h - 80
    cv2.putText(vis, f"IoU: {metrics['iou']:.3f}", (10, y_offset), font, 0.7, (255, 255, 255), 2)
    cv2.putText(vis, f"F1: {metrics['f1']:.3f}", (10, y_offset+30), font, 0.7, (255, 255, 255), 2)
    cv2.putText(vis, f"Precision: {metrics['precision']:.3f}", (10, y_offset+60), font, 0.7, (255, 255, 255), 2)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), vis)


def main():
    parser = argparse.ArgumentParser(description='Evaluate our model on Matterport3D')

    # Paths
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--scans_root', type=str,
                        default='/mnt/data/floorplan-reconstruction/public_data/matterport3D/v1/scans')
    parser.add_argument('--gt_masks_root', type=str,
                        default='/mnt/data/floorplan-reconstruction/outputs/walkable_masks_tokenmatch/masks')
    parser.add_argument('--output_dir', type=str,
                        default='/mnt/data/floorplan-reconstruction/outputs/ours_eval')

    # Evaluation options
    parser.add_argument('--limit', type=int, default=0,
                        help='Limit number of test images (0 for all)')
    parser.add_argument('--img_size', type=int, default=518)
    parser.add_argument('--device', type=str, default='cuda')

    # Match SAM3 test set
    parser.add_argument('--match_sam3', action='store_true', default=True,
                        help='Only evaluate on same images as SAM3')

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'predictions').mkdir(exist_ok=True)
    (output_dir / 'visualizations').mkdir(exist_ok=True)

    # Load checkpoint config
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    config = checkpoint.get('config', {})

    print("\n" + "="*80)
    print("Evaluating Our Model on Matterport3D")
    print("="*80)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Epoch: {checkpoint.get('epoch', 'unknown')}")
    print(f"Best IoU: {checkpoint.get('best_iou', 'unknown')}")

    # Create model
    print("\nCreating model...")
    model = create_model(
        freeze_encoder=True,
        freeze_depth_head=True,
        use_depth_fusion=config.get('use_depth_fusion', True),
        depth_fusion_type=config.get('depth_fusion_type', 'concat'),
    )

    # Load weights - checkpoint only has traversable_head weights
    state_dict = checkpoint['model_state_dict']
    # Add prefix if needed
    if not any(k.startswith('traversable_head.') for k in state_dict.keys()):
        state_dict = {f'traversable_head.{k}': v for k, v in state_dict.items()}

    # Load only the traversable_head weights (rest comes from pretrained VGGT)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f"Loaded traversable_head weights")
    print(f"  Missing keys (expected - from pretrained): {len(missing)}")
    print(f"  Unexpected keys: {len(unexpected)}")

    model = model.to(args.device)
    model.eval()
    print("Model loaded successfully")

    # Get test images
    if args.match_sam3:
        # Load SAM3 results to get the same image set
        sam3_results_path = '/mnt/data/floorplan-reconstruction/outputs/sam3_mp3d_eval/results.json'
        with open(sam3_results_path) as f:
            sam3_data = json.load(f)

        test_images = []
        for r in sam3_data['per_image']:
            test_images.append({
                'scan_id': r['scan_id'],
                'pano_id': r['pano_id'],
                'image_id': r['image_id'],
                'image_path': r['image_path']
            })
        print(f"\nMatching SAM3 test set: {len(test_images)} images")
    else:
        # Load from dataset
        dataset = MP3DDataset(
            scans_root=args.scans_root,
            gt_masks_root=args.gt_masks_root
        )
        test_images = []
        for sample in dataset.samples:
            test_images.append({
                'scan_id': sample.scan_id,
                'pano_id': sample.pano_id,
                'image_id': sample.image_id,
                'image_path': str(sample.image_path)
            })

    if args.limit > 0:
        test_images = test_images[:args.limit]

    print(f"Evaluating on {len(test_images)} images")

    # Evaluation loop
    results = []
    start_time = time.time()

    for img_info in tqdm(test_images, desc="Evaluating"):
        try:
            scan_id = img_info['scan_id']
            pano_id = img_info['pano_id']
            image_id = img_info['image_id']
            key = f"{scan_id}_{pano_id}_{image_id}"

            # Load image
            image_path = Path(img_info['image_path'])
            image = cv2.imread(str(image_path))
            if image is None:
                print(f"Cannot load image: {image_path}")
                continue

            # Load GT mask
            gt_mask_path = Path(args.gt_masks_root) / scan_id / pano_id / f"{image_id}.png"
            gt_mask = cv2.imread(str(gt_mask_path), cv2.IMREAD_GRAYSCALE)
            if gt_mask is None:
                print(f"Cannot load GT mask: {gt_mask_path}")
                continue

            # Preprocess image
            h, w = image.shape[:2]
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image_resized = cv2.resize(image_rgb, (args.img_size, args.img_size))

            # Normalize
            image_tensor = torch.from_numpy(image_resized).float() / 255.0
            image_tensor = image_tensor.permute(2, 0, 1)  # HWC -> CHW
            # Add batch and frames dimensions: [B, T, C, H, W]
            image_tensor = image_tensor.unsqueeze(0).unsqueeze(0)
            image_tensor = image_tensor.to(args.device)

            # Inference
            with torch.no_grad():
                with torch.amp.autocast('cuda'):
                    outputs = model(image_tensor)

            # Get prediction
            pred_logits = outputs['traversable']  # [B, T, 1, H, W]
            pred_probs = torch.sigmoid(pred_logits)
            pred_mask = (pred_probs[0, 0, 0] > 0.5).cpu().numpy().astype(np.uint8) * 255

            # Resize to original size
            pred_mask_resized = cv2.resize(pred_mask, (w, h), interpolation=cv2.INTER_NEAREST)

            # Compute metrics
            metrics = compute_metrics(pred_mask_resized, gt_mask)

            # Save results
            result = {
                'scan_id': scan_id,
                'pano_id': pano_id,
                'image_id': image_id,
                'image_path': str(image_path),
                **metrics
            }
            results.append(result)

            # Save prediction
            pred_path = output_dir / 'predictions' / f"{key}_pred.png"
            cv2.imwrite(str(pred_path), pred_mask_resized)

            # Save visualization
            vis_path = output_dir / 'visualizations' / f"{key}_vis.png"
            save_visualization(image, pred_mask_resized, gt_mask, vis_path, metrics)

        except Exception as e:
            print(f"Error processing {img_info}: {e}")
            import traceback
            traceback.print_exc()
            continue

    elapsed = time.time() - start_time

    # Compute summary
    if results:
        metrics_keys = ['iou', 'precision', 'recall', 'f1', 'accuracy']
        avg_metrics = {k: np.mean([r[k] for r in results]) for k in metrics_keys}
        std_metrics = {k: np.std([r[k] for r in results]) for k in metrics_keys}

        print("\n" + "="*80)
        print("RESULTS")
        print("="*80)
        print(f"Processed: {len(results)} images")
        print(f"Time: {elapsed:.1f}s ({elapsed/len(results):.2f}s per image)")
        print(f"\nAverage Metrics:")
        for k in metrics_keys:
            print(f"  {k.upper():12s}: {avg_metrics[k]:.4f} ± {std_metrics[k]:.4f}")

        # Save results
        results_file = output_dir / 'results.json'
        with open(results_file, 'w') as f:
            json.dump({
                'config': {
                    'checkpoint': args.checkpoint,
                    'img_size': args.img_size,
                },
                'summary': {
                    'num_images': len(results),
                    'elapsed_time': elapsed,
                    'avg_metrics': avg_metrics,
                    'std_metrics': std_metrics
                },
                'per_image': results
            }, f, indent=2)

        print(f"\n✓ Results saved to: {results_file}")

    return 0


if __name__ == '__main__':
    exit(main())
