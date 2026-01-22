#!/usr/bin/env python3
"""
Test Florence-2 + SAM2 baseline on Matterport3D dataset.

FULLY FIXED VERSION - All bugs resolved:
- Fixed config.get() returning None
- Fixed MP3DSample dict vs object access
- Fixed import statements
- Added use_small_models support
"""

import sys
from pathlib import Path
import argparse
import json
import time
from tqdm import tqdm
import numpy as np
import cv2
from typing import Dict, List

# Add paths
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from config_manager import ConfigManager, get_matterport3d_paths, get_baseline_config
from evaluation.mp3d_dataset import MP3DDataset
from baselines.segmentation_based.wrapper import Florence2SAM2Baseline as Florence2SAM2Existing


def compute_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray, verbose: bool = False) -> Dict[str, float]:
    """
    Compute evaluation metrics.
    
    Args:
        pred_mask: Predicted mask [H, W] with values {0, 255}
        gt_mask: Ground truth mask [H, W] with values {0, 255}
        verbose: Print debug info
    
    Returns:
        Dictionary of metrics
    """
    if verbose:
        print(f"\n[DEBUG] Compute metrics:")
        print(f"  Pred mask: shape={pred_mask.shape}, dtype={pred_mask.dtype}, range=[{pred_mask.min()}, {pred_mask.max()}]")
        print(f"  GT mask:   shape={gt_mask.shape}, dtype={gt_mask.dtype}, range=[{gt_mask.min()}, {gt_mask.max()}]")
        print(f"  Pred non-zero: {np.count_nonzero(pred_mask)}")
        print(f"  GT non-zero:   {np.count_nonzero(gt_mask)}")
    
    # Convert to binary
    pred_binary = (pred_mask > 127).astype(bool)
    gt_binary = (gt_mask > 127).astype(bool)
    
    if verbose:
        print(f"  Pred binary true: {pred_binary.sum()}")
        print(f"  GT binary true:   {gt_binary.sum()}")
    
    # Intersection and Union
    intersection = np.logical_and(pred_binary, gt_binary).sum()
    union = np.logical_or(pred_binary, gt_binary).sum()
    
    if verbose:
        print(f"  Intersection: {intersection}")
        print(f"  Union: {union}")
    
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
        'tp': int(tp),
        'fp': int(fp),
        'fn': int(fn),
        'tn': int(tn)
    }


def save_visualization(
    image_path: str,
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    output_path: Path,
    metrics: Dict[str, float]
):
    """Save side-by-side visualization."""
    # Load image
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"Warning: Could not load image {image_path}")
        return
    
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w = image.shape[:2]
    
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
    cv2.putText(vis, 'Prediction', (w+10, 30), font, 1, (255, 255, 255), 2)
    cv2.putText(vis, 'Ground Truth', (2*w+10, 30), font, 1, (255, 255, 255), 2)
    
    # Add metrics
    y_offset = h - 80
    cv2.putText(vis, f"IoU: {metrics['iou']:.3f}", (10, y_offset), font, 0.7, (255, 255, 255), 2)
    cv2.putText(vis, f"F1: {metrics['f1']:.3f}", (10, y_offset+30), font, 0.7, (255, 255, 255), 2)
    cv2.putText(vis, f"Precision: {metrics['precision']:.3f}", (10, y_offset+60), font, 0.7, (255, 255, 255), 2)
    
    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))


def main():
    parser = argparse.ArgumentParser(description='Test Florence-2 + SAM2 on Matterport3D')
    
    # Config
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to config file')
    
    # Dataset paths (override config if provided)
    parser.add_argument('--scans_root', type=str,
                       help='Path to Matterport3D scans root')
    parser.add_argument('--gt_masks_root', type=str,
                       help='Path to ground truth masks root')
    parser.add_argument('--output_dir', type=str,
                       help='Output directory for results')
    
    # Evaluation options
    parser.add_argument('--limit', type=int,
                       help='Limit number of test images (0 for all)')
    
    # Model options
    parser.add_argument('--prompt', type=str,
                       help='Text prompt for floor detection')
    parser.add_argument('--small', action='store_true',
                       help='Use small models (faster)')
    parser.add_argument('--verbose', action='store_true',
                       help='Verbose output')
    
    # Output options
    parser.add_argument('--save_predictions', action='store_true',
                       help='Save predicted masks')
    parser.add_argument('--no_visualizations', action='store_true',
                       help='Skip visualization generation')
    parser.add_argument('--num_visualizations', type=int, default=20,
                       help='Number of visualizations to save')
    
    args = parser.parse_args()
    
    # Load configuration
    try:
        config = ConfigManager(args.config if args.config != 'config.yaml' else None)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("\nPlease create config.yaml in the project root.")
        return 1
    
    # Get paths from config
    mp3d_paths = get_matterport3d_paths()
    baseline_config = get_baseline_config('florence2_sam2')
    
    # Apply command-line overrides
    scans_root = args.scans_root if args.scans_root else mp3d_paths.get('scans_root')
    gt_masks_root = args.gt_masks_root if args.gt_masks_root else mp3d_paths.get('gt_masks_root')
    
    # FIX: Safe handling of output_dir
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        # Get base_dir from config, with fallback
        base_dir = config.get('outputs.base_dir')
        if base_dir is None:
            base_dir = 'outputs'  # Fallback default
        output_dir = Path(base_dir) / 'florence2_sam2_mp3d'
    
    # Model settings
    prompt = args.prompt if args.prompt else baseline_config.get('prompt', 'walkable floor area')
    use_small_models = args.small
    
    # Evaluation settings
    limit = args.limit if args.limit is not None else 0
    save_visualizations = not args.no_visualizations
    num_visualizations = args.num_visualizations
    
    # Validate paths
    if not scans_root or scans_root == '/path/to/matterport3D/v1/scans':
        print("Error: scans_root not configured!")
        print("Please update config.yaml or use --scans_root argument")
        return 1
    
    if not gt_masks_root or gt_masks_root == '/path/to/ground_truth_masks':
        print("Error: gt_masks_root not configured!")
        print("Please update config.yaml or use --gt_masks_root argument")
        return 1
    
    # Print configuration
    print("\n" + "="*80)
    print("Florence-2 + SAM2 Evaluation on Matterport3D")
    print("="*80)
    print(f"\nDataset:")
    print(f"  Scans root: {scans_root}")
    print(f"  GT masks root: {gt_masks_root}")
    print(f"\nModel:")
    print(f"  Prompt: {prompt}")
    print(f"  Small models: {use_small_models}")
    print(f"\nEvaluation:")
    print(f"  Limit: {limit if limit > 0 else 'All images'}")
    print(f"  Output dir: {output_dir}")
    print(f"  Save predictions: {args.save_predictions}")
    print(f"  Save visualizations: {save_visualizations} ({num_visualizations} samples)")
    print("="*80 + "\n")
    
    # Load dataset
    print("Loading dataset...")
    dataset = MP3DDataset(
        scans_root=scans_root,
        gt_masks_root=gt_masks_root
    )
    
    total_images = len(dataset)
    if limit > 0 and limit < total_images:
        print(f"Using {limit} of {total_images} images (limited for quick test)")
        test_size = limit
    else:
        print(f"Using all {total_images} images")
        test_size = total_images
    
    # Initialize model
    print("\nInitializing model...")
    detector = Florence2SAM2Existing(
        prompt=prompt,
        use_small_models=use_small_models,
        verbose=args.verbose
    )
    print("✓ Model initialized\n")
    
    # Create output directories
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.save_predictions:
        (output_dir / 'predictions').mkdir(exist_ok=True)
    if save_visualizations:
        (output_dir / 'visualizations').mkdir(exist_ok=True)
    
    # Evaluation loop
    results = []
    vis_count = 0
    
    print("Starting evaluation...")
    start_time = time.time()
    
    for idx in tqdm(range(test_size), desc="Processing"):
        try:
            # Get sample - FIX: MP3DSample is an object, not a dict
            sample = dataset[idx]
            
            # Access attributes, not dict keys
            image_path = sample.image_path
            scan_id = sample.scan_id
            
            # Load ground truth mask
            gt_mask = sample.load_gt_mask()
            
            if args.verbose:
                print(f"\n[{idx+1}/{test_size}] Processing: {sample}")
            
            # Predict
            pred_mask = detector.predict(str(image_path))
            
            # Compute metrics
            metrics = compute_metrics(pred_mask, gt_mask, verbose=args.verbose)
            
            # Store results
            result = {
                'image_path': str(image_path),
                'scan_id': scan_id,
                'pano_id': sample.pano_id,
                'image_id': sample.image_id,
                **metrics
            }
            results.append(result)
            
            if args.verbose:
                print(f"  IoU: {metrics['iou']:.3f}, F1: {metrics['f1']:.3f}")
            
            # Save prediction
            if args.save_predictions:
                pred_path = output_dir / 'predictions' / f"{scan_id}_{sample.pano_id}_{sample.image_id}_pred.png"
                cv2.imwrite(str(pred_path), pred_mask)
            
            # Save visualization
            if save_visualizations and vis_count < num_visualizations:
                vis_path = output_dir / 'visualizations' / f"{scan_id}_{sample.pano_id}_{sample.image_id}_vis.png"
                save_visualization(str(image_path), pred_mask, gt_mask, vis_path, metrics)
                vis_count += 1
        
        except Exception as e:
            print(f"\nError processing {idx}: {e}")
            if args.verbose:
                import traceback
                traceback.print_exc()
            continue
    
    elapsed = time.time() - start_time
    
    # Compute aggregate metrics
    print("\n" + "="*80)
    print("RESULTS")
    print("="*80)
    
    if not results:
        print("No results to report!")
        return 1
    
    metrics_keys = ['iou', 'precision', 'recall', 'f1', 'accuracy']
    avg_metrics = {k: np.mean([r[k] for r in results]) for k in metrics_keys}
    std_metrics = {k: np.std([r[k] for r in results]) for k in metrics_keys}
    
    print(f"\nProcessed: {len(results)} images")
    print(f"Time: {elapsed:.1f}s ({elapsed/len(results):.2f}s per image)")
    print(f"\nAverage Metrics:")
    for k in metrics_keys:
        print(f"  {k.upper():12s}: {avg_metrics[k]:.4f} ± {std_metrics[k]:.4f}")
    
    # Save results
    results_file = output_dir / 'results.json'
    with open(results_file, 'w') as f:
        json.dump({
            'summary': {
                'num_images': len(results),
                'elapsed_time': elapsed,
                'avg_metrics': avg_metrics,
                'std_metrics': std_metrics
            },
            'per_image': results
        }, f, indent=2)
    
    print(f"\n✓ Results saved to: {results_file}")
    print("="*80 + "\n")
    
    return 0


if __name__ == '__main__':
    exit(main())