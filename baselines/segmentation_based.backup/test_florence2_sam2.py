#!/usr/bin/env python3
"""
Test Florence-2 + SAM2 baseline on sample images.

Usage:
    python test_florence2_sam2.py --image path/to/image.jpg --output output.png
    python test_florence2_sam2.py --image_dir path/to/images/ --output_dir outputs/
"""

import argparse
import sys
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from baselines.segmentation_based.florence2_sam2_wrapper import Florence2SAM2Existing


def overlay_mask_on_image(image: np.ndarray, mask: np.ndarray, 
                          color=(0, 255, 0), alpha=0.5) -> np.ndarray:
    """Create overlay visualization of mask on image"""
    overlay = image.copy()
    mask_bool = mask > 127
    overlay[mask_bool] = overlay[mask_bool] * (1 - alpha) + np.array(color) * alpha
    return overlay.astype(np.uint8)


def test_single_image(method, image_path: Path, output_path: Path, 
                     save_overlay: bool = True):
    """Test on a single image"""
    print(f"\nProcessing: {image_path.name}")
    
    # Predict
    mask = method.predict(str(image_path))
    
    # Save mask
    cv2.imwrite(str(output_path), mask)
    
    # Compute statistics
    coverage = (mask > 0).sum() / mask.size * 100
    print(f"  Floor coverage: {coverage:.1f}%")
    print(f"  Mask saved to: {output_path}")
    
    # Save overlay
    if save_overlay:
        overlay_path = output_path.parent / f"{output_path.stem}_overlay.png"
        image = cv2.imread(str(image_path))
        overlay = overlay_mask_on_image(image, mask)
        cv2.imwrite(str(overlay_path), overlay)
        print(f"  Overlay saved to: {overlay_path}")
    
    return mask, coverage


def test_batch(method, image_dir: Path, output_dir: Path,
               save_overlay: bool = True):
    """Test on a directory of images"""
    # Find images
    image_files = []
    for ext in ['*.jpg', '*.png', '*.JPG', '*.PNG', '*.jpeg', '*.JPEG']:
        image_files.extend(image_dir.glob(ext))
    
    if len(image_files) == 0:
        print(f"No images found in {image_dir}")
        return
    
    print(f"\nFound {len(image_files)} images")
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Process images
    results = []
    for image_path in tqdm(image_files, desc="Processing"):
        output_path = output_dir / f"{image_path.stem}_mask.png"
        
        try:
            mask, coverage = test_single_image(
                method, image_path, output_path, 
                save_overlay=save_overlay
            )
            results.append({
                'image': image_path.name,
                'coverage': coverage,
                'success': True
            })
        except Exception as e:
            print(f"  ERROR: {e}")
            results.append({
                'image': image_path.name,
                'coverage': 0,
                'success': False,
                'error': str(e)
            })
    
    # Print summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    
    successful = sum(1 for r in results if r['success'])
    print(f"Total images: {len(results)}")
    print(f"Successful: {successful}")
    print(f"Failed: {len(results) - successful}")
    
    if successful > 0:
        coverages = [r['coverage'] for r in results if r['success']]
        print(f"\nFloor Coverage Statistics:")
        print(f"  Mean: {np.mean(coverages):.1f}%")
        print(f"  Std: {np.std(coverages):.1f}%")
        print(f"  Min: {np.min(coverages):.1f}%")
        print(f"  Max: {np.max(coverages):.1f}%")
    
    # Save results to CSV
    results_csv = output_dir / 'results.csv'
    with open(results_csv, 'w') as f:
        f.write("image,coverage,success\n")
        for r in results:
            f.write(f"{r['image']},{r['coverage']:.2f},{r['success']}\n")
    print(f"\nResults saved to: {results_csv}")


def main():
    parser = argparse.ArgumentParser(
        description='Test Florence-2 + SAM2 baseline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single image
  python test_florence2_sam2.py --image test.jpg --output mask.png
  
  # Batch processing
  python test_florence2_sam2.py --image_dir data/images/ --output_dir outputs/
  
  # Use small models for faster inference
  python test_florence2_sam2.py --image test.jpg --output mask.png --small
  
  # Custom prompt
  python test_florence2_sam2.py --image test.jpg --output mask.png --prompt "floor surface"
        """
    )
    
    # Input/output
    parser.add_argument('--image', type=str, help='Single input image')
    parser.add_argument('--output', type=str, help='Output mask path (for single image)')
    parser.add_argument('--image_dir', type=str, help='Input directory (for batch)')
    parser.add_argument('--output_dir', type=str, help='Output directory (for batch)')
    
    # Model settings
    parser.add_argument('--prompt', type=str, default='walkable floor area',
                       help='Text prompt for floor detection')
    parser.add_argument('--small', action='store_true',
                       help='Use small models (faster but less accurate)')
    parser.add_argument('--verbose', action='store_true',
                       help='Enable verbose output')
    
    # Visualization
    parser.add_argument('--no_overlay', action='store_true',
                       help='Skip overlay visualization')
    
    args = parser.parse_args()
    
    # Validate arguments
    if not args.image and not args.image_dir:
        parser.error("Must specify either --image or --image_dir")
    
    if args.image and not args.output:
        parser.error("--output is required when using --image")
    
    if args.image_dir and not args.output_dir:
        parser.error("--output_dir is required when using --image_dir")
    
    # Create method
    print("="*60)
    print("Florence-2 + SAM2 Floor Segmentation Test")
    print("="*60)
    print(f"Prompt: '{args.prompt}'")
    print(f"Model size: {'Small' if args.small else 'Large'}")
    print("="*60)
    
    method = Florence2SAM2Existing(
        prompt=args.prompt,
        use_small_models=args.small,
        verbose=args.verbose
    )
    
    # Run test
    if args.image:
        # Single image mode
        image_path = Path(args.image)
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        test_single_image(
            method, 
            image_path, 
            output_path,
            save_overlay=not args.no_overlay
        )
    else:
        # Batch mode
        image_dir = Path(args.image_dir)
        output_dir = Path(args.output_dir)
        
        test_batch(
            method,
            image_dir,
            output_dir,
            save_overlay=not args.no_overlay
        )
    
    print("\n" + "="*60)
    print("COMPLETE")
    print("="*60)


if __name__ == '__main__':
    main()
