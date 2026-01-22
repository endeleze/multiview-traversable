"""
Utility functions for RoomSketch floor detection and processing.
"""

import os
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple
import numpy as np
import cv2
from tqdm import tqdm

from baselines.segmentation_based.walkable_floor_api import WalkableFloorDetector, GeometricFloorDetector, WalkableFloorConfig

import matplotlib.pyplot as plt
import random
import math

# ============================================================
# Batch Processing Functions
# ============================================================

def batch_detect_floor(
    input_folder: str,
    output_folder: str,
    prompt: str = "walkable floor",
    save_overlay: bool = True,
    save_mask_png: bool = True,
    save_mask_npy: bool = True,
    device: str = "auto",
    use_small_models: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Batch detect walkable floor regions in all images in a folder.
    
    Args:
        input_folder: Path to folder containing input images
        output_folder: Path to output folder (will create subdirectories)
        prompt: Text prompt for detection (e.g., "floor", "walkable floor", "ground")
        save_overlay: If True, save visualization overlays
        save_mask_png: If True, save binary masks as PNG (0/255)
        save_mask_npy: If True, save masks as numpy arrays (.npy)
        device: Device to use ("cuda", "cpu", or "auto")
        use_small_models: If True, use smaller/faster models
        verbose: If True, print detailed progress
    
    Returns:
        dict with keys:
            - 'results': List of per-image results
            - 'stats': Overall statistics
            - 'paths': Output folder paths
    """
    # Setup paths
    input_path = Path(input_folder).resolve()
    output_path = Path(output_folder).resolve()
    
    overlay_folder = output_path / "overlays" if save_overlay else None
    mask_png_folder = output_path / "masks" if save_mask_png else None
    mask_npy_folder = output_path / "masks_npy" if save_mask_npy else None
    
    # Create output directories
    for folder in [overlay_folder, mask_png_folder, mask_npy_folder]:
        if folder is not None:
            folder.mkdir(parents=True, exist_ok=True)
    
    if verbose:
        print(f"Input folder: {input_path}")
        print(f"Output folder: {output_path}")
        if save_overlay:
            print(f"  - Overlays: {overlay_folder}")
        if save_mask_png:
            print(f"  - Masks (PNG): {mask_png_folder}")
        if save_mask_npy:
            print(f"  - Masks (NPY): {mask_npy_folder}")
    
    # Find all images
    image_files = _find_images(input_path)
    
    if len(image_files) == 0:
        print(f"No images found in {input_path}")
        return {
            'results': [],
            'stats': {'total': 0, 'successful': 0, 'failed': 0},
            'paths': {'output': output_path},
        }
    
    if verbose:
        print(f"\nFound {len(image_files)} images")
        print(f"Prompt: '{prompt}'")
    
    # Initialize detector
    config = _create_config(device, use_small_models, verbose)
    detector = WalkableFloorDetector(config)
    
    if verbose:
        print(f"Device: {config.device}\n")
    
    # Process images
    results = []
    
    for img_path in tqdm(image_files, desc="Processing", disable=not verbose):
        result = _process_single_image(
            detector=detector,
            img_path=img_path,
            prompt=prompt,
            overlay_folder=overlay_folder,
            mask_png_folder=mask_png_folder,
            mask_npy_folder=mask_npy_folder,
            verbose=False,  # Disable per-image verbose in batch
        )
        results.append(result)
    
    # Calculate statistics
    stats = _calculate_stats(results)
    
    if verbose:
        _print_results(results, stats)
    
    return {
        'results': results,
        'stats': stats,
        'paths': {
            'output': output_path,
            'overlays': overlay_folder,
            'masks': mask_png_folder,
            'masks_npy': mask_npy_folder,
        },
    }

def batch_detect_floor_geometric(
    input_folder: str,
    output_folder: str,
    save_overlay: bool = True,
    save_mask_png: bool = True,
    save_mask_npy: bool = False,
    device: str = "auto",
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Batch detect floor using geometric method (no Florence-2).
    
    This method uses SAM2 automatic segmentation + geometric filtering,
    which is more reliable for floor detection in indoor scenes.
    
    Args:
        input_folder: Path to folder containing input images
        output_folder: Path to output folder
        save_overlay: If True, save visualization overlays
        save_mask_png: If True, save binary masks as PNG
        save_mask_npy: If True, save masks as numpy arrays
        device: Device to use ("cuda", "cpu", or "auto")
        verbose: If True, print detailed progress
    
    Returns:
        dict with keys:
            - 'results': List of per-image results
            - 'stats': Overall statistics
            - 'paths': Output folder paths
    """
    
    # Setup paths
    input_path = Path(input_folder).resolve()
    output_path = Path(output_folder).resolve()
    
    overlay_folder = output_path / "overlays" if save_overlay else None
    mask_png_folder = output_path / "masks" if save_mask_png else None
    mask_npy_folder = output_path / "masks_npy" if save_mask_npy else None
    
    # Create output directories
    for folder in [overlay_folder, mask_png_folder, mask_npy_folder]:
        if folder is not None:
            folder.mkdir(parents=True, exist_ok=True)
    
    if verbose:
        print(f"Input folder: {input_path}")
        print(f"Output folder: {output_path}")
        if save_overlay:
            print(f"  - Overlays: {overlay_folder}")
        if save_mask_png:
            print(f"  - Masks (PNG): {mask_png_folder}")
        if save_mask_npy:
            print(f"  - Masks (NPY): {mask_npy_folder}")
    
    # Find all images
    image_files = _find_images(input_path)
    
    if len(image_files) == 0:
        print(f"No images found in {input_path}")
        return {
            'results': [],
            'stats': {'total': 0, 'successful': 0, 'failed': 0},
            'paths': {'output': output_path},
        }
    
    if verbose:
        print(f"\nFound {len(image_files)} images")
        print(f"Using geometric floor detection (SAM2 + heuristics, no Florence-2)\n")
    
    # Initialize detector
    config = _create_config(device, use_small_models=False, verbose=verbose)
    detector = GeometricFloorDetector(config)
    
    if verbose:
        print(f"Device: {config.device}\n")
    
    # Process images
    results = []
    
    for img_path in tqdm(image_files, desc="Processing", disable=not verbose):
        result = _process_single_image_geometric(
            detector=detector,
            img_path=img_path,
            overlay_folder=overlay_folder,
            mask_png_folder=mask_png_folder,
            mask_npy_folder=mask_npy_folder,
            verbose=False,  # Disable per-image verbose in batch
        )
        results.append(result)
    
    # Calculate statistics
    stats = _calculate_stats(results)
    
    if verbose:
        _print_results(results, stats)
    
    return {
        'results': results,
        'stats': stats,
        'paths': {
            'output': output_path,
            'overlays': overlay_folder,
            'masks': mask_png_folder,
            'masks_npy': mask_npy_folder,
        },
    }

def _process_single_image_geometric(
    detector,  # GeometricFloorDetector instance
    img_path: Path,
    overlay_folder: Optional[Path],
    mask_png_folder: Optional[Path],
    mask_npy_folder: Optional[Path],
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Process a single image using geometric floor detection.
    
    Args:
        detector: GeometricFloorDetector instance
        img_path: Path to input image
        overlay_folder: Folder to save overlay visualization (None to skip)
        mask_png_folder: Folder to save mask as PNG (None to skip)
        mask_npy_folder: Folder to save mask as NPY (None to skip)
        verbose: If True, print per-image information
    
    Returns:
        dict with processing results
    """
    try:
        stem = img_path.stem
        
        # Determine output paths
        overlay_path = overlay_folder / f"{stem}_overlay.png" if overlay_folder else None
        
        # Detect floor
        mask = detector.detect(
            str(img_path),
            return_mask=True,
            save_path=str(overlay_path) if overlay_path else None,
        )
        
        # Save mask as PNG
        if mask_png_folder is not None:
            mask_png_path = mask_png_folder / f"{stem}_mask.png"
            mask_uint8 = (mask * 255).astype(np.uint8)
            cv2.imwrite(str(mask_png_path), mask_uint8)
        
        # Save mask as NPY
        if mask_npy_folder is not None:
            mask_npy_path = mask_npy_folder / f"{stem}_mask.npy"
            np.save(str(mask_npy_path), mask)
        
        # Calculate statistics
        coverage = mask.sum() / mask.size * 100 if mask.size > 0 else 0.0
        
        result = {
            'filename': img_path.name,
            'coverage': coverage,
            'mask_shape': mask.shape,
            'success': True,
        }
        
        if verbose:
            print(f"  {img_path.name}: {coverage:.1f}% coverage")
        
        return result
        
    except Exception as e:
        if verbose:
            print(f"  Error processing {img_path.name}: {e}")
        
        return {
            'filename': img_path.name,
            'error': str(e),
            'success': False,
        }
    
def detect_single_floor(
    image_path: str,
    output_folder: str,
    prompt: str = "walkable floor",
    save_overlay: bool = True,
    save_mask_png: bool = True,
    save_mask_npy: bool = True,
    device: str = "auto",
    use_small_models: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Detect walkable floor in a single image.
    
    Args:
        image_path: Path to input image
        output_folder: Path to output folder
        prompt: Text prompt for detection
        save_overlay: If True, save visualization overlay
        save_mask_png: If True, save binary mask as PNG
        save_mask_npy: If True, save mask as numpy array
        device: Device to use ("cuda", "cpu", or "auto")
        use_small_models: If True, use smaller/faster models
        verbose: If True, print progress
    
    Returns:
        dict with result information
    """
    output_path = Path(output_folder).resolve()
    output_path.mkdir(parents=True, exist_ok=True)
    
    overlay_folder = output_path if save_overlay else None
    mask_png_folder = output_path if save_mask_png else None
    mask_npy_folder = output_path if save_mask_npy else None
    
    # Initialize detector
    config = _create_config(device, use_small_models, verbose)
    detector = WalkableFloorDetector(config)
    
    # Process
    img_path = Path(image_path)
    result = _process_single_image(
        detector=detector,
        img_path=img_path,
        prompt=prompt,
        overlay_folder=overlay_folder,
        mask_png_folder=mask_png_folder,
        mask_npy_folder=mask_npy_folder,
        verbose=verbose,
    )
    
    return result


def load_floor_mask(mask_path: str, as_bool: bool = True) -> np.ndarray:
    """
    Load a floor mask from file.
    
    Args:
        mask_path: Path to mask file (.png or .npy)
        as_bool: If True, return as boolean array; otherwise uint8
    
    Returns:
        mask: (H, W) array
    """
    mask_path = Path(mask_path)
    
    if mask_path.suffix == ".npy":
        mask = np.load(mask_path)
    elif mask_path.suffix in [".png", ".jpg", ".jpeg"]:
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if as_bool:
            mask = mask > 127
    else:
        raise ValueError(f"Unsupported mask format: {mask_path.suffix}")
    
    return mask.astype(bool) if as_bool else mask


def visualize_floor_mask(
    image_path: str,
    mask: np.ndarray,
    output_path: str,
    color: Tuple[int, int, int] = (0, 255, 0),
    alpha: float = 0.4,
) -> None:
    """
    Create visualization overlay of floor mask on image.
    """
    from PIL import Image, ImageOps
    
    # 🔑 使用 PIL 加载并应用 EXIF
    image_pil = Image.open(str(image_path)).convert("RGB")
    image_pil = ImageOps.exif_transpose(image_pil)
    image = np.array(image_pil)
    
    # 其余代码不变
    overlay = image.copy()
    mask_idx = mask > 0
    
    overlay[mask_idx] = (
        alpha * overlay[mask_idx].astype(np.float32) +
        (1 - alpha) * np.array(color, dtype=np.float32)
    ).astype(np.uint8)
    
    overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(output_path), overlay_bgr)


# ============================================================
# Helper Functions
# ============================================================

def _find_images(folder: Path) -> List[Path]:
    """Find all image files in a folder."""
    supported_ext = {".jpg", ".jpeg", ".png", ".bmp"}
    return sorted([
        f for f in folder.iterdir()
        if f.suffix.lower() in supported_ext
    ])


def _create_config(
    device: str,
    use_small_models: bool,
    verbose: bool
) -> WalkableFloorConfig:
    """Create detector configuration."""
    import torch
    
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    
    config = WalkableFloorConfig(
        device=device,
        verbose=verbose,
    )
    
    if use_small_models:
        config.florence2_model_id = "microsoft/Florence-2-base"
        config.sam2_checkpoint = "checkpoints/sam2.1_hiera_small.pt"
    
    return config


def _process_single_image(
    detector: WalkableFloorDetector,
    img_path: Path,
    prompt: str,
    overlay_folder: Optional[Path],
    mask_png_folder: Optional[Path],
    mask_npy_folder: Optional[Path],
    verbose: bool,
) -> Dict[str, Any]:
    """Process a single image."""
    try:
        stem = img_path.stem
        
        # Detect
        overlay_path = overlay_folder / f"{stem}_overlay.png" if overlay_folder else None
        
        mask = detector.detect(
            str(img_path),
            prompt=prompt,
            return_mask=True,
            save_path=str(overlay_path) if overlay_path else None,
        )
        
        # Save mask PNG
        if mask_png_folder is not None:
            mask_png_path = mask_png_folder / f"{stem}_mask.png"
            mask_uint8 = (mask * 255).astype(np.uint8)
            cv2.imwrite(str(mask_png_path), mask_uint8)
        
        # Save mask NPY
        if mask_npy_folder is not None:
            mask_npy_path = mask_npy_folder / f"{stem}_mask.npy"
            np.save(str(mask_npy_path), mask)
        
        # Statistics
        coverage = mask.sum() / mask.size * 100
        
        return {
            'filename': img_path.name,
            'coverage': coverage,
            'mask_shape': mask.shape,
            'success': True,
        }
        
    except Exception as e:
        if verbose:
            print(f"\nError processing {img_path.name}: {e}")
        return {
            'filename': img_path.name,
            'error': str(e),
            'success': False,
        }


def _calculate_stats(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Calculate overall statistics."""
    successful = sum(1 for r in results if r['success'])
    failed = len(results) - successful
    
    stats = {
        'total': len(results),
        'successful': successful,
        'failed': failed,
    }
    
    if successful > 0:
        coverages = [r['coverage'] for r in results if r['success']]
        stats['avg_coverage'] = np.mean(coverages)
        stats['min_coverage'] = np.min(coverages)
        stats['max_coverage'] = np.max(coverages)
    
    return stats


def _print_results(results: List[Dict[str, Any]], stats: Dict[str, Any]) -> None:
    """Print processing results."""
    print("\n" + "=" * 60)
    print("Batch processing completed!")
    print(f"\nResults:")
    print(f"  Total images: {stats['total']}")
    print(f"  Successful: {stats['successful']}")
    print(f"  Failed: {stats['failed']}")
    
    if stats['successful'] > 0:
        print(f"  Average floor coverage: {stats['avg_coverage']:.1f}%")
        print(f"  Coverage range: {stats['min_coverage']:.1f}% - {stats['max_coverage']:.1f}%")
    
    # Show per-image statistics (first 10)
    print(f"\nPer-image statistics (showing first 10):")
    print("-" * 60)
    
    for r in results[:10]:
        if r['success']:
            print(f"{r['filename']:30s} | Coverage: {r['coverage']:5.1f}% | Shape: {r['mask_shape']}")
        else:
            print(f"{r['filename']:30s} | ERROR: {r.get('error', 'Unknown')[:30]}")
    
    if len(results) > 10:
        print(f"... and {len(results) - 10} more images")
    
    print("=" * 60)
    
# 在 roomsketch/utils.py 的最后添加这个函数

def show_results(
    output_folder: str,
    n_samples: int = 4,
    random_seed: Optional[int] = None,
    figsize: Tuple[int, int] = (15, 10),
    overlay_subfolder: str = "overlays",
) -> None:
    """
    Randomly display overlay results in Jupyter notebook.
    
    Args:
        output_folder: Path to output folder containing overlays
        n_samples: Number of random samples to display
        random_seed: Random seed for reproducibility (None = random)
        figsize: Figure size (width, height)
        overlay_subfolder: Subfolder name for overlays (default: "overlays")
    """
    
    # Find overlay images
    overlay_path = Path(output_folder) / overlay_subfolder
    
    if not overlay_path.exists():
        print(f"Overlay folder not found: {overlay_path}")
        return
    
    overlay_files = sorted(list(overlay_path.glob("*_overlay.png")))
    
    if len(overlay_files) == 0:
        print(f"No overlay images found in {overlay_path}")
        return
    
    # Random sample
    if random_seed is not None:
        random.seed(random_seed)
    
    n_samples = min(n_samples, len(overlay_files))
    sampled_files = random.sample(overlay_files, n_samples)
    
    # Create plot
    n_cols = 2
    n_rows = (n_samples + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    
    # Handle single row case
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    
    # Plot images
    for idx, img_path in enumerate(sampled_files):
        row = idx // n_cols
        col = idx % n_cols
        ax = axes[row, col]
        
        # Load and display image
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        ax.imshow(img)
        ax.set_title(img_path.stem.replace("_overlay", ""), fontsize=10)
        ax.axis('off')
    
    # Hide unused subplots
    for idx in range(n_samples, n_rows * n_cols):
        row = idx // n_cols
        col = idx % n_cols
        axes[row, col].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    print(f"Displayed {n_samples} random samples from {len(overlay_files)} total images")


def show_comparison(
    output_folder: str,
    image_names: Optional[List[str]] = None,
    n_samples: int = 3,
    random_seed: Optional[int] = None,
    figsize: Tuple[int, int] = (20, 12),
    overlay_subfolder: str = "overlays",
    mask_subfolder: str = "masks",
) -> None:
    """
    Display original images, masks, and overlays side by side.
    
    Args:
        output_folder: Path to output folder
        image_names: Specific image names to show (without extension), 
                     if None, random sample
        n_samples: Number of samples if image_names is None
        random_seed: Random seed for reproducibility
        figsize: Figure size (width, height)
        overlay_subfolder: Subfolder name for overlays
        mask_subfolder: Subfolder name for masks
    """
    
    overlay_path = Path(output_folder) / overlay_subfolder
    mask_path = Path(output_folder) / mask_subfolder
    
    if not overlay_path.exists() or not mask_path.exists():
        print(f"Required folders not found in {output_folder}")
        return
    
    # Find images
    if image_names is None:
        overlay_files = sorted(list(overlay_path.glob("*_overlay.png")))
        if random_seed is not None:
            random.seed(random_seed)
        n_samples = min(n_samples, len(overlay_files))
        sampled_files = random.sample(overlay_files, n_samples)
        stems = [f.stem.replace("_overlay", "") for f in sampled_files]
    else:
        stems = image_names
        n_samples = len(stems)
    
    # Create plot (3 columns: original, mask, overlay)
    n_cols = 3
    n_rows = n_samples
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    
    # Handle single row case
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    
    for idx, stem in enumerate(stems):
        # Find files
        overlay_file = overlay_path / f"{stem}_overlay.png"
        mask_file = mask_path / f"{stem}_mask.png"
        
        if not overlay_file.exists() or not mask_file.exists():
            print(f"Warning: Files not found for {stem}")
            continue
        
        # Load overlay (contains original image)
        overlay = cv2.imread(str(overlay_file))
        overlay = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
        
        # Load mask
        mask = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)
        
        # Try to find original image (reconstruct from overlay or find in parent)
        # For now, we'll just show overlay as original
        # You can modify this to load the actual original if you have the path
        
        # Plot
        axes[idx, 0].imshow(overlay)
        axes[idx, 0].set_title(f"Original: {stem}", fontsize=9)
        axes[idx, 0].axis('off')
        
        axes[idx, 1].imshow(mask, cmap='gray')
        axes[idx, 1].set_title(f"Mask", fontsize=9)
        axes[idx, 1].axis('off')
        
        axes[idx, 2].imshow(overlay)
        axes[idx, 2].set_title(f"Overlay", fontsize=9)
        axes[idx, 2].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    print(f"Displayed {n_samples} comparison(s)")


def show_results_grid(
    output_folder: str,
    n_samples: int = 9,
    random_seed: Optional[int] = None,
    figsize: Tuple[int, int] = (18, 18),
    overlay_subfolder: str = "overlays",
    show_filenames: bool = True,
) -> None:
    """
    Display overlay results in a grid layout (3x3, 4x4, etc.).
    
    Args:
        output_folder: Path to output folder containing overlays
        n_samples: Number of random samples to display
        random_seed: Random seed for reproducibility
        figsize: Figure size (width, height)
        overlay_subfolder: Subfolder name for overlays
        show_filenames: If True, show filenames as titles
    """
    
    overlay_path = Path(output_folder) / overlay_subfolder
    
    if not overlay_path.exists():
        print(f"Overlay folder not found: {overlay_path}")
        return
    
    overlay_files = sorted(list(overlay_path.glob("*_overlay.png")))
    
    if len(overlay_files) == 0:
        print(f"No overlay images found in {overlay_path}")
        return
    
    # Random sample
    if random_seed is not None:
        random.seed(random_seed)
    
    n_samples = min(n_samples, len(overlay_files))
    sampled_files = random.sample(overlay_files, n_samples)
    
    # Calculate grid size (make it square-ish)
    n_cols = math.ceil(math.sqrt(n_samples))
    n_rows = math.ceil(n_samples / n_cols)
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    
    # Flatten axes for easier indexing
    if n_rows == 1 and n_cols == 1:
        axes = np.array([axes])
    axes = axes.flatten()
    
    # Plot images
    for idx, img_path in enumerate(sampled_files):
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        axes[idx].imshow(img)
        if show_filenames:
            axes[idx].set_title(
                img_path.stem.replace("_overlay", ""), 
                fontsize=8
            )
        axes[idx].axis('off')
    
    # Hide unused subplots
    for idx in range(n_samples, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    print(f"Displayed {n_samples} samples in {n_rows}x{n_cols} grid from {len(overlay_files)} total images")