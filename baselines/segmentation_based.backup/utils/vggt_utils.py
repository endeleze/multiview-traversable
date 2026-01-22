import torch
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple
import numpy as np
import cv2
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
import open3d as o3d

# 在 roomsketch/utils/vggt_utils.py 中修改

def compute_camera_forward_from_points(
    predictions: Dict,
    mask_paths: List[str],
    verbose: bool = True,
) -> np.ndarray:
    """
    计算相机的 forward direction
    
    使用 +Z 方向（已在 3D 可视化中验证）
    
    Args:
        predictions: VGGT predictions
        mask_paths: Floor mask paths (unused, for compatibility)
        verbose: Print info
    
    Returns:
        forward_directions: (N, 3) 相机朝向（世界坐标系）
    """
    from .utils import decode_camera_pose
    
    if verbose:
        print("\n[Camera Forward] Using +Z direction (verified in 3D)...")
    
    pose_enc = predictions['pose_enc']
    if isinstance(pose_enc, torch.Tensor):
        pose_enc = pose_enc.cpu().numpy()
    
    cam_positions, cam_rotations = decode_camera_pose(pose_enc)
    n_cams = len(cam_positions)
    
    # 🔑 Use +Z direction (verified correct in 3D)
    forward_cam = np.array([0, 0, 1])
    
    forward_directions = np.array([
        rot.T @ forward_cam for rot in cam_rotations
    ])
    
    if verbose:
        print(f"  ✓ Computed forward directions for {n_cams} cameras")
        print(f"\n  Sample directions (first 3):")
        for i in range(min(3, n_cams)):
            f = forward_directions[i]
            print(f"    Camera {i}: [{f[0]:7.3f}, {f[1]:7.3f}, {f[2]:7.3f}]")
        
        z_components = forward_directions[:, 2]
        print(f"\n  Z components:")
        print(f"    Min: {z_components.min():.3f}")
        print(f"    Max: {z_components.max():.3f}")
        print(f"    Mean: {z_components.mean():.3f}")
    
    return forward_directions

def prepare_vggt_inputs(
    image_folder: str,
    mask_folder: str,
    image_patterns: Tuple[str, ...] = ("*.jpg", "*.jpeg", "*.png", "*.JPG"),
    mask_suffix: str = "_mask.png",
    max_images: Optional[int] = None,
    verbose: bool = True,
) -> Tuple[List[str], List[str]]:
    """
    Prepare image and mask paths for VGGT processing.
    
    Args:
        image_folder: Folder containing original images
        mask_folder: Folder containing floor masks
        image_patterns: Tuple of glob patterns (e.g., ("*.jpg", "*.png"))
        mask_suffix: Suffix pattern for mask files
        max_images: Maximum number of images to use
        verbose: Print status
    """
    image_folder = Path(image_folder)
    mask_folder = Path(mask_folder)

    # Collect all images matching ANY of the patterns
    image_files = []
    for pattern in image_patterns:
        image_files.extend(image_folder.glob(pattern))

    # Sort for deterministic ordering
    image_files = sorted(image_files)

    image_paths = []
    mask_paths = []

    for img_path in image_files:
        stem = img_path.stem
        mask_path = mask_folder / f"{stem}{mask_suffix}"

        if mask_path.exists():
            image_paths.append(str(img_path))
            mask_paths.append(str(mask_path))
        elif verbose:
            print(f"Warning: Mask not found for {img_path.name}")

        if max_images is not None and len(image_paths) >= max_images:
            break

    if verbose:
        print(f"[INFO] Found {len(image_paths)} valid image-mask pairs")
        if len(image_paths) > 0:
            print(f"[INFO] First pair: {Path(image_paths[0]).name} <-> {Path(mask_paths[0]).name}")

    return image_paths, mask_paths



def run_vggt_reconstruction(
    image_paths: List[str],
    mask_paths: Optional[List[str]] = None,
    model_name: str = "facebook/VGGT-1B",
    device: str = "cuda",
    dtype: torch.dtype = torch.float32,
    batch_size: Optional[int] = None,
    verbose: bool = True,
    visualize: bool = True,
    sample_points: int = 50000,  # 采样点数，避免太多点导致卡顿
) -> Dict[str, torch.Tensor]:
    """
    Run VGGT 3D reconstruction on images.
    
    Args:
        image_paths: List of image file paths
        mask_paths: Optional list of mask paths (for future use)
        model_name: VGGT model name
        device: Device to use
        dtype: Data type for computation
        batch_size: Batch size (None = process all at once)
        verbose: If True, print progress
        visualize: If True, show interactive 3D point cloud in Jupyter
        sample_points: Number of points to visualize (reduce for better performance)
    
    Returns:
        predictions: Dict with keys 'world_points', 'pose_enc', etc.
    """
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images
    
    if verbose:
        print(f"[VGGT] Loading model: {model_name}")
    
    model = VGGT.from_pretrained(model_name).to(device).eval()
    
    if verbose:
        print(f"[VGGT] Processing {len(image_paths)} images")
    
    # Load and preprocess images
    images = load_and_preprocess_images(image_paths).to(device)
    
    if verbose:
        print(f"[VGGT] Image tensor shape: {images.shape}")
    
    # Run inference
    with torch.no_grad():
        with torch.cuda.amp.autocast(dtype=dtype, enabled=(dtype == torch.float16)):
            predictions = model(images)
    
    if verbose:
        print(f"[VGGT] Reconstruction complete")
        print(f"  - world_points shape: {predictions['world_points'].shape}")
        print(f"  - pose_enc shape: {predictions['pose_enc'].shape}")
    
    # Visualize if requested
    if visualize:
        visualize_vggt_pointcloud(
            predictions=predictions,
            sample_points=sample_points,
            verbose=verbose,
        )
    
    return predictions


def visualize_vggt_pointcloud(
    predictions: Dict[str, torch.Tensor],
    sample_points: int = 50000,
    point_size: float = 1.0,
    verbose: bool = True,
) -> None:
    """
    Visualize VGGT point cloud in Jupyter using plotly.
    
    Args:
        predictions: VGGT predictions dict
        sample_points: Number of points to sample for visualization
        point_size: Point size in visualization
        verbose: If True, print information
    """
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        print("[Visualization] plotly not installed. Install with: pip install plotly")
        return
    
    world_points = predictions['world_points']  # [1, N_imgs, H, W, 3] or [N_imgs, H, W, 3]
    
    # Remove batch dimension if present
    if world_points.ndim == 5:
        world_points = world_points[0]  # [N_imgs, H, W, 3]
    
    # Reshape to [N_points, 3]
    n_imgs, h, w, _ = world_points.shape
    points = world_points.reshape(-1, 3).cpu().numpy()
    
    # Remove invalid points (NaN, Inf)
    valid_mask = np.isfinite(points).all(axis=1)
    points = points[valid_mask]
    
    if verbose:
        print(f"[Visualization] Total points: {len(points):,}")
    
    # Sample points if too many
    if len(points) > sample_points:
        indices = np.random.choice(len(points), sample_points, replace=False)
        points = points[indices]
        if verbose:
            print(f"[Visualization] Sampled to: {len(points):,} points")
    
    # Extract coordinates
    x = points[:, 0]
    y = points[:, 1]
    z = points[:, 2]
    
    if verbose:
        print(f"[Visualization] Point cloud bounds:")
        print(f"  X: [{x.min():.2f}, {x.max():.2f}] m")
        print(f"  Y: [{y.min():.2f}, {y.max():.2f}] m")
        print(f"  Z: [{z.min():.2f}, {z.max():.2f}] m")
    
    # Create 3D scatter plot
    fig = go.Figure(data=[
        go.Scatter3d(
            x=x, y=y, z=z,
            mode='markers',
            marker=dict(
                size=point_size,
                color=z,  # Color by height
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title="Height (m)"),
                opacity=0.8,
            ),
            name='Point Cloud',
        )
    ])
    
    # Update layout
    fig.update_layout(
        title=dict(
            text=f"VGGT 3D Reconstruction ({len(points):,} points)",
            x=0.5,
            xanchor='center',
        ),
        scene=dict(
            xaxis_title='X (m)',
            yaxis_title='Y (m)',
            zaxis_title='Z (m)',
            aspectmode='data',
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.5),
                center=dict(x=0, y=0, z=0),
            ),
        ),
        width=900,
        height=700,
        showlegend=True,
    )
    
    fig.show()
    
    if verbose:
        print("[Visualization] Interactive 3D plot displayed above ☝️")
        print("  - Click and drag to rotate")
        print("  - Scroll to zoom")
        print("  - Double click to reset view")


def visualize_vggt_pointcloud_with_cameras(
    predictions: Dict[str, torch.Tensor],
    image_paths: List[str],
    sample_points: int = 50000,
    show_cameras: bool = True,
    camera_size: float = 0.1,
    verbose: bool = True,
) -> None:
    """
    Visualize VGGT point cloud with camera poses.
    
    Args:
        predictions: VGGT predictions dict
        image_paths: List of image paths (for count)
        sample_points: Number of points to sample
        show_cameras: If True, show camera positions
        camera_size: Size of camera markers
        verbose: If True, print information
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        print("[Visualization] plotly not installed. Install with: pip install plotly")
        return
    
    world_points = predictions['world_points']
    pose_enc = predictions['pose_enc']  # [1, N_imgs, 9] or [N_imgs, 9]
    
    # Remove batch dimension
    if world_points.ndim == 5:
        world_points = world_points[0]
    if pose_enc.ndim == 3:
        pose_enc = pose_enc[0]
    
    # Get points
    points = world_points.reshape(-1, 3).cpu().numpy()
    valid_mask = np.isfinite(points).all(axis=1)
    points = points[valid_mask]
    
    # Sample points
    if len(points) > sample_points:
        indices = np.random.choice(len(points), sample_points, replace=False)
        points = points[indices]
    
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    
    # Create figure
    fig = go.Figure()
    
    # Add point cloud
    fig.add_trace(go.Scatter3d(
        x=x, y=y, z=z,
        mode='markers',
        marker=dict(
            size=1.0,
            color=z,
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(title="Height (m)", x=1.1),
            opacity=0.6,
        ),
        name='Point Cloud',
    ))
    
    # Add camera positions if requested
    if show_cameras:
        # Extract camera positions from pose_enc
        # This is a simplified representation
        n_imgs = len(image_paths)
        
        # Create camera positions along a path (placeholder - actual poses from pose_enc)
        camera_positions = np.zeros((n_imgs, 3))
        # You can decode actual camera positions from pose_enc here
        # For now, just show them at origin
        
        fig.add_trace(go.Scatter3d(
            x=camera_positions[:, 0],
            y=camera_positions[:, 1],
            z=camera_positions[:, 2],
            mode='markers',
            marker=dict(
                size=camera_size * 100,
                color='red',
                symbol='diamond',
                line=dict(color='darkred', width=2),
            ),
            name=f'Cameras ({n_imgs})',
        ))
    
    # Update layout
    fig.update_layout(
        title=f"VGGT 3D Reconstruction + Camera Poses",
        scene=dict(
            xaxis_title='X (m)',
            yaxis_title='Y (m)',
            zaxis_title='Z (m)',
            aspectmode='data',
        ),
        width=1000,
        height=800,
    )
    
    fig.show()


def visualize_floor_and_full_cloud(
    predictions: Dict[str, torch.Tensor],
    floor_points: np.ndarray,
    sample_full: int = 30000,
    sample_floor: int = 20000,
    floor_color: str = 'red',  # 地板点颜色
    other_color: str = 'lightgray',  # 其他点颜色
    show_separate: bool = True,  # 是否显示分开的视图
    verbose: bool = True,
) -> None:
    """
    Visualize full point cloud with floor points highlighted.
    
    Args:
        predictions: VGGT predictions dict
        floor_points: Extracted floor points (N, 3)
        sample_full: Sample size for full cloud
        sample_floor: Sample size for floor cloud
        floor_color: Color for floor points (e.g., 'red', 'green', 'orange')
        other_color: Color for non-floor points
        show_separate: If True, show 3 views (full, highlighted, floor only)
        verbose: If True, print information
    """
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        print("[Visualization] plotly not installed. Install with: pip install plotly")
        return
    
    # Get full point cloud
    world_points = predictions['world_points']
    if world_points.ndim == 5:
        world_points = world_points[0]
    
    full_points = world_points.reshape(-1, 3).cpu().numpy()
    valid_mask = np.isfinite(full_points).all(axis=1)
    full_points = full_points[valid_mask]
    
    # Sample full cloud
    if len(full_points) > sample_full:
        full_indices = np.random.choice(len(full_points), sample_full, replace=False)
        full_points_sampled = full_points[full_indices]
    else:
        full_points_sampled = full_points
    
    # Sample floor points
    if len(floor_points) > sample_floor:
        floor_indices = np.random.choice(len(floor_points), sample_floor, replace=False)
        floor_points_sampled = floor_points[floor_indices]
    else:
        floor_points_sampled = floor_points
    
    # Find which full cloud points are floor points
    # Use KD-tree for efficient nearest neighbor search
    from scipy.spatial import cKDTree
    
    if verbose:
        print(f"[Visualization] Identifying floor points in full cloud...")
    
    tree = cKDTree(floor_points)
    distances, _ = tree.query(full_points_sampled, k=1)
    
    # Points within 5cm of floor points are considered floor
    is_floor = distances < 0.05
    
    if verbose:
        print(f"[Visualization] Full cloud: {len(full_points_sampled):,} points")
        print(f"[Visualization] Floor identified: {is_floor.sum():,} points")
        print(f"[Visualization] Other points: {(~is_floor).sum():,} points")
    
    # Create subplots
    if show_separate:
        fig = make_subplots(
            rows=1, cols=3,
            subplot_titles=(
                'Full Point Cloud (Original)',
                'Full Cloud with Floor Highlighted',
                'Floor Points Only'
            ),
            specs=[[{'type': 'scatter3d'}, {'type': 'scatter3d'}, {'type': 'scatter3d'}]],
            horizontal_spacing=0.05,
        )
        
        # Plot 1: Original full cloud (colored by height)
        fig.add_trace(
            go.Scatter3d(
                x=full_points_sampled[:, 0],
                y=full_points_sampled[:, 1],
                z=full_points_sampled[:, 2],
                mode='markers',
                marker=dict(
                    size=1,
                    color=full_points_sampled[:, 2],
                    colorscale='Viridis',
                    opacity=0.6,
                    showscale=True,
                    colorbar=dict(title="Height (m)", x=0.28, len=0.8),
                ),
                name='All Points',
                showlegend=False,
            ),
            row=1, col=1
        )
        
        # Plot 2: Full cloud with floor highlighted in red
        # Non-floor points
        fig.add_trace(
            go.Scatter3d(
                x=full_points_sampled[~is_floor, 0],
                y=full_points_sampled[~is_floor, 1],
                z=full_points_sampled[~is_floor, 2],
                mode='markers',
                marker=dict(size=1, color=other_color, opacity=0.3),
                name='Other',
                showlegend=True,
            ),
            row=1, col=2
        )
        
        # Floor points highlighted
        fig.add_trace(
            go.Scatter3d(
                x=full_points_sampled[is_floor, 0],
                y=full_points_sampled[is_floor, 1],
                z=full_points_sampled[is_floor, 2],
                mode='markers',
                marker=dict(size=2, color=floor_color, opacity=0.9),
                name='Floor',
                showlegend=True,
            ),
            row=1, col=2
        )
        
        # Plot 3: Floor points only
        fig.add_trace(
            go.Scatter3d(
                x=floor_points_sampled[:, 0],
                y=floor_points_sampled[:, 1],
                z=floor_points_sampled[:, 2],
                mode='markers',
                marker=dict(size=2, color=floor_color, opacity=0.8),
                name='Floor Only',
                showlegend=False,
            ),
            row=1, col=3
        )
        
        # Update layout
        fig.update_layout(
            height=600,
            width=1800,
            title_text=f"Point Cloud Analysis ({len(full_points_sampled):,} total points, {is_floor.sum():,} floor points)",
            showlegend=True,
            legend=dict(x=1.02, y=0.5),
        )
        
    else:
        # Single view: highlighted version only
        fig = go.Figure()
        
        # Non-floor points (gray/light)
        fig.add_trace(
            go.Scatter3d(
                x=full_points_sampled[~is_floor, 0],
                y=full_points_sampled[~is_floor, 1],
                z=full_points_sampled[~is_floor, 2],
                mode='markers',
                marker=dict(size=1, color=other_color, opacity=0.3),
                name=f'Other ({(~is_floor).sum():,} pts)',
            )
        )
        
        # Floor points (red/highlighted)
        fig.add_trace(
            go.Scatter3d(
                x=full_points_sampled[is_floor, 0],
                y=full_points_sampled[is_floor, 1],
                z=full_points_sampled[is_floor, 2],
                mode='markers',
                marker=dict(size=2, color=floor_color, opacity=0.9),
                name=f'Floor ({is_floor.sum():,} pts)',
            )
        )
        
        # Update layout
        fig.update_layout(
            title=f"Point Cloud with Floor Highlighted in {floor_color.upper()}",
            scene=dict(
                xaxis_title='X (m)',
                yaxis_title='Y (m)',
                zaxis_title='Z (m)',
                aspectmode='data',
            ),
            width=1200,
            height=800,
            showlegend=True,
        )
    
    fig.show()
    
    if verbose:
        print(f"[Visualization] Interactive 3D plot displayed ☝️")
        print(f"  Floor coverage: {is_floor.sum() / len(full_points_sampled) * 100:.1f}%")


def extract_floor_points(
    predictions: Dict[str, torch.Tensor],
    mask_paths: List[str],
    method: str = 'adaptive',  # 'fixed', 'adaptive', 'ransac', 'percentile'
    height_threshold: float = 0.2,
    device: str = "cuda",
    verbose: bool = True,
    # Adaptive method parameters
    adaptive_window: int = 5,
    adaptive_tolerance: float = 0.1,
    # RANSAC parameters
    ransac_iterations: int = 100,
    ransac_threshold: float = 0.05,
    # Percentile method parameters
    percentile_ratio: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray]:  # 🔑 返回两个值
    """
    Extract floor points from VGGT predictions using various methods.
    
    Args:
        predictions: VGGT predictions dict
        mask_paths: List of mask file paths
        method: Floor extraction method:
            - 'fixed': Simple fixed threshold from lowest point
            - 'adaptive': Locally adaptive threshold (recommended)
            - 'ransac': RANSAC plane fitting
            - 'percentile': Keep lowest percentile of points
        height_threshold: Height threshold for 'fixed' method (meters)
        device: Device
        verbose: If True, print information
        adaptive_window: Window size for adaptive method
        adaptive_tolerance: Local height tolerance for adaptive method
        ransac_iterations: Number of RANSAC iterations
        ransac_threshold: RANSAC inlier threshold
        percentile_ratio: Ratio of lowest points to keep for percentile method
    
    Returns:
        floor_points: (N, 3) array of floor point coordinates
        frame_indices: (N,) array of frame index for each point
    """
    world_points = predictions['world_points']  # [1, N_imgs, H, W, 3]
    
    # Remove batch dimension
    if world_points.ndim == 5:
        world_points = world_points[0]  # [N_imgs, H, W, 3]
    
    n_imgs, h, w, _ = world_points.shape
    
    if verbose:
        print(f"[Floor Extraction] Method: {method}")
        print(f"[Floor Extraction] Processing {n_imgs} images")
    
    floor_points_list = []
    frame_indices_list = []  # 🔑 新增：记录帧索引
    
    for i, mask_path in enumerate(mask_paths):
        if i >= n_imgs:
            break
        
        # Load mask
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        mask = mask > 127  # Binary mask
        
        # Get 3D points for this image
        points_3d = world_points[i].cpu().numpy()  # [H, W, 3]
        
        # Apply mask
        masked_points = points_3d[mask]  # [N_valid, 3]
        
        # Remove invalid points
        valid = np.isfinite(masked_points).all(axis=1)
        masked_points = masked_points[valid]
        
        if len(masked_points) == 0:
            continue
        
        # Extract floor points based on method
        if method == 'fixed':
            floor_points = _extract_floor_fixed(
                masked_points, height_threshold
            )
        elif method == 'adaptive':
            floor_points = _extract_floor_adaptive(
                masked_points, points_3d, mask, 
                adaptive_window, adaptive_tolerance
            )
        elif method == 'ransac':
            floor_points = _extract_floor_ransac(
                masked_points, ransac_iterations, ransac_threshold
            )
        elif method == 'percentile':
            floor_points = _extract_floor_percentile(
                masked_points, percentile_ratio
            )
        else:
            raise ValueError(f"Unknown method: {method}")
        
        if len(floor_points) > 0:
            floor_points_list.append(floor_points)
            # 🔑 为这一帧的所有点记录帧索引
            frame_indices_list.append(np.full(len(floor_points), i, dtype=int))
    
    # Concatenate all floor points
    if len(floor_points_list) == 0:
        if verbose:
            print("[Floor Extraction] No floor points extracted!")
        return np.array([]).reshape(0, 3), np.array([], dtype=int)
    
    all_floor_points = np.concatenate(floor_points_list, axis=0)
    all_frame_indices = np.concatenate(frame_indices_list, axis=0)  # 🔑 拼接帧索引
    
    if verbose:
        print(f"[Floor Extraction] Extracted {len(all_floor_points):,} floor points")
        print(f"  - From {len(np.unique(all_frame_indices))} frames")
        print(f"  - Frame range: [{all_frame_indices.min()}, {all_frame_indices.max()}]")
        print(f"  - X range: [{all_floor_points[:, 0].min():.2f}, {all_floor_points[:, 0].max():.2f}] m")
        print(f"  - Y range: [{all_floor_points[:, 1].min():.2f}, {all_floor_points[:, 1].max():.2f}] m")
        print(f"  - Z range: [{all_floor_points[:, 2].min():.2f}, {all_floor_points[:, 2].max():.2f}] m")
        print(f"  - Z std: {all_floor_points[:, 2].std():.3f} m")
    
    return all_floor_points, all_frame_indices


def _extract_floor_fixed(points: np.ndarray, threshold: float) -> np.ndarray:
    """Fixed threshold from minimum height."""
    z = points[:, 2]
    z_min = z.min()
    floor_mask = z < (z_min + threshold)
    return points[floor_mask]


def _extract_floor_adaptive(
    points: np.ndarray,
    points_grid: np.ndarray,  # [H, W, 3]
    mask: np.ndarray,  # [H, W]
    window: int,
    tolerance: float
) -> np.ndarray:
    """
    Adaptive threshold based on local neighborhoods.
    
    For each point, find local minimum in a window and keep points
    within tolerance of that local minimum.
    """
    from scipy.ndimage import minimum_filter
    
    h, w = mask.shape
    
    # Get height map
    height_map = points_grid[:, :, 2].copy()
    height_map[~mask] = np.inf  # Mask out non-floor regions
    
    # Apply minimum filter to get local minima
    local_min = minimum_filter(height_map, size=window)
    
    # Points within tolerance of local minimum are floor
    is_floor = (height_map - local_min) < tolerance
    is_floor = is_floor & mask  # Apply original mask
    
    floor_points = points_grid[is_floor]
    
    return floor_points


def _extract_floor_ransac(
    points: np.ndarray,
    iterations: int,
    threshold: float
) -> np.ndarray:
    """
    RANSAC plane fitting to find the dominant floor plane.
    """
    best_inliers = []
    best_count = 0
    
    for _ in range(iterations):
        # Randomly sample 3 points
        if len(points) < 3:
            break
        
        idx = np.random.choice(len(points), 3, replace=False)
        sample = points[idx]
        
        # Fit plane: ax + by + cz + d = 0
        p1, p2, p3 = sample
        v1 = p2 - p1
        v2 = p3 - p1
        normal = np.cross(v1, v2)
        
        if np.linalg.norm(normal) < 1e-6:
            continue
        
        normal = normal / np.linalg.norm(normal)
        d = -np.dot(normal, p1)
        
        # Calculate distances to plane
        distances = np.abs(np.dot(points, normal) + d)
        
        # Find inliers
        inliers = distances < threshold
        count = inliers.sum()
        
        if count > best_count:
            best_count = count
            best_inliers = inliers
    
    if best_count == 0:
        return points  # Return all if RANSAC fails
    
    return points[best_inliers]


def _extract_floor_percentile(
    points: np.ndarray,
    ratio: float
) -> np.ndarray:
    """
    Keep lowest percentile of points by height.
    """
    z = points[:, 2]
    threshold_height = np.percentile(z, ratio * 100)
    floor_mask = z <= threshold_height
    return points[floor_mask]


def extract_floor_points_multi_method(
    predictions: Dict[str, torch.Tensor],
    mask_paths: List[str],
    methods: List[str] = ['adaptive', 'ransac', 'percentile'],
    device: str = "cuda",
    verbose: bool = True,
) -> Dict[str, np.ndarray]:
    """
    Extract floor points using multiple methods for comparison.
    
    Args:
        predictions: VGGT predictions
        mask_paths: Mask paths
        methods: List of methods to try
        device: Device
        verbose: If True, print info
    
    Returns:
        dict mapping method name to floor points
    """
    results = {}
    
    for method in methods:
        if verbose:
            print(f"\n{'='*60}")
            print(f"Method: {method}")
            print('='*60)
        
        floor_points = extract_floor_points(
            predictions=predictions,
            mask_paths=mask_paths,
            method=method,
            device=device,
            verbose=verbose,
        )
        
        results[method] = floor_points
    
    return results


def visualize_floor_extraction_comparison(
    predictions: Dict[str, torch.Tensor],
    floor_points_dict: Dict[str, np.ndarray],
    sample_points: int = 20000,
) -> None:
    """
    Visualize floor extraction results from multiple methods.
    
    Args:
        predictions: VGGT predictions
        floor_points_dict: Dict mapping method name to floor points
        sample_points: Number of points to sample per method
    """
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        print("plotly not installed")
        return
    
    n_methods = len(floor_points_dict)
    
    fig = make_subplots(
        rows=1, cols=n_methods,
        subplot_titles=list(floor_points_dict.keys()),
        specs=[[{'type': 'scatter3d'}] * n_methods],
    )
    
    colors = ['red', 'green', 'blue', 'orange', 'purple']
    
    for idx, (method, floor_points) in enumerate(floor_points_dict.items()):
        if len(floor_points) == 0:
            continue
        
        # Sample
        if len(floor_points) > sample_points:
            indices = np.random.choice(len(floor_points), sample_points, replace=False)
            sampled = floor_points[indices]
        else:
            sampled = floor_points
        
        fig.add_trace(
            go.Scatter3d(
                x=sampled[:, 0],
                y=sampled[:, 1],
                z=sampled[:, 2],
                mode='markers',
                marker=dict(
                    size=2,
                    color=colors[idx % len(colors)],
                    opacity=0.7,
                ),
                name=f"{method} ({len(floor_points):,} pts)",
            ),
            row=1, col=idx+1
        )
    
    fig.update_layout(
        height=600,
        width=500 * n_methods,
        title_text="Floor Extraction Method Comparison",
        showlegend=True,
    )
    
    fig.show()


def save_point_cloud(
    points: np.ndarray,
    output_path: str,
    colors: Optional[np.ndarray] = None,
) -> None:
    """
    Save point cloud to PLY file.
    
    Args:
        points: (N, 3) array of point coordinates
        output_path: Output file path (.ply)
        colors: Optional (N, 3) array of RGB colors (0-255)
    """
    
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    
    if colors is not None:
        if colors.max() > 1.0:
            colors = colors / 255.0
        pcd.colors = o3d.utility.Vector3dVector(colors)
    
    o3d.io.write_point_cloud(str(output_path), pcd)
    print(f"[PointCloud] Saved to {output_path}")
    
def project_and_visualize_floor(
    floor_points: np.ndarray,
    output_path: Optional[str] = None,
    resolution: float = 0.02,  # 每个像素代表2cm
    method: str = 'density',  # 'density', 'height', 'binary'
    figsize: Tuple[int, int] = (12, 10),
    show_plot: bool = True,
) -> np.ndarray:
    """
    Project 3D floor points to 2D top-down view and visualize.
    
    Args:
        floor_points: (N, 3) array of floor point coordinates [x, y, z]
        output_path: Path to save the visualization (None = don't save)
        resolution: Meters per pixel
        method: Visualization method:
            - 'density': Show point density (darker = more points)
            - 'height': Show height/elevation (colormap)
            - 'binary': Binary occupancy map
        figsize: Figure size for matplotlib
        show_plot: If True, display the plot in Jupyter
    
    Returns:
        grid: 2D array representing the floor map
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    
    if len(floor_points) == 0:
        print("[Projection] No floor points to visualize!")
        return np.array([])
    
    # Extract X, Y coordinates (Z is height)
    x = floor_points[:, 0]
    y = floor_points[:, 1]
    z = floor_points[:, 2]
    
    # Get bounds
    x_min, x_max = x.min(), x.max()
    y_min, y_max = y.min(), y.max()
    z_min, z_max = z.min(), z.max()
    
    print(f"[Projection] Point cloud bounds:")
    print(f"  X: [{x_min:.2f}, {x_max:.2f}] m (range: {x_max - x_min:.2f} m)")
    print(f"  Y: [{y_min:.2f}, {y_max:.2f}] m (range: {y_max - y_min:.2f} m)")
    print(f"  Z: [{z_min:.2f}, {z_max:.2f}] m (range: {z_max - z_min:.2f} m)")
    
    # Create 2D grid
    grid_width = int(np.ceil((x_max - x_min) / resolution))
    grid_height = int(np.ceil((y_max - y_min) / resolution))
    
    print(f"[Projection] Grid size: {grid_width} x {grid_height} pixels")
    print(f"[Projection] Resolution: {resolution*100:.1f} cm/pixel")
    
    # Convert points to grid coordinates
    grid_x = ((x - x_min) / resolution).astype(int)
    grid_y = ((y - y_min) / resolution).astype(int)
    
    # Clip to grid bounds
    grid_x = np.clip(grid_x, 0, grid_width - 1)
    grid_y = np.clip(grid_y, 0, grid_height - 1)
    
    # Create visualization based on method
    if method == 'density':
        # Count points per cell
        grid = np.zeros((grid_height, grid_width), dtype=np.float32)
        for gx, gy in zip(grid_x, grid_y):
            grid[gy, gx] += 1
        
        # Normalize for visualization
        if grid.max() > 0:
            grid = grid / grid.max()
        
        cmap = 'hot'
        title = "Floor Point Density (Top-Down View)"
        
    elif method == 'height':
        # Average height per cell
        grid = np.full((grid_height, grid_width), np.nan, dtype=np.float32)
        count_grid = np.zeros((grid_height, grid_width), dtype=np.int32)
        
        for gx, gy, gz in zip(grid_x, grid_y, z):
            if np.isnan(grid[gy, gx]):
                grid[gy, gx] = gz
                count_grid[gy, gx] = 1
            else:
                grid[gy, gx] = (grid[gy, gx] * count_grid[gy, gx] + gz) / (count_grid[gy, gx] + 1)
                count_grid[gy, gx] += 1
        
        # Fill NaN with 0 for visualization
        grid = np.nan_to_num(grid, nan=z_min)
        
        cmap = 'terrain'
        title = "Floor Height Map (Top-Down View)"
        
    elif method == 'binary':
        # Binary occupancy
        grid = np.zeros((grid_height, grid_width), dtype=np.uint8)
        grid[grid_y, grid_x] = 1
        
        cmap = 'gray_r'
        title = "Floor Occupancy Map (Top-Down View)"
        
    else:
        raise ValueError(f"Unknown method: {method}")
    
    # Visualization
    if show_plot:
        fig, ax = plt.subplots(figsize=figsize)
        
        im = ax.imshow(grid, cmap=cmap, origin='lower', aspect='equal')
        
        ax.set_title(title, fontsize=14, pad=20)
        ax.set_xlabel(f"X (m) - Range: {x_max - x_min:.2f}m", fontsize=11)
        ax.set_ylabel(f"Y (m) - Range: {y_max - y_min:.2f}m", fontsize=11)
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        if method == 'density':
            cbar.set_label('Normalized Density', rotation=270, labelpad=20)
        elif method == 'height':
            cbar.set_label('Height (m)', rotation=270, labelpad=20)
        elif method == 'binary':
            cbar.set_label('Occupancy', rotation=270, labelpad=20)
        
        # Add grid dimensions as text
        ax.text(
            0.02, 0.98,
            f"Grid: {grid_width}×{grid_height}\n"
            f"Resolution: {resolution*100:.1f}cm/px\n"
            f"Points: {len(floor_points):,}",
            transform=ax.transAxes,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
            fontsize=9,
        )
        
        # Customize ticks to show actual coordinates
        n_ticks = 5
        x_tick_positions = np.linspace(0, grid_width - 1, n_ticks)
        x_tick_labels = [f"{x_min + pos * resolution:.1f}" for pos in x_tick_positions]
        ax.set_xticks(x_tick_positions)
        ax.set_xticklabels(x_tick_labels)
        
        y_tick_positions = np.linspace(0, grid_height - 1, n_ticks)
        y_tick_labels = [f"{y_min + pos * resolution:.1f}" for pos in y_tick_positions]
        ax.set_yticks(y_tick_positions)
        ax.set_yticklabels(y_tick_labels)
        
        plt.tight_layout()
        
        # Save if requested
        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            print(f"[Projection] Saved to: {output_path}")
        
        plt.show()
    
    return grid


def visualize_floor_multi_view(
    floor_points: np.ndarray,
    output_folder: Optional[str] = None,
    resolution: float = 0.02,
    figsize: Tuple[int, int] = (18, 6),
) -> Dict[str, np.ndarray]:
    """
    Visualize floor points with multiple projection methods side-by-side.
    
    Args:
        floor_points: (N, 3) array of floor points
        output_folder: Folder to save visualizations (None = don't save)
        resolution: Meters per pixel
        figsize: Figure size
    
    Returns:
        dict with keys 'density', 'height', 'binary' containing the grids
    """
    import matplotlib.pyplot as plt
    
    if len(floor_points) == 0:
        print("[Multi-view] No floor points to visualize!")
        return {}
    
    print(f"[Multi-view] Creating multi-view visualization...")
    
    # Create all three projections
    grids = {}
    
    # Create figure with 3 subplots
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    
    methods = ['density', 'height', 'binary']
    titles = [
        'Point Density',
        'Height Map',
        'Binary Occupancy'
    ]
    cmaps = ['hot', 'terrain', 'gray_r']
    
    # Get bounds (same for all)
    x = floor_points[:, 0]
    y = floor_points[:, 1]
    z = floor_points[:, 2]
    
    x_min, x_max = x.min(), x.max()
    y_min, y_max = y.min(), y.max()
    
    grid_width = int(np.ceil((x_max - x_min) / resolution))
    grid_height = int(np.ceil((y_max - y_min) / resolution))
    
    for ax, method, title, cmap in zip(axes, methods, titles, cmaps):
        # Generate grid using project_and_visualize_floor
        grid = project_and_visualize_floor(
            floor_points,
            output_path=None,
            resolution=resolution,
            method=method,
            show_plot=False,
        )
        
        grids[method] = grid
        
        # Plot
        im = ax.imshow(grid, cmap=cmap, origin='lower', aspect='equal')
        ax.set_title(title, fontsize=12)
        ax.set_xlabel('X (m)', fontsize=10)
        ax.set_ylabel('Y (m)', fontsize=10)
        
        # Colorbar
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        
        # Simplified ticks
        n_ticks = 3
        x_tick_positions = np.linspace(0, grid_width - 1, n_ticks)
        x_tick_labels = [f"{x_min + pos * resolution:.1f}" for pos in x_tick_positions]
        ax.set_xticks(x_tick_positions)
        ax.set_xticklabels(x_tick_labels, fontsize=8)
        
        y_tick_positions = np.linspace(0, grid_height - 1, n_ticks)
        y_tick_labels = [f"{y_min + pos * resolution:.1f}" for pos in y_tick_positions]
        ax.set_yticks(y_tick_positions)
        ax.set_yticklabels(y_tick_labels, fontsize=8)
    
    plt.tight_layout()
    
    # Save if requested
    if output_folder:
        output_path = Path(output_folder)
        output_path.mkdir(parents=True, exist_ok=True)
        save_path = output_path / "floor_multi_view.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[Multi-view] Saved to: {save_path}")
    
    plt.show()
    
    return grids


def save_floor_map_image(
    grid: np.ndarray,
    output_path: str,
    colormap: str = 'hot',
) -> None:
    """
    Save floor map grid as an image file (PNG).
    
    Args:
        grid: 2D array from project_and_visualize_floor
        output_path: Output image path
        colormap: Matplotlib colormap name
    """
    import matplotlib.pyplot as plt
    from matplotlib import cm
    
    # Normalize grid to 0-255
    if grid.max() > grid.min():
        grid_norm = (grid - grid.min()) / (grid.max() - grid.min())
    else:
        grid_norm = grid
    
    # Apply colormap
    cmap_func = cm.get_cmap(colormap)
    colored = cmap_func(grid_norm)
    
    # Convert to uint8
    img = (colored[:, :, :3] * 255).astype(np.uint8)
    
    # Save
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_path, img_bgr)
    
    print(f"[Floor Map] Saved image to: {output_path}")