from typing import Optional, List, Dict, Any, Tuple
import numpy as np

def decode_camera_pose(pose_enc: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Decode VGGT pose encoding to camera position and orientation.
    
    Uses VGGT's official conversion function.
    
    Args:
        pose_enc: (N, 9) or (1, N, 9) camera poses
    
    Returns:
        positions: (N, 3) camera positions in world coordinates
        rotations: (N, 3, 3) camera rotation matrices (world to camera)
    """
    import torch
    
    # Ensure correct shape
    if pose_enc.ndim == 2:
        pose_enc = pose_enc[np.newaxis, ...]  # Add batch dimension
    
    if pose_enc.shape[0] != 1:
        raise ValueError(f"Expected batch size 1, got {pose_enc.shape[0]}")
    
    # Convert to tensor
    if not isinstance(pose_enc, torch.Tensor):
        pose_enc = torch.from_numpy(pose_enc)
    
    # Use VGGT's official conversion
    try:
        import sys
        from pathlib import Path
        
        # Add VGGT to path
        vggt_path = Path(__file__).parent.parent.parent / "third_party" / "VGGT"
        if str(vggt_path) not in sys.path:
            sys.path.insert(0, str(vggt_path))
        
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri
        
        # Convert pose_enc to extrinsic/intrinsic
        # image_size doesn't matter for extrinsic extraction
        extrinsic, intrinsic = pose_encoding_to_extri_intri(pose_enc, (518, 518))
        
        # extrinsic shape: [1, N, 3, 4] = [R | t]
        extrinsic = extrinsic.squeeze(0).cpu().numpy()  # [N, 3, 4]
        
        n_cams = extrinsic.shape[0]
        
        positions = []
        rotations = []
        
        for i in range(n_cams):
            # Extract R and t
            R = extrinsic[i, :3, :3]  # [3, 3]
            t = extrinsic[i, :3, 3]   # [3]
            
            # Camera position in world coordinates: -R^T @ t
            cam_pos = -R.T @ t
            
            positions.append(cam_pos)
            rotations.append(R)
        
        return np.array(positions), np.array(rotations)
        
    except ImportError as e:
        print(f"[Warning] Could not import VGGT's pose_encoding_to_extri_intri: {e}")
        print(f"[Warning] Falling back to manual decoding (may be inaccurate)")
        
        # Fallback to manual decoding
        if isinstance(pose_enc, torch.Tensor):
            pose_enc = pose_enc.cpu().numpy()
        
        if pose_enc.ndim == 3:
            pose_enc = pose_enc[0]
        
        n_cams = len(pose_enc)
        
        # Manual decoding (less accurate)
        translation_cam = pose_enc[:, :3].copy()
        rot_6d = pose_enc[:, 3:9].copy()
        
        positions = []
        rotations = []
        
        for i in range(n_cams):
            # Decode 6D rotation
            col1 = rot_6d[i, :3]
            col2 = rot_6d[i, 3:6]
            
            col1 = col1 / (np.linalg.norm(col1) + 1e-8)
            col2 = col2 - np.dot(col2, col1) * col1
            col2 = col2 / (np.linalg.norm(col2) + 1e-8)
            col3 = np.cross(col1, col2)
            
            R = np.column_stack([col1, col2, col3])
            t = translation_cam[i]
            
            # Camera position
            cam_pos = -R.T @ t
            
            positions.append(cam_pos)
            rotations.append(R)
        
        return np.array(positions), np.array(rotations)

def fit_floor_plane(
    floor_points: np.ndarray,
    method: str = 'ransac',  # 'least_squares', 'ransac', 'robust'
    ransac_threshold: float = 0.03,
    ransac_iterations: int = 1000,
    outlier_threshold: float = 0.1,
    refine: bool = True,
    max_points_for_fitting: int = 50000,  # 新增：最大拟合点数
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Fit a plane to floor points.
    
    Args:
        floor_points: (N, 3) array of floor points
        method: Fitting method
        ransac_threshold: RANSAC inlier threshold (meters)
        ransac_iterations: Number of RANSAC iterations
        outlier_threshold: Threshold for removing outliers after fitting
        refine: If True, refine RANSAC result with least squares on inliers
        max_points_for_fitting: Maximum points to use for fitting (downsample if more)
        verbose: If True, print information
    
    Returns:
        dict with plane parameters
    """
    if len(floor_points) < 3:
        raise ValueError("Need at least 3 points to fit a plane")
    
    if verbose:
        print(f"[Plane Fitting] Method: {method}")
        print(f"[Plane Fitting] Input points: {len(floor_points):,}")
    
    # Downsample if too many points
    if len(floor_points) > max_points_for_fitting:
        if verbose:
            print(f"[Plane Fitting] Downsampling to {max_points_for_fitting:,} points for fitting...")
        
        indices = np.random.choice(
            len(floor_points), 
            max_points_for_fitting, 
            replace=False
        )
        points_for_fitting = floor_points[indices]
    else:
        points_for_fitting = floor_points
    
    # Fit plane on downsampled points
    if method == 'least_squares':
        result = _fit_plane_least_squares(points_for_fitting)
    elif method == 'ransac':
        result = _fit_plane_ransac(
            points_for_fitting, ransac_threshold, ransac_iterations, refine,
            max_points_for_ls=10000  # 限制最小二乘的点数
        )
    elif method == 'robust':
        result = _fit_plane_robust(points_for_fitting)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    # Apply the fitted plane to ALL original points for inlier detection
    normal = result['normal']
    d = result['d']
    
    if verbose:
        print(f"[Plane Fitting] Applying plane to all {len(floor_points):,} points...")
    
    # Calculate distances for all points
    distances = np.abs(np.dot(floor_points, normal) + d)
    inliers = distances < outlier_threshold
    
    result['inliers'] = inliers
    result['outlier_threshold'] = outlier_threshold
    
    # Calculate statistics on all points
    inlier_distances = distances[inliers]
    result['rmse'] = np.sqrt(np.mean(inlier_distances ** 2))
    result['max_error'] = inlier_distances.max() if len(inlier_distances) > 0 else 0
    result['mean_error'] = inlier_distances.mean() if len(inlier_distances) > 0 else 0
    
    # Calculate center of inlier points (sample if too many)
    inlier_points = floor_points[inliers]
    if len(inlier_points) > 10000:
        sample_idx = np.random.choice(len(inlier_points), 10000, replace=False)
        result['center'] = inlier_points[sample_idx].mean(axis=0)
    else:
        result['center'] = inlier_points.mean(axis=0) if len(inlier_points) > 0 else floor_points.mean(axis=0)
    
    # Create equation string
    a, b, c = normal
    result['equation'] = f"{a:.4f}x + {b:.4f}y + {c:.4f}z + {d:.4f} = 0"
    
    if verbose:
        print(f"[Plane Fitting] Results:")
        print(f"  Normal: [{normal[0]:.4f}, {normal[1]:.4f}, {normal[2]:.4f}]")
        print(f"  Offset d: {d:.4f}")
        print(f"  Inliers: {inliers.sum():,} / {len(floor_points):,} ({inliers.sum()/len(floor_points)*100:.1f}%)")
        print(f"  RMSE: {result['rmse']:.4f} m")
        print(f"  Mean error: {result['mean_error']:.4f} m")
        print(f"  Max error: {result['max_error']:.4f} m")
    
    return result


def _fit_plane_least_squares(points: np.ndarray, max_points: int = 10000) -> Dict[str, Any]:
    """
    Simple least squares plane fitting with downsampling for large point clouds.
    """
    # Downsample if needed
    if len(points) > max_points:
        indices = np.random.choice(len(points), max_points, replace=False)
        points = points[indices]
    
    # Plane equation: ax + by + cz + d = 0
    # Solve using SVD
    centroid = points.mean(axis=0)
    centered = points - centroid
    
    # SVD on smaller matrix
    _, _, vh = np.linalg.svd(centered)
    normal = vh[-1]  # Last singular vector
    
    # Normalize
    normal = normal / np.linalg.norm(normal)
    
    # Calculate d
    d = -np.dot(normal, centroid)
    
    return {
        'normal': normal,
        'd': d,
        'method': 'least_squares',
    }


def _fit_plane_ransac(
    points: np.ndarray,
    threshold: float,
    iterations: int,
    refine: bool = True,
    max_points_for_ls: int = 10000,
) -> Dict[str, Any]:
    """RANSAC plane fitting with memory-efficient refinement."""
    best_normal = None
    best_d = None
    best_inliers = None
    best_count = 0
    
    for i in range(iterations):
        # Randomly sample 3 points
        idx = np.random.choice(len(points), 3, replace=False)
        sample = points[idx]
        
        # Fit plane to sample
        p1, p2, p3 = sample
        v1 = p2 - p1
        v2 = p3 - p1
        normal = np.cross(v1, v2)
        
        norm = np.linalg.norm(normal)
        if norm < 1e-6:
            continue
        
        normal = normal / norm
        d = -np.dot(normal, p1)
        
        # Find inliers
        distances = np.abs(np.dot(points, normal) + d)
        inliers = distances < threshold
        count = inliers.sum()
        
        if count > best_count:
            best_count = count
            best_normal = normal
            best_d = d
            best_inliers = inliers
    
    result = {
        'normal': best_normal,
        'd': best_d,
        'method': 'ransac',
        'inliers': best_inliers,
    }
    
    # Refine with least squares on SAMPLED inliers
    if refine and best_inliers is not None and best_inliers.sum() > 3:
        inlier_points = points[best_inliers]
        
        # Downsample inliers for refinement
        if len(inlier_points) > max_points_for_ls:
            sample_idx = np.random.choice(len(inlier_points), max_points_for_ls, replace=False)
            inlier_points = inlier_points[sample_idx]
        
        refined = _fit_plane_least_squares(inlier_points, max_points=max_points_for_ls)
        result['normal'] = refined['normal']
        result['d'] = refined['d']
        result['method'] = 'ransac+ls'
    
    return result


def _fit_plane_robust(points: np.ndarray, max_iterations: int = 10, max_points: int = 10000) -> Dict[str, Any]:
    """Iteratively reweighted least squares with downsampling."""
    # Downsample if needed
    if len(points) > max_points:
        indices = np.random.choice(len(points), max_points, replace=False)
        points = points[indices]
    
    # Start with least squares
    result = _fit_plane_least_squares(points, max_points=max_points)
    normal = result['normal']
    d = result['d']
    
    # Iteratively reweight
    for _ in range(max_iterations):
        # Calculate distances
        distances = np.abs(np.dot(points, normal) + d)
        
        # Huber weights
        sigma = np.median(distances)
        weights = np.where(
            distances < sigma,
            1.0,
            sigma / (distances + 1e-6)
        )
        
        # Weighted least squares
        centroid = np.average(points, axis=0, weights=weights)
        centered = points - centroid
        
        # Weighted covariance
        weighted_centered = centered * weights[:, np.newaxis]
        cov = weighted_centered.T @ centered / weights.sum()
        
        # SVD
        _, _, vh = np.linalg.svd(cov)
        normal = vh[-1]
        normal = normal / np.linalg.norm(normal)
        
        d = -np.dot(normal, centroid)
    
    return {
        'normal': normal,
        'd': d,
        'method': 'robust',
    }

def align_floor_to_xy_plane(
    floor_points: np.ndarray,
    plane_result: Dict[str, Any],
    camera_poses: Optional[np.ndarray] = None,
    verbose: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Optional[Tuple[np.ndarray, np.ndarray]]]:
    """
    Align floor plane to XY plane (Z=0).
    
    Args:
        floor_points: (N, 3) floor points
        plane_result: Plane fitting result
        camera_poses: Optional (M, 9) camera pose encodings
        verbose: Print progress
    
    Returns:
        aligned_points: (N, 3) floor points in aligned coordinates
        rotation_matrix: (3, 3) rotation matrix used
        camera_data: Optional tuple of (positions, rotations) for cameras
    """
    
    # Get plane normal
    normal = plane_result['normal']
    
    if verbose:
        print(f"[Alignment] Rotated floor to XY plane")
        print(f"  Original normal: [{normal[0]:.4f}, {normal[1]:.4f}, {normal[2]:.4f}]")
    
    # Compute rotation to align normal with Z axis
    target_normal = np.array([0, 0, 1])
    
    # Rotation axis
    axis = np.cross(normal, target_normal)
    axis_norm = np.linalg.norm(axis)
    
    if axis_norm < 1e-8:
        # Already aligned or opposite
        if np.dot(normal, target_normal) > 0:
            R = np.eye(3)
        else:
            R = np.diag([1, 1, -1])
    else:
        axis = axis / axis_norm
        angle = np.arccos(np.clip(np.dot(normal, target_normal), -1.0, 1.0))
        
        # Rodrigues rotation formula
        K = np.array([
            [0, -axis[2], axis[1]],
            [axis[2], 0, -axis[0]],
            [-axis[1], axis[0], 0]
        ])
        
        R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)
    
    # Apply rotation
    aligned_points = floor_points @ R.T
    
    if verbose:
        print(f"  Target normal:   [{target_normal[0]:.4f}, {target_normal[1]:.4f}, {target_normal[2]:.4f}]")
        print(f"  Floor Z range after alignment: [{aligned_points[:, 2].min():.4f}, {aligned_points[:, 2].max():.4f}] m")
    
    # Process cameras if provided
    camera_data = None
    if camera_poses is not None:
        camera_positions, camera_rotations = decode_camera_pose(camera_poses)
        
        if verbose:
            print(f"[Alignment] Transformed {len(camera_positions)} cameras")
        
        # Apply same rotation to camera positions
        aligned_cam_positions = camera_positions @ R.T
        
        if verbose:
            print(f"  Camera Z range (before projection): [{aligned_cam_positions[:, 2].min():.4f}, {aligned_cam_positions[:, 2].max():.4f}] m")
        
        # 🔑 关键：将相机投影到地板平面上（Z=0平面）
        # 计算平均地板高度
        floor_z_mean = aligned_points[:, 2].mean()
        
        if verbose:
            print(f"  Average floor Z: {floor_z_mean:.4f} m")
        
        # 将相机投影到地板平面（保持 X, Y，设置 Z 为地板高度）
        projected_cam_positions = aligned_cam_positions.copy()
        projected_cam_positions[:, 2] = floor_z_mean  # 🔑 投影到地板平面
        
        if verbose:
            print(f"  Projected cameras to floor plane (Z={floor_z_mean:.4f})")
            print(f"  Camera XY range:")
            print(f"    X: [{projected_cam_positions[:, 0].min():.4f}, {projected_cam_positions[:, 0].max():.4f}]")
            print(f"    Y: [{projected_cam_positions[:, 1].min():.4f}, {projected_cam_positions[:, 1].max():.4f}]")
        
        # Apply rotation to camera orientations
        aligned_cam_rotations = np.array([R @ rot for rot in camera_rotations])
        
        camera_data = (projected_cam_positions, aligned_cam_rotations)
    
    return aligned_points, R, camera_data


def project_floor_to_2d(
    floor_points: np.ndarray,
    plane_result: Dict[str, Any],
    camera_poses: Optional[np.ndarray] = None,  # 新增
    resolution: float = 0.02,
    method: str = 'density',
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 10),
    verbose: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Project floor points to 2D with proper alignment.
    Optionally processes camera poses using the SAME coordinate transformation.
    
    This function transforms 3D floor points to a 2D occupancy grid by:
    1. Rotating points so the fitted floor plane aligns with XY plane (z=0)
    2. Projecting to XY coordinates
    3. Converting to pixel grid
    
    Args:
        floor_points: (N, 3) floor points in VGGT world coordinates
        plane_result: Fitted plane from fit_floor_plane
        camera_poses: Optional (M, 9) camera poses from VGGT predictions['pose_enc']
        resolution: Meters per pixel
        method: 'density', 'binary', or 'height'
        output_path: Path to save visualization
        figsize: Figure size
        verbose: Print detailed information
    
    Returns:
        grid: (H, W) 2D array representing the floor map
        transform_info: Dict containing:
            - 'rotation_matrix': (3, 3) rotation from world to aligned coords
            - 'x_min', 'x_max', 'y_min', 'y_max': Bounds in aligned coords (meters)
            - 'grid_width', 'grid_height': Pixel grid dimensions
            - 'resolution': Meters per pixel
            - 'world_to_pixel': Function to convert (N, 2) world coords to pixels
            - 'pixel_to_world': Function to convert (N, 2) pixels to world coords
            - 'camera_positions': (M, 3) aligned camera positions (if cameras provided)
            - 'camera_rotations': (M, 3, 3) aligned camera rotations (if cameras provided)
    """
    if verbose:
        print(f"\n{'='*60}")
        print("Floor-to-2D Projection Pipeline")
        print(f"{'='*60}")
    
    # ============================================================
    # Step 1: Align floor plane to XY plane (and cameras if provided)
    # ============================================================
    if verbose:
        print(f"\n[Step 1] Aligning floor plane to XY plane")
        print(f"  Input: {len(floor_points):,} floor points")
        if camera_poses is not None:
            print(f"  Input: {len(camera_poses):,} cameras")
    
    aligned_points, rotation_matrix, camera_data = align_floor_to_xy_plane(
        floor_points, plane_result, camera_poses=camera_poses, verbose=verbose
    )
    
    # ============================================================
    # Step 2: Filter to inliers only
    # ============================================================
    if 'inliers' in plane_result:
        n_before = len(aligned_points)
        aligned_points = aligned_points[plane_result['inliers']]
        if verbose:
            print(f"\n[Step 2] Filtering to inliers")
            print(f"  Kept {len(aligned_points):,} / {n_before:,} points "
                  f"({len(aligned_points)/n_before*100:.1f}%)")
    
    # ============================================================
    # Step 3: Project to 2D (drop Z, keep XY)
    # ============================================================
    if verbose:
        print(f"\n[Step 3] Projecting to 2D (dropping Z coordinate)")
    
    points_2d = aligned_points[:, :2]
    
    # ============================================================
    # Step 4: Compute bounds and grid parameters
    # ============================================================
    x_min, x_max = points_2d[:, 0].min(), points_2d[:, 0].max()
    y_min, y_max = points_2d[:, 1].min(), points_2d[:, 1].max()
    
    grid_width = int(np.ceil((x_max - x_min) / resolution))
    grid_height = int(np.ceil((y_max - y_min) / resolution))
    
    if verbose:
        print(f"\n[Step 4] Computing grid parameters")
        print(f"  World bounds (aligned coordinates):")
        print(f"    X: [{x_min:.4f}, {x_max:.4f}] m (range: {x_max - x_min:.4f} m)")
        print(f"    Y: [{y_min:.4f}, {y_max:.4f}] m (range: {y_max - y_min:.4f} m)")
        print(f"  Pixel grid:")
        print(f"    Size: {grid_width} × {grid_height} pixels")
        print(f"    Resolution: {resolution*100:.2f} cm/pixel")
    
    # ============================================================
    # Step 5: Convert to pixel coordinates and rasterize
    # ============================================================
    if verbose:
        print(f"\n[Step 5] Rasterizing to grid (method: {method})")
    
    grid_x = ((points_2d[:, 0] - x_min) / resolution).astype(int)
    grid_y = ((points_2d[:, 1] - y_min) / resolution).astype(int)
    
    grid_x = np.clip(grid_x, 0, grid_width - 1)
    grid_y = np.clip(grid_y, 0, grid_height - 1)
    
    # Create grid
    if method == 'density':
        grid = np.zeros((grid_height, grid_width), dtype=np.float32)
        for gx, gy in zip(grid_x, grid_y):
            grid[gy, gx] += 1
        if grid.max() > 0:
            grid = grid / grid.max()
        cmap = 'hot'
        title = "Floor Point Density (Top-Down View)"
        
    elif method == 'binary':
        grid = np.zeros((grid_height, grid_width), dtype=np.uint8)
        grid[grid_y, grid_x] = 1
        cmap = 'gray_r'
        title = "Floor Occupancy Map (Binary)"
        
    elif method == 'height':
        grid = np.full((grid_height, grid_width), np.nan, dtype=np.float32)
        z_values = aligned_points[:, 2]
        
        for gx, gy, z in zip(grid_x, grid_y, z_values):
            if np.isnan(grid[gy, gx]):
                grid[gy, gx] = z
            else:
                grid[gy, gx] = (grid[gy, gx] + z) / 2
        
        grid = np.nan_to_num(grid, nan=z_values.min())
        cmap = 'terrain'
        title = "Floor Height Map (Top-Down View)"
    else:
        raise ValueError(f"Unknown method: {method}")
    
    if verbose:
        print(f"  Non-zero pixels: {np.count_nonzero(grid):,} / {grid.size:,}")
    
    # ============================================================
    # Step 6: Package transform information
    # ============================================================
    
    def world_to_pixel(world_coords: np.ndarray) -> np.ndarray:
        """Convert aligned world coordinates (meters) to pixel coordinates."""
        pixel_coords = (world_coords - np.array([x_min, y_min])) / resolution
        return pixel_coords
    
    def pixel_to_world(pixel_coords: np.ndarray) -> np.ndarray:
        """Convert pixel coordinates to aligned world coordinates (meters)."""
        world_coords = pixel_coords * resolution + np.array([x_min, y_min])
        return world_coords
    
    transform_info = {
        'rotation_matrix': rotation_matrix,
        'x_min': float(x_min),
        'x_max': float(x_max),
        'y_min': float(y_min),
        'y_max': float(y_max),
        'grid_width': int(grid_width),
        'grid_height': int(grid_height),
        'resolution': float(resolution),
        'world_to_pixel': world_to_pixel,
        'pixel_to_world': pixel_to_world,
        'n_points': len(aligned_points),
        'method': method,
    }
    
    # Add camera data if available
    if camera_data is not None:
        aligned_positions, aligned_rotations = camera_data
        transform_info['camera_positions'] = aligned_positions
        transform_info['camera_rotations'] = aligned_rotations
        
        if verbose:
            print(f"\n[Camera Transform] Processed {len(aligned_positions)} cameras")
            cam_px = world_to_pixel(aligned_positions[:, :2])
            valid_cams = (
                (cam_px[:, 0] >= 0) & (cam_px[:, 0] < grid_width) &
                (cam_px[:, 1] >= 0) & (cam_px[:, 1] < grid_height)
            )
            print(f"  Cameras within map bounds: {valid_cams.sum()} / {len(aligned_positions)}")
    
    # ============================================================
    # Step 7: Visualization (optional)
    # ============================================================
    if output_path or verbose:
        import matplotlib.pyplot as plt
        
        fig, ax = plt.subplots(figsize=figsize)
        
        im = ax.imshow(grid, cmap=cmap, origin='lower', aspect='equal')
        ax.set_title(title, fontsize=14, pad=20)
        ax.set_xlabel(f"X (pixels)", fontsize=11)
        ax.set_ylabel(f"Y (pixels)", fontsize=11)
        
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        if method == 'density':
            cbar.set_label('Normalized Density', rotation=270, labelpad=20)
        elif method == 'binary':
            cbar.set_label('Occupancy', rotation=270, labelpad=20)
        elif method == 'height':
            cbar.set_label('Height (m)', rotation=270, labelpad=20)
        
        # Info box
        info_text = (
            f"Grid: {grid_width}×{grid_height}\n"
            f"Resolution: {resolution*100:.1f}cm/px\n"
            f"Points: {len(aligned_points):,}"
        )
        if camera_data is not None:
            info_text += f"\nCameras: {len(aligned_positions)}"
        
        ax.text(
            0.02, 0.98, info_text,
            transform=ax.transAxes,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
            fontsize=9,
        )
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            if verbose:
                print(f"\n[Visualization] Saved to: {output_path}")
        
        plt.show()
    
    if verbose:
        print(f"\n{'='*60}")
        print("Projection complete!")
        print(f"{'='*60}\n")
    
    return grid, transform_info

def project_points_to_plane(
    points: np.ndarray,
    plane_normal: np.ndarray,
    plane_d: float,
) -> np.ndarray:
    """
    Project 3D points onto a plane.
    
    Args:
        points: (N, 3) array of points
        plane_normal: (3,) plane normal vector
        plane_d: plane offset
    
    Returns:
        projected_points: (N, 3) array of projected points
    """
    # Distance from each point to plane
    distances = (np.dot(points, plane_normal) + plane_d)[:, np.newaxis]
    
    # Project by moving along normal
    projected = points - distances * plane_normal
    
    return projected


def visualize_plane_fit(
    floor_points: np.ndarray,
    plane_result: Dict[str, Any],
    sample_points: int = 20000,
    plane_size: float = 5.0,
    figsize: Tuple[int, int] = (14, 10),
) -> None:
    """
    Visualize floor points with fitted plane.
    
    Args:
        floor_points: (N, 3) floor points
        plane_result: Result from fit_floor_plane
        sample_points: Number of points to visualize
        plane_size: Size of plane mesh to display (meters)
        figsize: Figure size
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        print("plotly not installed")
        return
    
    # Sample points
    if len(floor_points) > sample_points:
        indices = np.random.choice(len(floor_points), sample_points, replace=False)
        sampled = floor_points[indices]
        inliers_sampled = plane_result['inliers'][indices]
    else:
        sampled = floor_points
        inliers_sampled = plane_result['inliers']
    
    fig = go.Figure()
    
    # Inlier points (green)
    fig.add_trace(go.Scatter3d(
        x=sampled[inliers_sampled, 0],
        y=sampled[inliers_sampled, 1],
        z=sampled[inliers_sampled, 2],
        mode='markers',
        marker=dict(size=2, color='green', opacity=0.6),
        name=f"Inliers ({inliers_sampled.sum():,})",
    ))
    
    # Outlier points (red)
    fig.add_trace(go.Scatter3d(
        x=sampled[~inliers_sampled, 0],
        y=sampled[~inliers_sampled, 1],
        z=sampled[~inliers_sampled, 2],
        mode='markers',
        marker=dict(size=2, color='red', opacity=0.6),
        name=f"Outliers ({(~inliers_sampled).sum():,})",
    ))
    
    # Create plane mesh
    normal = plane_result['normal']
    d = plane_result['d']
    center = plane_result['center']
    
    # Create grid for plane
    grid_size = 50
    extent = plane_size
    
    # Find two orthogonal vectors in the plane
    if abs(normal[2]) > 0.9:
        v1 = np.array([1, 0, 0])
    else:
        v1 = np.array([0, 0, 1])
    
    v1 = v1 - np.dot(v1, normal) * normal
    v1 = v1 / np.linalg.norm(v1)
    v2 = np.cross(normal, v1)
    
    # Create mesh grid
    u = np.linspace(-extent, extent, grid_size)
    v = np.linspace(-extent, extent, grid_size)
    U, V = np.meshgrid(u, v)
    
    # Calculate plane points
    X = center[0] + U * v1[0] + V * v2[0]
    Y = center[1] + U * v1[1] + V * v2[1]
    Z = center[2] + U * v1[2] + V * v2[2]
    
    # Add plane
    fig.add_trace(go.Surface(
        x=X, y=Y, z=Z,
        colorscale='Blues',
        showscale=False,
        opacity=0.3,
        name='Fitted Plane',
    ))
    
    # Update layout
    fig.update_layout(
        title=dict(
            text=f"Floor Plane Fit ({plane_result['method']})<br>"
                 f"RMSE: {plane_result['rmse']:.4f}m | "
                 f"Inliers: {plane_result['inliers'].sum():,}/{len(floor_points):,}",
            x=0.5,
            xanchor='center',
        ),
        scene=dict(
            xaxis_title='X (m)',
            yaxis_title='Y (m)',
            zaxis_title='Z (m)',
            aspectmode='data',
        ),
        width=1000,
        height=800,
        showlegend=True,
    )
    
    fig.show()


def flatten_floor_points(
    floor_points: np.ndarray,
    plane_result: Dict[str, Any],
    use_inliers_only: bool = True,
    verbose: bool = True,
) -> np.ndarray:
    """
    Flatten floor points by projecting them onto the fitted plane.
    
    Args:
        floor_points: (N, 3) floor points
        plane_result: Result from fit_floor_plane
        use_inliers_only: If True, only return inlier points
        verbose: If True, print information
    
    Returns:
        flattened_points: (M, 3) flattened points on plane
    """
    normal = plane_result['normal']
    d = plane_result['d']
    inliers = plane_result['inliers']
    
    # Select points
    if use_inliers_only:
        points_to_flatten = floor_points[inliers]
    else:
        points_to_flatten = floor_points
    
    # Project onto plane
    flattened = project_points_to_plane(points_to_flatten, normal, d)
    
    if verbose:
        print(f"[Flattening] Flattened {len(flattened):,} points")
        z_std_before = points_to_flatten[:, 2].std()
        z_std_after = flattened[:, 2].std()
        print(f"  Z std before: {z_std_before:.4f} m")
        print(f"  Z std after: {z_std_after:.6f} m")
        print(f"  Improvement: {(1 - z_std_after/z_std_before)*100:.2f}%")
    
    return flattened

def extract_floor_contour(
    floor_points: np.ndarray,
    plane_result: Dict[str, Any],
    resolution: float = 0.01,  # 1cm per pixel for high resolution
    simplify_tolerance: float = 0.05,  # Simplification tolerance in meters
    line_thickness: int = 2,
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 10),
    verbose: bool = True,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    Extract floor boundary contour and create black-line-white-background image.
    
    Args:
        floor_points: (N, 3) floor points
        plane_result: Fitted plane from fit_floor_plane
        resolution: Meters per pixel (smaller = higher resolution)
        simplify_tolerance: Douglas-Peucker simplification tolerance (meters)
        line_thickness: Line thickness in pixels
        output_path: Path to save the image
        figsize: Figure size
        verbose: If True, print information
    
    Returns:
        image: White background with black contour lines
        contours: List of contour arrays
    """
    import cv2
    
    # Step 1: Align to XY plane
    aligned_points, _ = align_floor_to_xy_plane(
        floor_points, plane_result, verbose=False
    )
    
    # Use inliers only
    if 'inliers' in plane_result:
        aligned_points = aligned_points[plane_result['inliers']]
    
    # Flatten to 2D
    points_2d = aligned_points[:, :2]  # Take X, Y only
    
    if verbose:
        print(f"[Contour] Processing {len(points_2d):,} points")
    
    # Step 2: Get bounds
    x_min, y_min = points_2d.min(axis=0)
    x_max, y_max = points_2d.max(axis=0)
    
    width_m = x_max - x_min
    height_m = y_max - y_min
    
    grid_width = int(np.ceil(width_m / resolution))
    grid_height = int(np.ceil(height_m / resolution))
    
    if verbose:
        print(f"[Contour] Floor size: {width_m:.2f}m x {height_m:.2f}m")
        print(f"[Contour] Image size: {grid_width} x {grid_height} pixels")
        print(f"[Contour] Resolution: {resolution*100:.1f} cm/pixel")
    
    # Step 3: Create binary occupancy grid
    grid_x = ((points_2d[:, 0] - x_min) / resolution).astype(int)
    grid_y = ((points_2d[:, 1] - y_min) / resolution).astype(int)
    
    grid_x = np.clip(grid_x, 0, grid_width - 1)
    grid_y = np.clip(grid_y, 0, grid_height - 1)
    
    binary_grid = np.zeros((grid_height, grid_width), dtype=np.uint8)
    binary_grid[grid_y, grid_x] = 255
    
    # Step 4: Morphological operations to clean up and close gaps
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    
    # Close small gaps
    binary_grid = cv2.morphologyEx(binary_grid, cv2.MORPH_CLOSE, kernel, iterations=2)
    
    # Fill holes
    binary_grid = cv2.morphologyEx(binary_grid, cv2.MORPH_CLOSE, kernel, iterations=3)
    
    # Dilate slightly to ensure connectivity
    binary_grid = cv2.dilate(binary_grid, kernel, iterations=1)
    
    if verbose:
        print(f"[Contour] Applied morphological operations")
    
    # Step 5: Find contours
    contours, hierarchy = cv2.findContours(
        binary_grid, 
        cv2.RETR_EXTERNAL,  # Only external contours
        cv2.CHAIN_APPROX_SIMPLE
    )
    
    if verbose:
        print(f"[Contour] Found {len(contours)} contours")
    
    # Filter out very small contours
    min_area = (0.1 / resolution) ** 2  # 0.1m x 0.1m minimum
    filtered_contours = [c for c in contours if cv2.contourArea(c) > min_area]
    
    if verbose:
        print(f"[Contour] Kept {len(filtered_contours)} contours after filtering")
    
    # Step 6: Simplify contours (Douglas-Peucker algorithm)
    epsilon = simplify_tolerance / resolution  # Convert to pixels
    simplified_contours = []
    
    for contour in filtered_contours:
        simplified = cv2.approxPolyDP(contour, epsilon, closed=True)
        simplified_contours.append(simplified)
        if verbose:
            print(f"  Contour: {len(contour)} points -> {len(simplified)} points")
    
    # Step 7: Create output image (white background, black lines)
    output_image = np.ones((grid_height, grid_width), dtype=np.uint8) * 255
    
    # Draw contours in black
    cv2.drawContours(
        output_image, 
        simplified_contours, 
        -1,  # Draw all contours
        color=0,  # Black
        thickness=line_thickness
    )
    
    # Step 8: Visualize
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Left: Binary occupancy
    axes[0].imshow(binary_grid, cmap='gray', origin='lower')
    axes[0].set_title('Binary Occupancy Grid', fontsize=12)
    axes[0].axis('off')
    
    # Right: Contour (black on white)
    axes[1].imshow(output_image, cmap='gray', origin='lower')
    axes[1].set_title('Floor Contour (Black on White)', fontsize=12)
    axes[1].axis('off')
    
    # Add scale bar
    scale_bar_length_m = 1.0  # 1 meter
    scale_bar_length_px = scale_bar_length_m / resolution
    
    if scale_bar_length_px < grid_width - 40:  # Only add if fits
        x_pos = grid_width - scale_bar_length_px - 20
        y_pos = 20
        
        axes[1].plot(
            [x_pos, x_pos + scale_bar_length_px],
            [y_pos, y_pos],
            'k-', linewidth=3
        )
        axes[1].text(
            x_pos + scale_bar_length_px / 2, y_pos + 15,
            f'{scale_bar_length_m}m',
            ha='center', fontsize=10
        )
    
    plt.tight_layout()
    
    # Save if requested
    if output_path:
        cv2.imwrite(output_path, output_image)
        if verbose:
            print(f"[Contour] Saved to: {output_path}")
    
    plt.show()
    
    # Step 9: Convert contours back to real-world coordinates
    real_contours = []
    for contour in simplified_contours:
        real_contour = np.zeros((len(contour), 2), dtype=np.float32)
        for i, point in enumerate(contour):
            x_px, y_px = point[0]
            real_x = x_px * resolution + x_min
            real_y = y_px * resolution + y_min
            real_contour[i] = [real_x, real_y]
        real_contours.append(real_contour)
    
    return output_image, real_contours


def save_floor_contour_svg(
    contours: List[np.ndarray],
    output_path: str,
    scale: float = 100,  # pixels per meter in SVG
    line_width: float = 2.0,
    verbose: bool = True,
) -> None:
    """
    Save floor contours as SVG (vector format).
    
    Args:
        contours: List of contour arrays in real-world coordinates (meters)
        output_path: Output SVG file path
        scale: Pixels per meter in the SVG
        line_width: Line width in SVG units
        verbose: If True, print information
    """
    try:
        import svgwrite
    except ImportError:
        if verbose:
            print("[SVG] svgwrite not installed. Install with: pip install svgwrite")
        return
    
    if len(contours) == 0:
        if verbose:
            print("[SVG] No contours to save")
        return
    
    # Find bounds
    all_points = np.vstack(contours)
    x_min, y_min = all_points.min(axis=0)
    x_max, y_max = all_points.max(axis=0)
    
    width = (x_max - x_min) * scale
    height = (y_max - y_min) * scale
    
    # Create SVG
    dwg = svgwrite.Drawing(output_path, size=(f'{width}px', f'{height}px'))
    
    # White background
    dwg.add(dwg.rect(insert=(0, 0), size=(width, height), fill='white'))
    
    # Draw contours
    for contour in contours:
        # Convert to SVG coordinates (flip Y axis)
        svg_points = []
        for x, y in contour:
            svg_x = (x - x_min) * scale
            svg_y = height - (y - y_min) * scale  # Flip Y
            svg_points.append((svg_x, svg_y))
        
        # Create polyline
        dwg.add(dwg.polyline(
            points=svg_points,
            stroke='black',
            stroke_width=line_width,
            fill='none',
            stroke_linejoin='round',
            stroke_linecap='round'
        ))
    
    dwg.save()
    
    if verbose:
        print(f"[SVG] Saved vector contour to: {output_path}")
        print(f"  Size: {width:.0f} x {height:.0f} pixels")
        print(f"  Scale: {scale} px/m")


def export_floor_plan_formats(
    floor_points: np.ndarray,
    plane_result: Dict[str, Any],
    output_folder: str,
    basename: str = "floor_plan",
    resolution: float = 0.01,
    line_thickness: int = 2,
    save_svg: bool = True,
    verbose: bool = True,
) -> Dict[str, str]:
    """
    Export floor plan in multiple formats (PNG, SVG).
    
    Args:
        floor_points: Floor points
        plane_result: Fitted plane
        output_folder: Output folder
        basename: Base filename
        resolution: Resolution in meters per pixel
        line_thickness: Line thickness
        save_svg: If True, also save SVG format
        verbose: Print information
    
    Returns:
        dict mapping format to file path
    """
    from pathlib import Path
    
    output_path = Path(output_folder)
    output_path.mkdir(parents=True, exist_ok=True)
    
    paths = {}
    
    # PNG format
    png_path = output_path / f"{basename}.png"
    image, contours = extract_floor_contour(
        floor_points=floor_points,
        plane_result=plane_result,
        resolution=resolution,
        line_thickness=line_thickness,
        output_path=str(png_path),
        verbose=verbose,
    )
    paths['png'] = str(png_path)
    
    # SVG format (optional)
    if save_svg:
        svg_path = output_path / f"{basename}.svg"
        save_floor_contour_svg(
            contours=contours,
            output_path=str(svg_path),
            scale=100,  # 100 px/m
            line_width=2.0,
            verbose=verbose,
        )
        paths['svg'] = str(svg_path)
    
    if verbose:
        print(f"\n[Export] Floor plan exported:")
        for fmt, path in paths.items():
            print(f"  {fmt.upper()}: {path}")
    
    return paths