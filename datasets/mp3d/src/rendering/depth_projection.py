"""
Depth-based semantic projection for walkable mask generation.

This is the most direct method:
1. Load depth image (ground truth visible surface)
2. Back-project each pixel to 3D using depth + camera params
3. Find nearest mesh face for each 3D point
4. Get semantic label from mesh

No raycast needed - depth image IS the visible surface!
"""

import numpy as np
import cv2
import open3d as o3d
from scipy.spatial import cKDTree
from typing import Tuple, Dict, Optional
import os


class DepthProjectionRenderer:
    """
    Generate walkable masks by projecting depth images to 3D mesh semantics.

    This is more accurate than raycast because:
    - Depth image = ground truth visible surface
    - No raycast precision issues
    - No occlusion ambiguity
    """

    def __init__(
        self,
        normal_cos_thr: float = 0.94,
        clearance_height: float = 1.6,
        level_band: float = 0.25,
        up_axis: str = "z",
        height_margin: float = 0.0,
        depth_scale: float = 4000.0,  # Matterport depth scale (4000 = 1 meter)
        max_depth: float = 10.0,  # meters
    ):
        self.normal_cos_thr = normal_cos_thr
        self.clearance_height = clearance_height
        self.level_band = level_band
        self.height_margin = height_margin
        self.up_axis_idx = "xyz".index(up_axis)
        self.up_axis = up_axis
        self.depth_scale = depth_scale
        self.max_depth = max_depth

        self.up_vec = np.zeros(3, dtype=np.float32)
        self.up_vec[self.up_axis_idx] = 1.0

        # Mesh data
        self._vertices: Optional[np.ndarray] = None
        self._faces: Optional[np.ndarray] = None
        self._face_centers: Optional[np.ndarray] = None
        self._face_normals: Optional[np.ndarray] = None
        self._face_is_walkable: Optional[np.ndarray] = None
        self._face_is_level: Optional[np.ndarray] = None
        self._kdtree: Optional[cKDTree] = None

        # Open3D scene for clearance check
        self._o3d_scene: Optional[o3d.t.geometry.RaycastingScene] = None

    def load_mesh(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        face_is_walkable: np.ndarray,
        face_is_level: np.ndarray,
    ):
        """Load mesh and build spatial index."""
        self._vertices = vertices.astype(np.float32)
        self._faces = faces.astype(np.int64)
        self._face_is_walkable = face_is_walkable.astype(bool)
        self._face_is_level = face_is_level.astype(bool)

        # Compute face centers for nearest neighbor search
        v0 = vertices[faces[:, 0]]
        v1 = vertices[faces[:, 1]]
        v2 = vertices[faces[:, 2]]
        self._face_centers = ((v0 + v1 + v2) / 3).astype(np.float32)

        # Compute face normals
        normals = np.cross(v1 - v0, v2 - v0)
        norms = np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
        self._face_normals = (normals / norms).astype(np.float32)

        # Build KD-tree for fast nearest neighbor
        self._kdtree = cKDTree(self._face_centers)

        # Build Open3D scene for clearance raycast
        mesh_t = o3d.t.geometry.TriangleMesh(
            o3d.core.Tensor(vertices.astype(np.float32), dtype=o3d.core.Dtype.Float32),
            o3d.core.Tensor(faces.astype(np.int32), dtype=o3d.core.Dtype.Int32),
        )
        self._o3d_scene = o3d.t.geometry.RaycastingScene()
        self._o3d_scene.add_triangles(mesh_t)

    def _load_depth(self, depth_path: str) -> np.ndarray:
        """Load and convert depth image to meters."""
        depth_raw = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        if depth_raw is None:
            raise FileNotFoundError(f"Cannot load depth: {depth_path}")

        # Convert to float meters
        depth = depth_raw.astype(np.float32) / self.depth_scale

        # Invalid depth = 0
        depth[depth_raw == 0] = 0
        depth[depth > self.max_depth] = 0

        return depth

    def _backproject(
        self,
        depth: np.ndarray,
        K: np.ndarray,
        C2W: np.ndarray,
    ) -> np.ndarray:
        """
        Back-project depth image to 3D world coordinates.

        Returns: (H, W, 3) world coordinates, invalid pixels have NaN
        """
        H, W = depth.shape

        # Pixel grid
        u = np.arange(W, dtype=np.float32)
        v = np.arange(H, dtype=np.float32)
        uu, vv = np.meshgrid(u, v)

        # Intrinsics
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]

        # Camera coordinates
        z = depth
        x = (uu - cx) * z / fx
        y = (vv - cy) * z / fy

        # Stack to (H, W, 3)
        pts_cam = np.stack([x, y, z], axis=-1)

        # Transform to world
        R = C2W[:3, :3]
        t = C2W[:3, 3]

        # Reshape for matrix multiply
        pts_cam_flat = pts_cam.reshape(-1, 3)
        pts_world_flat = (pts_cam_flat @ R.T) + t
        pts_world = pts_world_flat.reshape(H, W, 3)

        # Mark invalid
        invalid = depth <= 0
        pts_world[invalid] = np.nan

        return pts_world

    def render_mask(
        self,
        depth_path: str,
        K: np.ndarray,
        RT: np.ndarray,
        rt_is_cam_to_world: bool = True,
    ) -> Dict[str, np.ndarray]:
        """
        Generate walkable mask from depth image.

        Args:
            depth_path: Path to depth PNG
            K: (3, 3) intrinsic matrix
            RT: (4, 4) camera transform
            rt_is_cam_to_world: True if RT is camera-to-world

        Returns:
            Dictionary with 'mask' key
        """
        if self._kdtree is None:
            raise RuntimeError("Mesh not loaded")

        # Load depth
        depth = self._load_depth(depth_path)
        H, W = depth.shape

        # Get camera-to-world
        if rt_is_cam_to_world:
            C2W = RT.astype(np.float32)
        else:
            C2W = np.linalg.inv(RT).astype(np.float32)

        cam_center = C2W[:3, 3]
        cam_height = cam_center[self.up_axis_idx]

        # Back-project to 3D
        pts_world = self._backproject(depth, K, C2W)

        # Find valid pixels
        valid = ~np.isnan(pts_world[:, :, 0])

        # Query nearest mesh face for each valid point
        valid_pts = pts_world[valid]  # (N, 3)

        # IMPORTANT: Only consider points near floor level!
        # Walkable surfaces are typically below camera height
        floor_height_max = cam_height - 0.5  # At least 0.5m below camera
        is_low = valid_pts[:, self.up_axis_idx] < floor_height_max

        # KD-tree query
        distances, face_ids = self._kdtree.query(valid_pts, k=1)

        # Filter by distance (point should be close to face)
        close_enough = distances < 0.15  # 15cm tolerance (slightly larger)

        # Get face attributes
        is_walkable = self._face_is_walkable[face_ids] & close_enough
        is_level = self._face_is_level[face_ids]
        face_normals = self._face_normals[face_ids]

        # Normal filter
        cos_angle = (face_normals * self.up_vec).sum(axis=-1)
        is_horizontal = cos_angle >= self.normal_cos_thr

        # Height filter
        surface_height = valid_pts[:, self.up_axis_idx]
        is_below_camera = surface_height <= (cam_height + self.height_margin)

        # Combine filters - MUST include is_low to only consider floor-level points
        candidate = is_walkable & is_horizontal & is_below_camera & is_low

        # Level filter for floor-type faces
        level_candidate = candidate & is_level
        if level_candidate.any():
            candidate_heights = surface_height[level_candidate]
            if len(candidate_heights) > 10:
                floor_height = np.quantile(candidate_heights, 0.1)
                is_same_level = np.abs(surface_height - floor_height) <= self.level_band
            else:
                is_same_level = np.ones(len(valid_pts), dtype=bool)
        else:
            is_same_level = np.ones(len(valid_pts), dtype=bool)

        level_filtered = level_candidate & is_same_level
        non_level_walkable = candidate & ~is_level
        pre_clearance = non_level_walkable | level_filtered

        # Clearance filter
        final_valid = self._apply_clearance_filter(valid_pts, pre_clearance)

        # Build output mask
        mask = np.zeros((H, W), dtype=np.uint8)
        valid_indices = np.where(valid)
        mask[valid_indices[0][final_valid], valid_indices[1][final_valid]] = 255

        # Morphological cleanup
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_small)

        return {'mask': mask}

    def _apply_clearance_filter(
        self,
        points: np.ndarray,
        mask: np.ndarray,
        eps: float = 0.02,
    ) -> np.ndarray:
        """Apply clearance filter using upward raycast."""
        indices = np.where(mask)[0]
        if len(indices) == 0:
            return mask

        P = points[indices].astype(np.float32)
        origins = P + self.up_vec[None, :] * eps
        dirs = np.tile(self.up_vec[None, :], (len(P), 1))

        rays = np.concatenate([origins, dirs], axis=1).astype(np.float32)
        ans = self._o3d_scene.cast_rays(o3d.core.Tensor(rays, dtype=o3d.core.Dtype.Float32))
        t_hit = ans["t_hit"].numpy()

        blocked = np.isfinite(t_hit) & (t_hit > 0) & (t_hit < self.clearance_height)
        keep = ~blocked

        out = mask.copy()
        out[indices[~keep]] = False
        return out


def process_scan_depth(
    scan_id: str,
    scan_dir: str,
    reg_dir: str,
    img_dir: str,
    depth_dir: str,
    out_root: str,
    rules,
    config: dict,
    verbose: bool = False,
):
    """
    Process a scan using depth-based projection.
    """
    import os
    from tqdm import tqdm
    from PIL import Image

    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from pipeline.build_mesh import merge_all_regions, compute_face_normals
    from pipeline.make_mask import group_views_by_pano
    from mp3d.io_zip import open_intrinsics_zip, open_poses_zip, load_camera_params_from_zips
    from pipeline.montage import overlay_green, resize_keep_aspect, make_montage

    # Build mesh
    if verbose:
        print(f"[{scan_id}] Building mesh...")

    V, F, face_is_walkable, face_is_level, info = merge_all_regions(scan_id, reg_dir, rules)

    # Apply global normal filter
    face_normals = compute_face_normals(V, F)
    up = np.zeros(3, dtype=np.float32)
    up["xyz".index(config.get("up_axis", "z"))] = 1.0
    normal_cos_thr = config.get("normal_cos_thr", 0.94)
    dots = face_normals @ up
    normal_ok = dots >= normal_cos_thr
    face_is_walkable = face_is_walkable & normal_ok
    face_is_level = face_is_level & normal_ok

    if verbose:
        print(f"  Vertices: {len(V)}, Faces: {len(F)}, Walkable: {face_is_walkable.sum()}")

    # Initialize renderer
    renderer = DepthProjectionRenderer(
        normal_cos_thr=normal_cos_thr,
        clearance_height=config.get("clearance_height", 1.6),
        level_band=config.get("level_band", 0.25),
        up_axis=config.get("up_axis", "z"),
        height_margin=config.get("height_margin", 0.0),
    )
    renderer.load_mesh(V, F, face_is_walkable, face_is_level)

    # Get panoramas
    panos = group_views_by_pano(img_dir)
    if verbose:
        print(f"[{scan_id}] Processing {len(panos)} panoramas")

    z_intr = open_intrinsics_zip(scan_dir)
    z_pose = open_poses_zip(scan_dir)

    rt_is_cam_to_world = config.get("rt_is_cam_to_world", True)
    cols = config.get("cols", 6)
    thumb_w = config.get("thumb_w", 480)

    for pano in tqdm(panos, desc=f"[{scan_id}]", disable=not verbose):
        pano_id = pano.pano_id
        out_mask_dir = os.path.join(out_root, "masks", scan_id, pano_id)
        out_montage_path = os.path.join(out_root, "montages", f"{scan_id}_{pano_id}_montage.png")
        os.makedirs(out_mask_dir, exist_ok=True)
        os.makedirs(os.path.dirname(out_montage_path), exist_ok=True)

        overlays = []
        titles = []

        for img_id in pano.img_ids:
            img_path = pano.img_paths[img_id]
            mask_path = os.path.join(out_mask_dir, f"{img_id}.png")

            # Convert img_id (i0_0) to depth_id (d0_0)
            depth_id = img_id.replace('i', 'd')
            depth_path = os.path.join(depth_dir, f"{pano_id}_{depth_id}.png")

            if not os.path.exists(depth_path):
                if verbose:
                    print(f"[WARN] Depth not found: {depth_path}")
                # Fallback: empty mask
                img = np.array(Image.open(img_path).convert("RGB"))
                mask_u8 = np.zeros((img.shape[0], img.shape[1]), dtype=np.uint8)
                cv2.imwrite(mask_path, mask_u8)
                overlays.append(resize_keep_aspect(img, thumb_w))
                titles.append(f"{img_id} NO_DEPTH")
                continue

            try:
                K, RT, img_w, img_h = load_camera_params_from_zips(
                    scan_id, pano_id, img_id, z_intr, z_pose
                )

                result = renderer.render_mask(
                    depth_path=depth_path,
                    K=K,
                    RT=RT,
                    rt_is_cam_to_world=rt_is_cam_to_world,
                )

                mask_u8 = result['mask']
                cv2.imwrite(mask_path, mask_u8)

                img = np.array(Image.open(img_path).convert("RGB"))
                cov = 100.0 * (mask_u8 > 0).sum() / (mask_u8.size + 1e-9)
                overlays.append(resize_keep_aspect(overlay_green(img, mask_u8), thumb_w))
                titles.append(f"{img_id}  {cov:.1f}%")

            except Exception as e:
                if verbose:
                    print(f"[WARN] [{scan_id} {pano_id} {img_id}] failed: {e}")
                img = np.array(Image.open(img_path).convert("RGB"))
                mask_u8 = np.zeros((img.shape[0], img.shape[1]), dtype=np.uint8)
                cv2.imwrite(mask_path, mask_u8)
                overlays.append(resize_keep_aspect(img, thumb_w))
                titles.append(f"{img_id}  ERR")

        if overlays:
            make_montage(overlays, titles, cols, out_montage_path)

    z_intr.close()
    z_pose.close()
