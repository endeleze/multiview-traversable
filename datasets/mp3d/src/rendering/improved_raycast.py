"""
Improved Open3D raycast pipeline for walkable mask generation.

This is a fallback for when PyTorch3D is not available.
Key improvements over the original pipeline:
- Better upsampling (bilinear + morphology instead of nearest neighbor)
- Optional stride=1 for full resolution (slower but no holes)
- Cleaner code structure
"""

import numpy as np
import cv2
import open3d as o3d
from typing import Tuple, Dict, Optional


def up_vector(up_axis: str) -> np.ndarray:
    """Get unit vector for up axis."""
    v = np.zeros(3, dtype=np.float32)
    v["xyz".index(up_axis)] = 1.0
    return v


class ImprovedRaycastRenderer:
    """
    Improved Open3D-based raycast renderer.

    Uses full resolution rendering when possible, and better interpolation
    when stride > 1 is needed for speed.
    """

    def __init__(
        self,
        normal_cos_thr: float = 0.94,
        clearance_height: float = 1.6,
        level_band: float = 0.25,
        up_axis: str = "z",
        height_margin: float = 0.0,
        stride: int = 1,  # 1 = full resolution (slower), 2 = half resolution (faster)
    ):
        self.normal_cos_thr = normal_cos_thr
        self.clearance_height = clearance_height
        self.level_band = level_band
        self.height_margin = height_margin
        self.up_axis = up_axis
        self.up_axis_idx = "xyz".index(up_axis)
        self.stride = stride

        self.up_vec = up_vector(up_axis)

        # Cached data
        self._scene: Optional[o3d.t.geometry.RaycastingScene] = None
        self._face_is_walkable: Optional[np.ndarray] = None
        self._face_is_level: Optional[np.ndarray] = None
        self._face_normals: Optional[np.ndarray] = None

    def load_mesh(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        face_is_walkable: np.ndarray,
        face_is_level: np.ndarray,
    ):
        """Load mesh and build raycast scene."""
        # Build Open3D raycast scene
        mesh_t = o3d.t.geometry.TriangleMesh(
            o3d.core.Tensor(vertices.astype(np.float32), dtype=o3d.core.Dtype.Float32),
            o3d.core.Tensor(faces.astype(np.int32), dtype=o3d.core.Dtype.Int32),
        )
        self._scene = o3d.t.geometry.RaycastingScene()
        self._scene.add_triangles(mesh_t)

        # Store face attributes
        self._face_is_walkable = face_is_walkable.astype(bool)
        self._face_is_level = face_is_level.astype(bool)

        # Compute face normals
        v0 = vertices[faces[:, 0]]
        v1 = vertices[faces[:, 1]]
        v2 = vertices[faces[:, 2]]
        normals = np.cross(v1 - v0, v2 - v0)
        norms = np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
        self._face_normals = (normals / norms).astype(np.float32)

    def _build_rays(
        self,
        K: np.ndarray,
        C2W: np.ndarray,
        H: int,
        W: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Build rays in world coordinates.

        Returns:
            rays: (Hs*Ws, 6) - [origin, direction]
            cam_center: (3,) - camera center in world
            grid_shape: (Hs, Ws) - shape of ray grid
        """
        stride = self.stride
        Hs = (H + stride - 1) // stride
        Ws = (W + stride - 1) // stride

        # Camera center
        R = C2W[:3, :3]
        t = C2W[:3, 3]

        # Intrinsics
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]

        # Pixel grid (center of each strided pixel)
        u = np.arange(0, W, stride).astype(np.float32) + stride / 2 - 0.5
        v = np.arange(0, H, stride).astype(np.float32) + stride / 2 - 0.5
        uu, vv = np.meshgrid(u, v)

        # Camera-space directions
        x = (uu - cx) / fx
        y = (vv - cy) / fy
        z = np.ones_like(x)

        dirs_cam = np.stack([x, y, z], axis=-1)  # (Hs, Ws, 3)
        dirs_cam = dirs_cam / np.linalg.norm(dirs_cam, axis=-1, keepdims=True)

        # World-space directions
        dirs_world = (dirs_cam @ R.T).astype(np.float32)  # (Hs, Ws, 3)

        # Build rays
        origins = np.broadcast_to(t, (Hs, Ws, 3)).astype(np.float32)
        rays = np.concatenate([
            origins.reshape(-1, 3),
            dirs_world.reshape(-1, 3)
        ], axis=1)

        return rays, t.astype(np.float32), (Hs, Ws)

    def render_mask(
        self,
        K: np.ndarray,
        RT: np.ndarray,
        image_size: Tuple[int, int],
        rt_is_cam_to_world: bool = True,
    ) -> Dict[str, np.ndarray]:
        """
        Render walkable mask.

        Args:
            K: (3, 3) intrinsic matrix
            RT: (4, 4) camera transform
            image_size: (H, W)
            rt_is_cam_to_world: True if RT transforms camera to world

        Returns:
            Dictionary with 'mask' key containing (H, W) uint8 array
        """
        if self._scene is None:
            raise RuntimeError("Mesh not loaded")

        H, W = image_size

        # Get camera-to-world transform
        if rt_is_cam_to_world:
            C2W = RT.astype(np.float32)
        else:
            C2W = np.linalg.inv(RT).astype(np.float32)

        cam_center = C2W[:3, 3]
        cam_height = cam_center[self.up_axis_idx]

        # Build and cast rays
        rays, _, (Hs, Ws) = self._build_rays(K, C2W, H, W)
        ans = self._scene.cast_rays(o3d.core.Tensor(rays, dtype=o3d.core.Dtype.Float32))

        prim_ids = ans["primitive_ids"].numpy().reshape(Hs, Ws)
        t_hit = ans["t_hit"].numpy().reshape(Hs, Ws)

        # Compute world positions
        rays_o = rays[:, :3].reshape(Hs, Ws, 3)
        rays_d = rays[:, 3:].reshape(Hs, Ws, 3)
        points_world = rays_o + rays_d * t_hit[..., None]

        # Valid hits
        hit_mask = prim_ids >= 0

        # Get face attributes for hit pixels
        prim_ids_safe = np.clip(prim_ids, 0, len(self._face_is_walkable) - 1)

        # 1. Walkable filter
        is_walkable = self._face_is_walkable[prim_ids_safe] & hit_mask

        # 2. Normal filter
        face_normals = self._face_normals[prim_ids_safe]
        cos_angle = (face_normals * self.up_vec).sum(axis=-1)
        is_horizontal = cos_angle >= self.normal_cos_thr

        # 3. Height filter
        surface_height = points_world[..., self.up_axis_idx]
        is_below_camera = surface_height <= (cam_height + self.height_margin)

        # 4. Level filter
        is_level_face = self._face_is_level[prim_ids_safe]
        candidate_mask = hit_mask & is_walkable & is_horizontal & is_below_camera

        # Same-level filter for floor-type faces
        level_candidate = candidate_mask & is_level_face
        if level_candidate.any():
            candidate_heights = surface_height[level_candidate]
            if len(candidate_heights) > 10:
                floor_height = np.quantile(candidate_heights, 0.1)
                is_same_level = np.abs(surface_height - floor_height) <= self.level_band
            else:
                is_same_level = np.ones_like(hit_mask, dtype=bool)
        else:
            is_same_level = np.ones_like(hit_mask, dtype=bool)

        level_filtered = level_candidate & is_same_level
        non_level_walkable = candidate_mask & ~is_level_face
        pre_clearance = non_level_walkable | level_filtered

        # 5. Clearance filter
        final_mask_small = self._apply_clearance_filter(pre_clearance, points_world)

        # Upsample to full resolution if needed
        if self.stride > 1:
            # Use better interpolation: bilinear for smooth edges
            mask_float = final_mask_small.astype(np.float32)
            mask_up = cv2.resize(mask_float, (W, H), interpolation=cv2.INTER_LINEAR)
            # Threshold at 0.3 for binary (slightly lower to avoid losing edges)
            mask_full = (mask_up > 0.3).astype(np.uint8) * 255
        else:
            mask_full = final_mask_small.astype(np.uint8) * 255

        # Always apply morphological cleanup to fill small holes
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask_full = cv2.morphologyEx(mask_full, cv2.MORPH_CLOSE, kernel)
        kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask_full = cv2.morphologyEx(mask_full, cv2.MORPH_OPEN, kernel_small)

        return {'mask': mask_full}

    def _apply_clearance_filter(
        self,
        mask: np.ndarray,
        world_pos: np.ndarray,
        eps: float = 0.02,
    ) -> np.ndarray:
        """Apply clearance filter using upward raycast."""
        ys, xs = np.where(mask)
        if len(xs) == 0:
            return mask

        P = world_pos[ys, xs, :].astype(np.float32)
        origins = P + self.up_vec[None, :] * eps
        dirs = np.tile(self.up_vec[None, :], (len(P), 1))

        rays = np.concatenate([origins, dirs], axis=1).astype(np.float32)
        ans = self._scene.cast_rays(o3d.core.Tensor(rays, dtype=o3d.core.Dtype.Float32))
        t_hit = ans["t_hit"].numpy()

        blocked = np.isfinite(t_hit) & (t_hit > 0) & (t_hit < self.clearance_height)
        keep = ~blocked

        out = np.zeros_like(mask, dtype=bool)
        out[ys[keep], xs[keep]] = True
        return out


def process_scan_improved(
    scan_id: str,
    scan_dir: str,
    reg_dir: str,
    img_dir: str,
    out_root: str,
    rules,
    config: dict,
    verbose: bool = False,
):
    """
    Process a scan using improved Open3D raycast.

    This is the fallback when PyTorch3D is not available.
    """
    import os
    from tqdm import tqdm
    from PIL import Image

    # Imports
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
    up = up_vector(config.get("up_axis", "z"))
    normal_cos_thr = config.get("normal_cos_thr", 0.94)
    dots = face_normals @ up
    normal_ok = dots >= normal_cos_thr
    face_is_walkable = face_is_walkable & normal_ok
    face_is_level = face_is_level & normal_ok

    if verbose:
        print(f"  Vertices: {len(V)}, Faces: {len(F)}, Walkable: {face_is_walkable.sum()}")

    # Initialize renderer
    stride = config.get("stride", 1)  # Default to 1 for full resolution
    renderer = ImprovedRaycastRenderer(
        normal_cos_thr=normal_cos_thr,
        clearance_height=config.get("clearance_height", 1.6),
        level_band=config.get("level_band", 0.25),
        up_axis=config.get("up_axis", "z"),
        height_margin=config.get("height_margin", 0.0),
        stride=stride,
    )
    renderer.load_mesh(V, F, face_is_walkable, face_is_level)

    # Get panoramas
    panos = group_views_by_pano(img_dir)
    if verbose:
        print(f"[{scan_id}] Processing {len(panos)} panoramas (stride={stride})")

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

            try:
                K, RT, img_w, img_h = load_camera_params_from_zips(
                    scan_id, pano_id, img_id, z_intr, z_pose
                )

                result = renderer.render_mask(
                    K=K,
                    RT=RT,
                    image_size=(img_h, img_w),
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
