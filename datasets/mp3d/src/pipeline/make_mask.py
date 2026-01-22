# pipeline/make_mask.py
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import cv2
from PIL import Image
import open3d as o3d

from mp3d.io_zip import open_intrinsics_zip, open_poses_zip, load_camera_params_from_zips
from geometry.raycast import raycast_surface_hits_small, up_vector
from geometry.filters import (
    occlusion_filter_small,
    same_level_filter_small,
    height_based_filter_small,   # ✅ NEW: height threshold GT fix
    normal_filter_small,
    clearance_filter_small,
    postprocess_mask,
)
from pipeline.montage import overlay_green, resize_keep_aspect, make_montage


def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def exists_nonempty(p: str) -> bool:
    return os.path.exists(p) and (os.path.getsize(p) > 0)


IMG_ID_RE = load_camera_params_from_zips.__globals__["IMG_ID_RE"]  # reuse the same regex


@dataclass
class PanoViews:
    pano_id: str
    img_ids: List[str]
    img_paths: Dict[str, str]


def parse_img_id(img_id: str) -> Tuple[int, int]:
    from mp3d.io_zip import parse_img_id as _p
    return _p(img_id)


def group_views_by_pano(img_dir: str) -> List[PanoViews]:
    pano2: Dict[str, List[Tuple[str, str]]] = {}
    for fn in os.listdir(img_dir):
        if not fn.lower().endswith(".jpg"):
            continue
        if "_" not in fn:
            continue
        pano_id, rest = fn.split("_", 1)
        img_id = rest.replace(".jpg", "")
        if not IMG_ID_RE.match(img_id):
            continue
        pano2.setdefault(pano_id, []).append((img_id, os.path.join(img_dir, fn)))

    out: List[PanoViews] = []
    for pano_id, lst in pano2.items():
        lst.sort(key=lambda x: (parse_img_id(x[0])[0], parse_img_id(x[0])[1]))
        img_ids = [x[0] for x in lst]
        img_paths = {x[0]: x[1] for x in lst}
        out.append(PanoViews(pano_id=pano_id, img_ids=img_ids, img_paths=img_paths))

    out.sort(key=lambda x: x.pano_id)
    return out


def process_one_pano(
    scan_id: str,
    scan_dir: str,
    pano: PanoViews,
    out_root: str,
    scene: o3d.t.geometry.RaycastingScene,
    face_is_walkable: np.ndarray,
    face_is_level_filtered: np.ndarray,
    face_normals: np.ndarray,
    up_axis: str,
    stride: int,
    rt_is_cam_to_world: bool,
    occlusion_eps: float,
    level_band: float,
    normal_cos_thr: float,
    clearance_height: float,
    close_ksize: int,
    cols: int,
    thumb_w: int,
    height_margin: float = 0.0,  # ✅ NEW: strict by default, set >0 for stairs/ramps tolerance if needed
) -> None:
    """
    Generate walkable GT masks for all views of one pano.

    NEW (GT Fix):
      - Apply a strict height threshold on *level* (floor-like) surfaces:
        any point with height > camera height (+ margin) is removed.
      - This removes upper-floor walkable surfaces visible from lower floors.
    """
    pano_id = pano.pano_id
    out_mask_dir = os.path.join(out_root, "masks", scan_id, pano_id)
    out_montage_path = os.path.join(out_root, "montages", f"{scan_id}_{pano_id}_montage_walkable.png")
    ensure_dir(out_mask_dir)
    ensure_dir(os.path.dirname(out_montage_path))

    # skip if already done
    all_masks_exist = True
    for img_id in pano.img_ids:
        if not exists_nonempty(os.path.join(out_mask_dir, f"{img_id}.png")):
            all_masks_exist = False
            break
    if all_masks_exist and exists_nonempty(out_montage_path):
        return

    z_intr = open_intrinsics_zip(scan_dir)
    z_pose = open_poses_zip(scan_dir)

    overlays: List[np.ndarray] = []
    titles: List[str] = []
    up = up_vector(up_axis).astype(np.float32)

    for img_id in pano.img_ids:
        img_path = pano.img_paths[img_id]
        mask_path = os.path.join(out_mask_dir, f"{img_id}.png")

        # already exists -> montage only
        if exists_nonempty(mask_path):
            img = np.array(Image.open(img_path).convert("RGB"))
            mask_u8 = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask_u8 is None:
                mask_u8 = np.zeros(img.shape[:2], dtype=np.uint8)
            cov = 100.0 * float((mask_u8 > 0).sum()) / float(mask_u8.size + 1e-9)
            overlays.append(resize_keep_aspect(overlay_green(img, mask_u8), thumb_w))
            titles.append(f"{img_id}  {cov:.1f}%")
            continue

        try:
            K, RT, img_w, img_h = load_camera_params_from_zips(scan_id, pano_id, img_id, z_intr, z_pose)

            prim_ids, t_hit, hit_is_walkable, hit_is_level, points_world, hit_mask, cam_center_world = (
                raycast_surface_hits_small(
                    scene=scene,
                    face_is_walkable=face_is_walkable,
                    face_is_level_filtered=face_is_level_filtered,
                    K=K,
                    RT=RT,
                    W=img_w,
                    H=img_h,
                    stride=stride,
                    rt_is_cam_to_world=rt_is_cam_to_world,
                )
            )

            # candidate: only valid hits + walkable faces
            surf_mask = hit_mask & hit_is_walkable

            # occlusion first (reduce false positives due to behind surfaces)
            surf_mask = occlusion_filter_small(
                scene, cam_center_world, points_world, surf_mask, eps=occlusion_eps
            )

            # normal filter (favor near-horizontal surfaces, etc.)
            surf_mask = normal_filter_small(
                prim_ids, surf_mask, face_normals, up, cos_thr=normal_cos_thr
            )

            # -----------------------------
            # ✅ NEW: height threshold (GT fix)
            # Apply ONLY to "level" subset to avoid removing stairs/ramps.
            # -----------------------------
            level_subset = surf_mask & hit_is_level
            if np.any(level_subset):
                level_subset = height_based_filter_small(
                    cam_center_world=cam_center_world,
                    points_world=points_world,
                    mask_small=level_subset,
                    up_axis=up_axis,
                    max_height_above_camera=float(height_margin),  # default 0.0 -> strict
                )

            # same-level only on subset (floor-like)
            # Note: We apply same-level AFTER height filter for better robustness.
            level_after = same_level_filter_small(
                points_world, level_subset, level_band=level_band, up_axis=up_axis
            )

            # merge back: keep non-level parts as-is (stairs etc. keep)
            surf_mask = (surf_mask & ~hit_is_level) | level_after

            # clearance (remove low-ceiling / blocked areas if your filter does that)
            walkable_small = clearance_filter_small(
                scene=scene,
                face_is_walkable=face_is_walkable,
                points_world=points_world,
                mask_small=surf_mask,
                up_axis=up_axis,
                clearance=clearance_height,
                eps=0.01,
            )


            # upsample to full-res
            mask_small_u8 = (walkable_small.astype(np.uint8) * 255)
            mask_u8 = cv2.resize(mask_small_u8, (img_w, img_h), interpolation=cv2.INTER_NEAREST)
            mask_u8 = postprocess_mask(mask_u8, close_ksize)
            cv2.imwrite(mask_path, mask_u8)

            # montage
            img = np.array(Image.open(img_path).convert("RGB"))
            cov = 100.0 * float((mask_u8 > 0).sum()) / float(mask_u8.size + 1e-9)
            overlays.append(resize_keep_aspect(overlay_green(img, mask_u8), thumb_w))
            titles.append(f"{img_id}  {cov:.1f}%")

        except Exception as e:
            print(f"[WARN] [{scan_id} {pano_id} {img_id}] failed: {repr(e)}", flush=True)
            img = np.array(Image.open(img_path).convert("RGB"))
            mask_u8 = np.zeros((img.shape[0], img.shape[1]), dtype=np.uint8)
            cv2.imwrite(mask_path, mask_u8)
            overlays.append(resize_keep_aspect(img, thumb_w))
            titles.append(f"{img_id}  ERR")

    make_montage(overlays, titles, cols, out_montage_path)
    z_intr.close()
    z_pose.close()
