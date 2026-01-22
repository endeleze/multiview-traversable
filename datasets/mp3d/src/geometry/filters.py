# datasets/mp3d/src/geometry/filters.py
from __future__ import annotations

import numpy as np
import cv2
import open3d as o3d

from .raycast import up_vector


def occlusion_filter_small(
    scene: o3d.t.geometry.RaycastingScene,
    cam_center_world: np.ndarray,
    points_world: np.ndarray,
    mask_small: np.ndarray,
    eps: float = 0.02,
) -> np.ndarray:
    """
    Remove pixels whose corresponding 3D surface points are occluded from the camera.
    points_world: (H, W, 3) world coords for the hit surface of each pixel
    mask_small:   (H, W) bool
    """
    ys, xs = np.where(mask_small)
    if len(xs) == 0:
        return mask_small

    P = points_world[ys, xs, :].astype(np.float32)
    cam = cam_center_world.astype(np.float32).reshape(1, 3)

    # Ray: camera -> surface point (slightly shorter than full length)
    d = P - cam
    dist = np.linalg.norm(d, axis=1)
    keep = dist > 1e-6
    if not np.any(keep):
        return mask_small

    d = d[keep]
    dist = dist[keep]
    P = P[keep]
    ys = ys[keep]
    xs = xs[keep]

    dirs = d / dist[:, None]
    # Cast up to just before the target point (minus eps)
    max_t = np.maximum(dist - float(eps), 1e-6)

    rays = np.concatenate([np.repeat(cam, len(P), axis=0), dirs], axis=1).astype(np.float32)
    ans = scene.cast_rays(o3d.core.Tensor(rays, dtype=o3d.core.Dtype.Float32))
    t_hit = ans["t_hit"].numpy().astype(np.float32)

    occluded = np.isfinite(t_hit) & (t_hit > 0.0) & (t_hit < max_t)

    out = np.zeros_like(mask_small, dtype=bool)
    out[ys[~occluded], xs[~occluded]] = True
    return out


def same_level_filter_small(
    points_world: np.ndarray,
    mask_small: np.ndarray,
    up_axis: str,
    level_band: float = 0.30,
    reference_quantile: float = 0.10,
) -> np.ndarray:
    """
    Keep points near a reference height (a robust "floor level" estimator).
    Useful when the initial mask contains multiple planar surfaces.
    """
    ax = "xyz".index(up_axis)

    ys, xs = np.where(mask_small)
    if len(xs) == 0:
        return mask_small

    z = points_world[ys, xs, ax].astype(np.float32)
    z_ref = float(np.quantile(z, float(reference_quantile)))
    keep = np.abs(z - z_ref) <= float(level_band)

    out = np.zeros_like(mask_small, dtype=bool)
    out[ys[keep], xs[keep]] = True
    return out


def height_based_filter_small(
    cam_center_world: np.ndarray,
    points_world: np.ndarray,
    mask_small: np.ndarray,
    up_axis: str,
    max_height_above_camera: float = 0.0,
) -> np.ndarray:
    """
    STRICT height threshold filter (GT fix):

    Rule:
        Any surface point whose height is ABOVE the camera height is NOT reachable
        from the current floor, thus should NOT be labeled walkable in GT.

    max_height_above_camera:
        A non-negative margin in meters.
        - 0.0  : strict (recommended per your request)
        - 0.2+ : allow small ramps/stairs if needed
    """
    ax = "xyz".index(up_axis)

    ys, xs = np.where(mask_small)
    if len(xs) == 0:
        return mask_small

    floor_h = points_world[ys, xs, ax].astype(np.float32)
    cam_h = float(cam_center_world[ax])

    keep = floor_h <= (cam_h + float(max_height_above_camera))

    out = np.zeros_like(mask_small, dtype=bool)
    out[ys[keep], xs[keep]] = True
    return out


def normal_filter_small(
    prim_ids: np.ndarray,
    mask_small: np.ndarray,
    face_normals: np.ndarray,
    up: np.ndarray,
    cos_thr: float,
) -> np.ndarray:
    """
    Keep only surfaces whose normals have sufficient alignment with 'up'.
    prim_ids: (H,W) triangle ids returned by raycast, -1 for no hit
    face_normals: (T,3) normals (unit or near-unit)
    """
    ys, xs = np.where(mask_small)
    if len(xs) == 0:
        return mask_small

    pid = prim_ids[ys, xs].astype(np.int64)
    valid = (pid >= 0) & (pid < len(face_normals))
    keep = np.zeros_like(pid, dtype=bool)

    if np.any(valid):
        n = face_normals[pid[valid]].astype(np.float32)
        up = up.astype(np.float32)
        dots = (n @ up)
        keep_valid = dots >= float(cos_thr)
        keep[valid] = keep_valid

    out = np.zeros_like(mask_small, dtype=bool)
    out[ys[keep], xs[keep]] = True
    return out


def clearance_filter_small(
    scene: o3d.t.geometry.RaycastingScene,
    face_is_walkable: np.ndarray,
    points_world: np.ndarray,
    mask_small: np.ndarray,
    up_axis: str,
    clearance: float = 1.8,
    eps: float = 0.02,
) -> np.ndarray:
    """
    Optional: remove surfaces that have obstacles too close above them (head clearance).
    This helps exclude table tops etc.
    """
    ys, xs = np.where(mask_small)
    if len(xs) == 0:
        return mask_small

    up = up_vector(up_axis).astype(np.float32)

    P = points_world[ys, xs, :].astype(np.float32)
    # start slightly above the surface to avoid self-hit
    origins = P + up[None, :] * float(eps)
    dirs = np.repeat(up[None, :], origins.shape[0], axis=0)

    rays = np.concatenate([origins, dirs], axis=1).astype(np.float32)
    ans = scene.cast_rays(o3d.core.Tensor(rays, dtype=o3d.core.Dtype.Float32))
    t_hit = ans["t_hit"].numpy().astype(np.float32)

    # if hit within clearance -> not enough clearance
    blocked = np.isfinite(t_hit) & (t_hit > 0.0) & (t_hit < float(clearance))
    keep = ~blocked

    out = np.zeros_like(mask_small, dtype=bool)
    out[ys[keep], xs[keep]] = True
    return out


def postprocess_mask(
    mask_u8: np.ndarray,
    close_ksize: int = 7,
    open_ksize: int = 3,
) -> np.ndarray:
    """
    Morphological postprocess for nicer masks.
    Input/Output: uint8 mask in {0,255}.
    """
    if mask_u8.dtype != np.uint8:
        mask_u8 = mask_u8.astype(np.uint8)

    if open_ksize and open_ksize > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_ksize, open_ksize))
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, k)

    if close_ksize and close_ksize > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, k)

    return mask_u8
