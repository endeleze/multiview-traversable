# src/geometry/raycast.py
from __future__ import annotations
import numpy as np
import open3d as o3d


def up_vector(up_axis: str) -> np.ndarray:
    up_axis = up_axis.lower()
    if up_axis not in ("x", "y", "z"):
        raise ValueError(f"up_axis must be x/y/z, got {up_axis}")
    v = np.zeros((3,), dtype=np.float32)
    v["xyz".index(up_axis)] = 1.0
    return v


def normalize_primitive_ids(prim_raw: np.ndarray) -> np.ndarray:
    # Open3D miss => max uint (e.g. 4294967295)
    if prim_raw.dtype in (np.uint32, np.uint64):
        invalid = np.iinfo(prim_raw.dtype).max
        prim = prim_raw.astype(np.int64)
        prim[prim_raw == invalid] = -1
        return prim
    return prim_raw.astype(np.int64)


def make_scene(V: np.ndarray, F: np.ndarray) -> o3d.t.geometry.RaycastingScene:
    mesh_t = o3d.t.geometry.TriangleMesh(
        o3d.core.Tensor(V, dtype=o3d.core.Dtype.Float32),
        o3d.core.Tensor(F.astype(np.int32), dtype=o3d.core.Dtype.Int32),
    )
    scene = o3d.t.geometry.RaycastingScene()
    _ = scene.add_triangles(mesh_t)
    return scene


def build_rays_world(K: np.ndarray, W2C: np.ndarray, W: int, H: int, stride: int):
    C2W = np.linalg.inv(W2C).astype(np.float32)
    R = C2W[:3, :3]
    t = C2W[:3, 3]

    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])

    us = np.arange(0, W, stride, dtype=np.float32)
    vs = np.arange(0, H, stride, dtype=np.float32)
    Hs, Ws = len(vs), len(us)

    uu, vv = np.meshgrid(us, vs)
    x = (uu - cx) / fx
    y = (vv - cy) / fy
    z = np.ones_like(x)

    dirs_cam = np.stack([x, y, z], axis=-1).reshape(-1, 3)
    dirs_cam /= (np.linalg.norm(dirs_cam, axis=1, keepdims=True) + 1e-12)

    dirs_world = (R @ dirs_cam.T).T
    dirs_world /= (np.linalg.norm(dirs_world, axis=1, keepdims=True) + 1e-12)

    origins_world = np.repeat(t[None, :], dirs_world.shape[0], axis=0)

    rays = np.concatenate([origins_world, dirs_world], axis=1).astype(np.float32)
    rays_o = origins_world.reshape(Hs, Ws, 3).astype(np.float32)
    rays_d = dirs_world.reshape(Hs, Ws, 3).astype(np.float32)
    return rays, (Hs, Ws), rays_o, rays_d


def compute_hit_points_world_small(rays_o: np.ndarray, rays_d: np.ndarray, t_hit: np.ndarray):
    hit_mask = np.isfinite(t_hit) & (t_hit > 0.0)
    P = rays_o + rays_d * t_hit[..., None]
    return P.astype(np.float32), hit_mask


def raycast_surface_hits_small(
    scene: o3d.t.geometry.RaycastingScene,
    face_is_walkable: np.ndarray,
    face_is_level_filtered: np.ndarray,
    K: np.ndarray,
    RT: np.ndarray,
    W: int,
    H: int,
    stride: int,
    rt_is_cam_to_world: bool,
):
    W2C = np.linalg.inv(RT) if rt_is_cam_to_world else RT
    rays_np, (Hs, Ws), rays_o, rays_d = build_rays_world(K, W2C, W, H, stride=stride)

    ans = scene.cast_rays(o3d.core.Tensor(rays_np, dtype=o3d.core.Dtype.Float32))
    prim_raw = ans["primitive_ids"].numpy().reshape(Hs, Ws)
    prim_ids = normalize_primitive_ids(prim_raw)
    t_hit = ans["t_hit"].numpy().reshape(Hs, Ws).astype(np.float32)

    points_world, hit_mask = compute_hit_points_world_small(rays_o, rays_d, t_hit)

    hit_is_walkable = np.zeros((Hs, Ws), dtype=bool)
    hit_is_level = np.zeros((Hs, Ws), dtype=bool)

    hit = prim_ids >= 0
    if hit.any():
        pid = prim_ids[hit]
        valid = (pid >= 0) & (pid < len(face_is_walkable))
        tmpw = np.zeros_like(pid, dtype=bool)
        tmpl = np.zeros_like(pid, dtype=bool)
        tmpw[valid] = face_is_walkable[pid[valid]]
        tmpl[valid] = face_is_level_filtered[pid[valid]]
        hit_is_walkable[hit] = tmpw
        hit_is_level[hit] = tmpl

    C2W = np.linalg.inv(W2C).astype(np.float32)
    cam_center_world = C2W[:3, 3].astype(np.float32)

    return prim_ids, t_hit, hit_is_walkable, hit_is_level, points_world, hit_mask, cam_center_world
