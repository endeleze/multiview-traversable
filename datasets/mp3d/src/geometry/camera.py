# -*- coding: utf-8 -*-
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

@dataclass
class Camera:
    K: np.ndarray          # 3x3
    RT: np.ndarray         # 4x4
    w: int
    h: int
    rt_is_cam_to_world: bool
    up_axis: str = "z"

    def world_from_cam(self) -> np.ndarray:
        if self.rt_is_cam_to_world:
            return self.RT
        return np.linalg.inv(self.RT)

    def cam_from_world(self) -> np.ndarray:
        if self.rt_is_cam_to_world:
            return np.linalg.inv(self.RT)
        return self.RT

def make_rays(camera: Camera, stride: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns:
      pix_xy: (N,2) int32  pixel coords in original image
      origins: (N,3) float32 world
      dirs: (N,3) float32 world normalized
    """
    K = camera.K.astype(np.float32)
    fx, fy, cx, cy = K[0,0], K[1,1], K[0,2], K[1,2]
    w, h = camera.w, camera.h

    xs = np.arange(0, w, stride, dtype=np.int32)
    ys = np.arange(0, h, stride, dtype=np.int32)
    grid_x, grid_y = np.meshgrid(xs, ys)
    pix = np.stack([grid_x.reshape(-1), grid_y.reshape(-1)], axis=1)  # (N,2)

    # directions in camera coords
    x = (pix[:,0].astype(np.float32) - cx) / fx
    y = (pix[:,1].astype(np.float32) - cy) / fy
    z = np.ones_like(x, dtype=np.float32)
    dirs_cam = np.stack([x, y, z], axis=1)  # (N,3)

    # normalize
    dirs_cam /= (np.linalg.norm(dirs_cam, axis=1, keepdims=True) + 1e-8)

    T_wc = camera.world_from_cam().astype(np.float32)
    R_wc = T_wc[:3,:3]
    t_wc = T_wc[:3, 3]

    dirs_w = (R_wc @ dirs_cam.T).T
    dirs_w /= (np.linalg.norm(dirs_w, axis=1, keepdims=True) + 1e-8)
    origins_w = np.repeat(t_wc[None,:], dirs_w.shape[0], axis=0).astype(np.float32)

    return pix, origins_w, dirs_w
