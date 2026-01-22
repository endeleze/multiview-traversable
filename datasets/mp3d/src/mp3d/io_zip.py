# src/mp3d/io_zip.py
from __future__ import annotations
import zipfile
from typing import Optional, List, Tuple
import numpy as np
import re

IMG_ID_RE = re.compile(r"^i(\d+)_(\d+)$")


def safe_read_text_from_zip(zf: zipfile.ZipFile, member: str) -> str:
    return zf.read(member).decode("utf-8")


def find_member_by_suffix(members: List[str], suffix: str) -> Optional[str]:
    for m in members:
        if m.endswith(suffix):
            return m
    return None


def open_intrinsics_zip(scan_dir: str) -> zipfile.ZipFile:
    return zipfile.ZipFile(f"{scan_dir}/matterport_camera_intrinsics.zip", "r")


def open_poses_zip(scan_dir: str) -> zipfile.ZipFile:
    return zipfile.ZipFile(f"{scan_dir}/matterport_camera_poses.zip", "r")


def parse_img_id(img_id: str) -> Tuple[int, int]:
    m = IMG_ID_RE.match(img_id)
    if not m:
        raise ValueError(f"Bad img_id: {img_id} (expect like i2_5)")
    return int(m.group(1)), int(m.group(2))


def load_camera_params_from_zips(
    scan_id: str,
    pano_id: str,
    img_id: str,
    z_intr: zipfile.ZipFile,
    z_pose: zipfile.ZipFile,
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """
    Returns: K(3x3), RT(4x4), W, H
    Notes:
      - We locate members by suffix to handle various zip folder depths.
    """
    i, j = parse_img_id(img_id)

    members_intr = z_intr.namelist()
    members_pose = z_pose.namelist()

    intr_suffix = f"matterport_camera_intrinsics/{pano_id}_intrinsics_{i}.txt"
    pose_suffix = f"matterport_camera_poses/{pano_id}_pose_{i}_{j}.txt"

    intr_member = find_member_by_suffix(members_intr, intr_suffix)
    pose_member = find_member_by_suffix(members_pose, pose_suffix)

    if intr_member is None:
        raise FileNotFoundError(f"[{scan_id}] intrinsics missing pano={pano_id}, i={i} (suffix={intr_suffix})")
    if pose_member is None:
        raise FileNotFoundError(f"[{scan_id}] pose missing pano={pano_id}, i={i}, j={j} (suffix={pose_suffix})")

    vals = [float(x) for x in safe_read_text_from_zip(z_intr, intr_member).strip().split()]
    img_w = int(vals[0]); img_h = int(vals[1])
    fx, fy, cx, cy = vals[2], vals[3], vals[4], vals[5]

    K = np.array([[fx, 0, cx],
                  [0, fy, cy],
                  [0,  0,  1]], dtype=np.float32)

    pose_lines = safe_read_text_from_zip(z_pose, pose_member).strip().splitlines()
    RT = np.array([[float(x) for x in ln.split()] for ln in pose_lines], dtype=np.float32)
    if RT.shape != (4, 4):
        raise ValueError(f"[{scan_id}] pose malformed: {pose_member}")

    return K, RT, img_w, img_h
