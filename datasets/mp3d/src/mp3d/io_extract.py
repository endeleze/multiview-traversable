# src/mp3d/io_extract.py
from __future__ import annotations
import os
import zipfile
from typing import List

REQUIRED_ZIPS = [
    "region_segmentations.zip",
    "undistorted_color_images.zip",
    "matterport_camera_intrinsics.zip",
    "matterport_camera_poses.zip",
]


def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def scan_is_ready(scan_dir: str) -> bool:
    return all(os.path.exists(os.path.join(scan_dir, z)) for z in REQUIRED_ZIPS)


def maybe_extract_zip(zip_path: str, extract_to: str, marker_name: str = ".extracted.ok") -> str:
    """
    Extract zip to extract_to/<zip_basename_without_ext>/ and create marker.
    Return extracted root folder.
    """
    ensure_dir(extract_to)
    zip_base = os.path.splitext(os.path.basename(zip_path))[0]
    out_root = os.path.join(extract_to, zip_base)
    marker = os.path.join(out_root, marker_name)

    if os.path.exists(marker):
        return out_root

    # if already extracted but marker missing
    if os.path.isdir(out_root) and len(os.listdir(out_root)) > 0:
        open(marker, "w").write("ok\n")
        return out_root

    ensure_dir(out_root)
    print(f"[INFO] Extracting: {zip_path} -> {out_root}", flush=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_root)
    open(marker, "w").write("ok\n")
    return out_root


def resolve_extract_root(scan_dir: str, cache_extract_root: str, zip_name: str) -> str:
    zip_path = os.path.join(scan_dir, zip_name)
    if not os.path.exists(zip_path):
        raise FileNotFoundError(f"Missing zip: {zip_path}")
    scan_id = os.path.basename(scan_dir.rstrip("/"))
    scan_cache = os.path.join(cache_extract_root, scan_id)
    ensure_dir(scan_cache)
    return maybe_extract_zip(zip_path, scan_cache)


def _has_region_ply(dirpath: str) -> bool:
    if not os.path.isdir(dirpath):
        return False
    try:
        for fn in os.listdir(dirpath):
            if fn.startswith("region") and fn.endswith(".ply"):
                return True
    except Exception:
        return False
    return False


def find_region_seg_dir(scan_dir: str, cache_extract_root: str) -> str:
    root = resolve_extract_root(scan_dir, cache_extract_root, "region_segmentations.zip")
    scan_id = os.path.basename(scan_dir.rstrip("/"))

    # IMPORTANT: cover both common layouts
    candidates: List[str] = [
        os.path.join(root, "region_segmentations", scan_id, "region_segmentations"),
        os.path.join(root, scan_id, "region_segmentations", "region_segmentations"),
        os.path.join(root, scan_id, "region_segmentations"),
        os.path.join(root, "region_segmentations", "region_segmentations"),
        os.path.join(root, "region_segmentations"),
        root,
    ]
    for c in candidates:
        if _has_region_ply(c):
            return c

    raise FileNotFoundError(f"[{scan_id}] Cannot find region*.ply under extracted {root}")


def _has_jpg(dirpath: str) -> bool:
    if not os.path.isdir(dirpath):
        return False
    try:
        for fn in os.listdir(dirpath):
            if fn.lower().endswith(".jpg"):
                return True
    except Exception:
        return False
    return False


def find_undistorted_color_dir(scan_dir: str, cache_extract_root: str) -> str:
    root = resolve_extract_root(scan_dir, cache_extract_root, "undistorted_color_images.zip")
    scan_id = os.path.basename(scan_dir.rstrip("/"))

    candidates: List[str] = [
        os.path.join(root, "undistorted_color_images", scan_id, "undistorted_color_images"),
        os.path.join(root, scan_id, "undistorted_color_images", "undistorted_color_images"),
        os.path.join(root, scan_id, "undistorted_color_images"),
        os.path.join(root, "undistorted_color_images", "undistorted_color_images"),
        os.path.join(root, "undistorted_color_images"),
        root,
    ]
    for c in candidates:
        if _has_jpg(c):
            return c

    raise FileNotFoundError(f"[{scan_id}] Cannot find undistorted_color_images jpg under extracted {root}")


def _has_depth_png(dirpath: str) -> bool:
    """Check if directory has depth PNG files (pattern: *_d*_*.png)."""
    if not os.path.isdir(dirpath):
        return False
    try:
        for fn in os.listdir(dirpath):
            if fn.endswith(".png") and "_d" in fn:
                return True
    except Exception:
        return False
    return False


def find_undistorted_depth_dir(scan_dir: str, cache_extract_root: str) -> str:
    """Find extracted undistorted depth images directory."""
    root = resolve_extract_root(scan_dir, cache_extract_root, "undistorted_depth_images.zip")
    scan_id = os.path.basename(scan_dir.rstrip("/"))

    candidates: List[str] = [
        os.path.join(root, "undistorted_depth_images", scan_id, "undistorted_depth_images"),
        os.path.join(root, scan_id, "undistorted_depth_images", "undistorted_depth_images"),
        os.path.join(root, scan_id, "undistorted_depth_images"),
        os.path.join(root, "undistorted_depth_images", "undistorted_depth_images"),
        os.path.join(root, "undistorted_depth_images"),
        root,
    ]
    for c in candidates:
        if _has_depth_png(c):
            return c

    raise FileNotFoundError(f"[{scan_id}] Cannot find undistorted_depth_images png under extracted {root}")
