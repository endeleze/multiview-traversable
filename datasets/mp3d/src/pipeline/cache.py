# pipeline/cache.py
from __future__ import annotations

import os
from typing import Optional


def _done_flag(out_root: str, scan_id: str, pano_id: str) -> str:
    return os.path.join(out_root, "manifests", scan_id, f"{pano_id}.done")


def pano_done(out_root: str, scan_id: str, pano_id: str) -> bool:
    return os.path.exists(_done_flag(out_root, scan_id, pano_id))


def mark_pano_done(out_root: str, scan_id: str, pano_id: str) -> None:
    path = _done_flag(out_root, scan_id, pano_id)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("ok\n")


def ensure_dirs(out_root: str, scan_id: str, pano_id: str, img_id: str) -> str:
    """
    Returns full output mask path, and ensures parent dirs exist.
    """
    d = os.path.join(out_root, "masks", scan_id, pano_id)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{img_id}.png")
