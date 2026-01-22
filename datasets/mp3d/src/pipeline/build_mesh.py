# pipeline/build_mesh.py
from __future__ import annotations
import os
import re
import json
from typing import Dict, List, Tuple

import numpy as np
import open3d as o3d

from labeling.keywords import KeywordRules, label_tokens

REGION_RE = re.compile(r"region(\d+)\.ply$")


def build_seg2label(semseg: dict) -> Dict[int, str]:
    seg2label: Dict[int, str] = {}
    for g in semseg.get("segGroups", []):
        lbl = (g.get("label") or "").lower()
        for s in g.get("segments", []):
            seg2label[int(s)] = lbl
    return seg2label


def list_region_ids(reg_dir: str) -> List[int]:
    ids: List[int] = []
    for fn in os.listdir(reg_dir):
        m = REGION_RE.match(fn)
        if m:
            ids.append(int(m.group(1)))
    ids.sort()
    return ids


def compute_face_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    v0 = V[F[:, 0]]
    v1 = V[F[:, 1]]
    v2 = V[F[:, 2]]
    n = np.cross(v1 - v0, v2 - v0)
    norm = np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    return (n / norm).astype(np.float32)


def load_region_mesh_with_flags(
    reg_dir: str,
    region_id: int,
    rules: KeywordRules,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Return:
      V, F,
      face_is_walkable_surface (bool),
      face_is_level_filtered   (bool)
    """
    ply_path = os.path.join(reg_dir, f"region{region_id}.ply")
    semseg_path = os.path.join(reg_dir, f"region{region_id}.semseg.json")
    fsegs_path = os.path.join(reg_dir, f"region{region_id}.fsegs.json")

    if not (os.path.exists(ply_path) and os.path.exists(semseg_path) and os.path.exists(fsegs_path)):
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int64), np.zeros((0,), bool), np.zeros((0,), bool)

    mesh = o3d.io.read_triangle_mesh(ply_path)
    if mesh.is_empty():
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int64), np.zeros((0,), bool), np.zeros((0,), bool)

    V = np.asarray(mesh.vertices, dtype=np.float32)
    F = np.asarray(mesh.triangles, dtype=np.int64)

    semseg = json.load(open(semseg_path, "r"))
    fsegs = json.load(open(fsegs_path, "r"))
    seg_idx = np.asarray(fsegs.get("segIndices", []), dtype=np.int64)

    if len(seg_idx) != len(F):
        raise ValueError(
            f"[region{region_id}] segIndices({len(seg_idx)}) != faces({len(F)}). "
            "Assume face-level segIndices."
        )

    seg2label = build_seg2label(semseg)

    face_is_walkable = np.zeros((len(F),), dtype=bool)
    face_is_level_filtered = np.zeros((len(F),), dtype=bool)

    for i, s in enumerate(seg_idx):
        lbl = seg2label.get(int(s), "")
        face_is_walkable[i] = rules.is_walkable_label(lbl)
        face_is_level_filtered[i] = rules.is_level_filtered_label(lbl)

    return V, F, face_is_walkable, face_is_level_filtered


def merge_all_regions(scan_id: str, reg_dir: str, rules: KeywordRules) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    region_ids = list_region_ids(reg_dir)
    if not region_ids:
        raise FileNotFoundError(f"[{scan_id}] No region*.ply in {reg_dir}")

    V_list, F_list = [], []
    walk_list, level_list = [], []
    v_off = 0
    used, skipped = 0, 0

    for rid in region_ids:
        try:
            V, F, is_walk, is_level = load_region_mesh_with_flags(reg_dir, rid, rules)
            if len(V) == 0 or len(F) == 0:
                skipped += 1
                continue
            V_list.append(V)
            F_list.append(F + v_off)
            walk_list.append(is_walk)
            level_list.append(is_level)
            v_off += len(V)
            used += 1
        except Exception as e:
            print(f"[WARN] [{scan_id}] region{rid} skipped: {repr(e)}", flush=True)
            skipped += 1

    if not V_list:
        raise RuntimeError(f"[{scan_id}] No region meshes loaded.")

    V_all = np.concatenate(V_list, axis=0)
    F_all = np.concatenate(F_list, axis=0)
    face_is_walkable = np.concatenate(walk_list, axis=0)
    face_is_level_filtered = np.concatenate(level_list, axis=0)

    info = {
        "regions_total": len(region_ids),
        "regions_used": used,
        "regions_skipped": skipped,
        "verts": int(len(V_all)),
        "faces": int(len(F_all)),
        "walkable_face_ratio": float(face_is_walkable.mean()) if len(face_is_walkable) else 0.0,
        "level_filtered_face_ratio": float(face_is_level_filtered.mean()) if len(face_is_level_filtered) else 0.0,
    }
    return V_all, F_all, face_is_walkable, face_is_level_filtered, info
