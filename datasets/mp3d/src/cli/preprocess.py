# src/cli/preprocess.py
from __future__ import annotations
import os
import argparse
import yaml
from tqdm import tqdm
import numpy as np

from mp3d.layout import ScanLayout
from mp3d.io_extract import scan_is_ready, find_region_seg_dir, find_undistorted_color_dir
from labeling.keywords import KeywordRules, parse_csv_tokens
from pipeline.build_mesh import merge_all_regions, compute_face_normals
from geometry.raycast import make_scene, up_vector
from pipeline.make_mask import group_views_by_pano, process_one_pano


def log(msg: str) -> None:
    print(msg, flush=True)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--cfg", required=True)
    p.add_argument("--kw", required=True)
    p.add_argument("--limit_scans", type=int, default=0)
    p.add_argument("--limit_panos", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()

    cfg = yaml.safe_load(open(args.cfg, "r"))
    kw_cfg = yaml.safe_load(open(args.kw, "r"))

    scans_root = cfg["scans_root"]
    out_root = cfg["out_root"]
    cache_extract_root = cfg.get("cache_extract_root") or os.path.join(out_root, "cache_extract")

    stride = int(cfg.get("stride", 2))
    rt_is_cam_to_world = bool(int(cfg.get("rt_is_cam_to_world", 1)))
    up_axis = str(cfg.get("up_axis", "z"))

    occlusion_eps = float(cfg.get("occlusion_eps", 0.02))
    level_band = float(cfg.get("level_band", 0.25))
    normal_cos_thr = float(cfg.get("normal_cos_thr", 0.94))
    clearance_height = float(cfg.get("clearance_height", 1.6))
    close_ksize = int(cfg.get("close_ksize", 9))

    cols = int(cfg.get("cols", 6))
    thumb_w = int(cfg.get("thumb_w", 480))

    include_tokens = parse_csv_tokens(kw_cfg.get("walkable_include_tokens", "floor,stair,stairs,staircase,step,steps,ramp"))
    exclude_tokens = parse_csv_tokens(kw_cfg.get("walkable_exclude_tokens", "lamp,mat,matt,rug,carpet,rail,railing,handrail,handle,trim,frame,stepper,stool"))
    level_tokens = parse_csv_tokens(kw_cfg.get("level_filter_tokens", "floor"))

    rules = KeywordRules(include_tokens, exclude_tokens, level_tokens)

    os.makedirs(out_root, exist_ok=True)
    os.makedirs(cache_extract_root, exist_ok=True)

    log(f"[INFO] scans_root={scans_root}")
    log(f"[INFO] out_root={out_root}")
    log(f"[INFO] cache_extract_root={cache_extract_root}")

    scan_ids = sorted([d for d in os.listdir(scans_root) if os.path.isdir(os.path.join(scans_root, d))])
    if args.limit_scans and args.limit_scans > 0:
        scan_ids = scan_ids[:args.limit_scans]

    processed = 0

    for scan_id in scan_ids:
        scan_dir = os.path.join(scans_root, scan_id)
        layout = ScanLayout(scan_id=scan_id, scan_dir=scan_dir)

        if not layout.is_ready():
            log(f"[SKIP] [{scan_id}] not ready (missing required zips).")
            continue

        try:
            reg_dir = find_region_seg_dir(scan_dir, cache_extract_root)
            img_dir = find_undistorted_color_dir(scan_dir, cache_extract_root)
        except Exception as e:
            log(f"[SKIP] [{scan_id}] cannot resolve extracted dirs: {repr(e)}")
            continue

        panos = group_views_by_pano(img_dir)
        if not panos:
            log(f"[SKIP] [{scan_id}] no undistorted images.")
            continue
        if args.limit_panos and args.limit_panos > 0:
            panos = panos[:args.limit_panos]

        # Build mesh once per scan
        try:
            V, F, face_is_walkable, face_is_level_filtered, info = merge_all_regions(scan_id, reg_dir, rules)

            face_normals = compute_face_normals(V, F)

            # extra safety: globally prune vertical faces
            up = up_vector(up_axis).astype(np.float32)
            dots = (face_normals @ up)
            ok = dots >= float(normal_cos_thr)
            face_is_walkable = face_is_walkable & ok
            face_is_level_filtered = face_is_level_filtered & ok

            scene = make_scene(V, F)

            log(f"[INFO] [{scan_id}] mesh: {info} | walkable(after normal)={float(face_is_walkable.mean()):.4f}")
        except Exception as e:
            log(f"[SKIP] [{scan_id}] mesh/scene build failed: {repr(e)}")
            continue

        log(f"[INFO] [{scan_id}] panos={len(panos)}")
        for pano in tqdm(panos, desc=f"{scan_id} panos"):
            process_one_pano(
                scan_id=scan_id,
                scan_dir=scan_dir,
                pano=pano,
                out_root=out_root,
                scene=scene,
                face_is_walkable=face_is_walkable,
                face_is_level_filtered=face_is_level_filtered,
                face_normals=face_normals,
                up_axis=up_axis,
                stride=stride,
                rt_is_cam_to_world=rt_is_cam_to_world,
                occlusion_eps=occlusion_eps,
                level_band=level_band,
                normal_cos_thr=normal_cos_thr,
                clearance_height=clearance_height,
                close_ksize=close_ksize,
                cols=cols,
                thumb_w=thumb_w,
            )

        processed += 1

    log(f"[DONE] processed_scans={processed}")


if __name__ == "__main__":
    main()
