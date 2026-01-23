#!/usr/bin/env python3
"""
Depth-based walkable mask generation pipeline.

Uses ground-truth depth images to back-project pixels to 3D,
then queries nearest mesh face for semantic labels.

This is more accurate than raycast because:
- Depth image = ground truth visible surface
- No raycast precision issues
- No occlusion ambiguity

Usage:
    cd datasets/mp3d/src
    python cli/preprocess_depth.py --cfg ../configs/mp3d.yaml --kw ../configs/keywords.yaml
"""

import os
import sys
import argparse
import yaml
from tqdm import tqdm

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from mp3d.layout import ScanLayout
from mp3d.io_extract import scan_is_ready, find_region_seg_dir, find_undistorted_color_dir, find_undistorted_depth_dir
from labeling.keywords import KeywordRules, parse_csv_tokens
from rendering.depth_projection import process_scan_depth


def log(msg: str) -> None:
    print(msg, flush=True)


def parse_args():
    p = argparse.ArgumentParser(description="Depth-based walkable mask generator")
    p.add_argument("--cfg", required=True, help="Path to mp3d.yaml")
    p.add_argument("--kw", required=True, help="Path to keywords.yaml")
    p.add_argument("--scan_id", type=str, help="Process single scan")
    p.add_argument("--limit_scans", type=int, default=0, help="Limit scans")
    p.add_argument("--out_root", type=str, help="Override output root")
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()

    # Load configs
    cfg = yaml.safe_load(open(args.cfg, "r"))
    kw_cfg = yaml.safe_load(open(args.kw, "r"))

    scans_root = cfg["scans_root"]
    out_root = args.out_root or cfg.get("out_root", "outputs/walkable_masks_depth")
    cache_extract_root = cfg.get("cache_extract_root") or os.path.join(out_root, "cache_extract")

    # Build keyword rules
    include_tokens = parse_csv_tokens(kw_cfg.get("walkable_include_tokens", "floor,stair,stairs,staircase,step,steps,ramp"))
    exclude_tokens = parse_csv_tokens(kw_cfg.get("walkable_exclude_tokens", "lamp,mat,matt,rug,carpet,rail,railing,handrail,handle,trim,frame,stepper,stool"))
    level_tokens = parse_csv_tokens(kw_cfg.get("level_filter_tokens", "floor"))
    rules = KeywordRules(include_tokens, exclude_tokens, level_tokens)

    os.makedirs(out_root, exist_ok=True)
    os.makedirs(cache_extract_root, exist_ok=True)

    log("=" * 60)
    log("Walkable Mask Generator (Depth-based)")
    log("=" * 60)
    log(f"Scans root: {scans_root}")
    log(f"Output root: {out_root}")
    log("=" * 60)

    # Get scans
    if args.scan_id:
        scan_ids = [args.scan_id]
    else:
        scan_ids = sorted([d for d in os.listdir(scans_root) if os.path.isdir(os.path.join(scans_root, d))])
        if args.limit_scans > 0:
            scan_ids = scan_ids[:args.limit_scans]

    log(f"Processing {len(scan_ids)} scans\n")

    processed = 0
    for scan_id in tqdm(scan_ids, desc="Scans"):
        scan_dir = os.path.join(scans_root, scan_id)
        layout = ScanLayout(scan_id=scan_id, scan_dir=scan_dir)

        if not layout.is_ready():
            if args.verbose:
                log(f"[SKIP] [{scan_id}] not ready")
            continue

        try:
            reg_dir = find_region_seg_dir(scan_dir, cache_extract_root)
            img_dir = find_undistorted_color_dir(scan_dir, cache_extract_root)
            depth_dir = find_undistorted_depth_dir(scan_dir, cache_extract_root)
        except Exception as e:
            if args.verbose:
                log(f"[SKIP] [{scan_id}] {repr(e)}")
            continue

        try:
            process_scan_depth(
                scan_id=scan_id,
                scan_dir=scan_dir,
                reg_dir=reg_dir,
                img_dir=img_dir,
                depth_dir=depth_dir,
                out_root=out_root,
                rules=rules,
                config=cfg,
                verbose=args.verbose,
            )
            processed += 1
        except Exception as e:
            log(f"[ERROR] [{scan_id}] {repr(e)}")
            if args.verbose:
                import traceback
                traceback.print_exc()

    log(f"\n[DONE] Processed {processed} scans")


if __name__ == "__main__":
    main()
