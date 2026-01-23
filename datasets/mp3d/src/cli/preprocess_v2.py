#!/usr/bin/env python3
"""
Improved walkable mask generation pipeline (v2).

Automatically selects the best available renderer:
1. PyTorch3D (if available) - GPU rasterization, fastest, no holes
2. Improved Open3D - Better upsampling, configurable stride

Usage:
    cd datasets/mp3d/src
    python cli/preprocess_v2.py --cfg ../configs/mp3d.yaml --kw ../configs/keywords.yaml

    # Full resolution (stride=1, slower but no holes):
    python cli/preprocess_v2.py --cfg ../configs/mp3d.yaml --kw ../configs/keywords.yaml --stride 1

    # Force Open3D backend (skip PyTorch3D even if available):
    python cli/preprocess_v2.py --cfg ../configs/mp3d.yaml --kw ../configs/keywords.yaml --backend open3d
"""

import os
import sys
import argparse
import yaml
from tqdm import tqdm

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from mp3d.layout import ScanLayout
from mp3d.io_extract import scan_is_ready, find_region_seg_dir, find_undistorted_color_dir
from labeling.keywords import KeywordRules, parse_csv_tokens


def log(msg: str) -> None:
    print(msg, flush=True)


def parse_args():
    p = argparse.ArgumentParser(description="Improved walkable mask generator (v2)")
    p.add_argument("--cfg", required=True, help="Path to mp3d.yaml")
    p.add_argument("--kw", required=True, help="Path to keywords.yaml")
    p.add_argument("--scan_id", type=str, help="Process single scan")
    p.add_argument("--limit_scans", type=int, default=0, help="Limit scans")
    p.add_argument("--stride", type=int, default=None,
                   help="Ray stride (1=full res, 2=half). Default: 1 for open3d, N/A for pytorch3d")
    p.add_argument("--backend", choices=["auto", "pytorch3d", "open3d"], default="auto",
                   help="Rendering backend")
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()

    # Load configs
    cfg = yaml.safe_load(open(args.cfg, "r"))
    kw_cfg = yaml.safe_load(open(args.kw, "r"))

    scans_root = cfg["scans_root"]
    out_root = cfg.get("out_root", "outputs/walkable_masks_v2")
    cache_extract_root = cfg.get("cache_extract_root") or os.path.join(out_root, "cache_extract")

    # Build keyword rules
    include_tokens = parse_csv_tokens(kw_cfg.get("walkable_include_tokens", "floor,stair,stairs,staircase,step,steps,ramp"))
    exclude_tokens = parse_csv_tokens(kw_cfg.get("walkable_exclude_tokens", "lamp,mat,matt,rug,carpet,rail,railing,handrail,handle,trim,frame,stepper,stool"))
    level_tokens = parse_csv_tokens(kw_cfg.get("level_filter_tokens", "floor"))
    rules = KeywordRules(include_tokens, exclude_tokens, level_tokens)

    os.makedirs(out_root, exist_ok=True)
    os.makedirs(cache_extract_root, exist_ok=True)

    # Select backend
    backend = args.backend
    if backend == "auto":
        try:
            from rendering.pytorch3d_renderer import PYTORCH3D_AVAILABLE
            if PYTORCH3D_AVAILABLE:
                backend = "pytorch3d"
            else:
                backend = "open3d"
        except ImportError:
            backend = "open3d"

    # Import appropriate processor
    if backend == "pytorch3d":
        from rendering.pytorch3d_renderer import process_scan_pytorch3d as process_scan
        log("Using PyTorch3D backend (GPU rasterization)")
    else:
        from rendering.improved_raycast import process_scan_improved as process_scan
        # Override stride in config if specified
        if args.stride is not None:
            cfg["stride"] = args.stride
        else:
            cfg["stride"] = cfg.get("stride", 1)  # Default to 1 for better quality
        log(f"Using Open3D backend (stride={cfg['stride']})")

    log("=" * 60)
    log("Walkable Mask Generator v2")
    log("=" * 60)
    log(f"Backend: {backend}")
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
        except Exception as e:
            if args.verbose:
                log(f"[SKIP] [{scan_id}] {repr(e)}")
            continue

        try:
            process_scan(
                scan_id=scan_id,
                scan_dir=scan_dir,
                reg_dir=reg_dir,
                img_dir=img_dir,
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
