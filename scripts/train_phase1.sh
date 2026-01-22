#!/usr/bin/env bash
# Phase 1 Training: Frozen encoder, train TraversableHead only
# Expected: ~10M trainable parameters (vs ~1B total)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_ROOT"

# Default paths
SCANS_ROOT="${SCANS_ROOT:-/mnt/data/floorplan-reconstruction/public_data/matterport3D/v1/scans}"
MASKS_ROOT="${MASKS_ROOT:-/mnt/data/floorplan-reconstruction/outputs/walkable_masks_tokenmatch}"
CACHE_ROOT="${CACHE_ROOT:-/mnt/data/floorplan-reconstruction/outputs/walkable_masks_tokenmatch/cache_extract}"
OUTPUT_DIR="${OUTPUT_DIR:-/mnt/data/floorplan-reconstruction/outputs/mvtrav_train}"

# Experiment name (default: timestamp)
EXP_NAME="${EXP_NAME:-phase1_$(date +%Y%m%d_%H%M%S)}"

echo "============================================================================"
echo "MVTrav Training - Phase 1 (Frozen Encoder)"
echo "============================================================================"
echo "Scans root:  $SCANS_ROOT"
echo "Masks root:  $MASKS_ROOT"
echo "Cache root:  $CACHE_ROOT"
echo "Output:      $OUTPUT_DIR/$EXP_NAME"
echo "============================================================================"

# Run training
python -m mvtrav.train \
    --scans_root "$SCANS_ROOT" \
    --masks_root "$MASKS_ROOT" \
    --cache_extract_root "$CACHE_ROOT" \
    --output_dir "$OUTPUT_DIR" \
    --exp_name "$EXP_NAME" \
    --pretrained_vggt "facebook/VGGT-1B" \
    --freeze_encoder \
    --freeze_depth_head \
    --use_depth_fusion \
    --depth_fusion_type "concat" \
    --batch_size 1 \
    --num_views 4 \
    --img_size 518 \
    --epochs 20 \
    --lr 1e-4 \
    --weight_decay 1e-4 \
    --bce_weight 1.0 \
    --dice_weight 0.5 \
    --mixed_precision \
    --num_workers 4 \
    --log_interval 50 \
    --val_interval 1 \
    --save_interval 5 \
    "$@"

echo ""
echo "============================================================================"
echo "Training complete!"
echo "Results: $OUTPUT_DIR/$EXP_NAME"
echo "============================================================================"
