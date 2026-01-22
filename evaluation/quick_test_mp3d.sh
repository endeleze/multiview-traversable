#!/usr/bin/env bash
# Quick test script for Florence-2 + SAM2 on Matterport3D

set -euo pipefail

# ============================================================================
# Configuration - UPDATE THESE PATHS
# ============================================================================

# Path to Matterport3D scans directory
SCANS_ROOT="/mnt/data/floorplan-reconstruction/public_data/matterport3D/v1/scans"

# Path to generated ground truth masks (output from datasets/mp3d preprocessing)
GT_MASKS_ROOT="/mnt/data/floorplan-reconstruction/outputs/walkable_masks_tokenmatch"

# Output directory
OUTPUT_DIR="/mnt/data/floorplan-reconstruction/outputs/florence2_sam2_mp3d_test"

# ============================================================================
# Options
# ============================================================================

# Number of images to test (0=all)
LIMIT=0

# Use small models (faster but less accurate)
USE_SMALL=false

# Text prompt
PROMPT="traversable floor area"

# ============================================================================
# Script
# ============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "============================================================================"
echo "Florence-2 + SAM2 Quick Test on Matterport3D"
echo "============================================================================"
echo "Scans root: $SCANS_ROOT"
echo "GT masks root: $GT_MASKS_ROOT"
echo "Output: $OUTPUT_DIR"
echo "Limit: $LIMIT images"
echo "Model: $([ "$USE_SMALL" = true ] && echo 'Small (fast)' || echo 'Large (accurate)')"
echo "Prompt: '$PROMPT'"
echo "============================================================================"
echo ""

# Check paths
if [ ! -d "$SCANS_ROOT" ]; then
    echo "❌ Error: Scans directory not found: $SCANS_ROOT"
    echo "Please update SCANS_ROOT in this script"
    exit 1
fi

if [ ! -d "$GT_MASKS_ROOT" ]; then
    echo "❌ Error: Ground truth masks directory not found: $GT_MASKS_ROOT"
    echo ""
    echo "Did you run the preprocessing step?"
    echo "  cd datasets/mp3d"
    echo "  bash scripts/run_preprocess.sh"
    echo ""
    exit 1
fi

# Build command
CMD="PYTHONDONTWRITEBYTECODE=1 python test_on_mp3d.py \
  --scans_root \"$SCANS_ROOT\" \
  --gt_masks_root \"$GT_MASKS_ROOT\" \
  --output_dir \"$OUTPUT_DIR\" \
  --prompt \"$PROMPT\" \
  --limit $LIMIT"

if [ "$USE_SMALL" = true ]; then
    CMD="$CMD --small"
fi

echo "Running command:"
echo "$CMD"
echo ""

# Run
eval $CMD

EXIT_CODE=$?

if [ $EXIT_CODE -eq 0 ]; then
    echo ""
    echo "============================================================================"
    echo "✅ Test Complete!"
    echo "============================================================================"
    echo "Results saved to: $OUTPUT_DIR"
    echo ""
    echo "View results:"
    echo "  - Metrics:         $OUTPUT_DIR/results.json"
    echo "  - CSV:             $OUTPUT_DIR/results.csv"
    echo "  - Visualizations:  $OUTPUT_DIR/visualizations/"
    echo ""
    echo "Next steps:"
    echo "  1. Check visualizations to see prediction quality"
    echo "  2. Adjust prompt or model settings if needed"
    echo "  3. Run full evaluation (set LIMIT=0)"
    echo "============================================================================"
else
    echo ""
    echo "❌ Error: Test failed with exit code $EXIT_CODE"
    exit $EXIT_CODE
fi
