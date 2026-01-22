#!/usr/bin/env bash
# Simple quick test script - uses config.yaml for all settings
# Just run: bash quick_test.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "============================================================================"
echo "RoomSketch Quick Test - Florence-2 + SAM2 on Matterport3D"
echo "============================================================================"
echo ""
echo "This script uses settings from config.yaml"
echo "To customize, edit config.yaml in the project root"
echo ""
echo "============================================================================"
echo ""

# Check if config.yaml exists
if [ ! -f "../config.yaml" ]; then
    echo "❌ Error: config.yaml not found in project root"
    echo ""
    echo "Please create config.yaml:"
    echo "  1. Copy config.yaml from the project"
    echo "  2. Update matterport3d.scans_root"
    echo "  3. Update matterport3d.gt_masks_root"
    echo ""
    exit 1
fi

# Run test
python test_on_mp3d.py "$@"

EXIT_CODE=$?

if [ $EXIT_CODE -eq 0 ]; then
    echo ""
    echo "============================================================================"
    echo "✅ Quick Test Complete!"
    echo "============================================================================"
    echo ""
    echo "Check the output directory for:"
    echo "  - results.json (detailed metrics)"
    echo "  - results.csv (easy analysis)"
    echo "  - visualizations/ (comparison images)"
    echo ""
    echo "To run full evaluation, edit config.yaml and set:"
    echo "  evaluation.quick_test.limit: 0"
    echo ""
    echo "Or override from command line:"
    echo "  python test_on_mp3d.py --limit 0"
    echo "============================================================================"
else
    echo ""
    echo "❌ Test failed with exit code $EXIT_CODE"
    echo ""
    echo "Common issues:"
    echo "  1. Paths not configured in config.yaml"
    echo "  2. Ground truth masks not generated yet"
    echo "     → Run: cd ../datasets/mp3d && bash scripts/run_preprocess.sh"
    echo "  3. Missing dependencies"
    echo "     → Run: pip install -r requirements.txt"
    echo ""
    exit $EXIT_CODE
fi
