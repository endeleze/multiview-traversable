#!/usr/bin/env bash
set -euo pipefail
IFS=$'\n\t'

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Default output root: can override by env WALKABLE_OUT_ROOT
export WALKABLE_OUT_ROOT="${WALKABLE_OUT_ROOT:-/mnt/data/floorplan-reconstruction/outputs/walkable_masks_tokenmatch}"

# Bind host/port: external access uses your public IP 128.238.176.102
export HOST="${HOST:-0.0.0.0}"
export PORT="${PORT:-5001}"

# Make src importable (so python -m cli.viewer works)
export PYTHONPATH="${ROOT_DIR}/src:${PYTHONPATH:-}"

echo "[INFO] ROOT_DIR=${ROOT_DIR}"
echo "[INFO] WALKABLE_OUT_ROOT=${WALKABLE_OUT_ROOT}"
echo "[INFO] HOST=${HOST} PORT=${PORT}"
echo "[INFO] PYTHONPATH=${PYTHONPATH}"
echo

PYTHONDONTWRITEBYTECODE=1 python -u -m cli.viewer
