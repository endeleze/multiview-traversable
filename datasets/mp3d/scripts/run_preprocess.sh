#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CFG="${CFG:-$ROOT_DIR/configs/mp3d.yaml}"
KW="${KW:-$ROOT_DIR/configs/keywords.yaml}"

LIMIT_SCANS="${LIMIT_SCANS:-0}"
LIMIT_PANOS="${LIMIT_PANOS:-0}"

LOG_DIR="$ROOT_DIR/logs"
mkdir -p "$LOG_DIR"
TS="$(date +"%Y%m%d_%H%M%S")"
LOG="$LOG_DIR/preprocess_${TS}.log"

# Ensure python can import from src/
export PYTHONPATH="$ROOT_DIR/src:${PYTHONPATH:-}"

echo "[INFO] ROOT_DIR=$ROOT_DIR" | tee "$LOG"
echo "[INFO] CFG=$CFG"          | tee -a "$LOG"
echo "[INFO] KW=$KW"            | tee -a "$LOG"
echo "[INFO] LIMIT_SCANS=$LIMIT_SCANS LIMIT_PANOS=$LIMIT_PANOS" | tee -a "$LOG"
echo "[INFO] PYTHONPATH=$PYTHONPATH" | tee -a "$LOG"
echo "[INFO] Launching preprocess..." | tee -a "$LOG"

PYTHONDONTWRITEBYTECODE=1 python -u -m cli.preprocess \
  --cfg "$CFG" \
  --kw "$KW" \
  --limit_scans "$LIMIT_SCANS" \
  --limit_panos "$LIMIT_PANOS" \
  2>&1 | tee -a "$LOG"

echo "[INFO] Done. Log saved to: $LOG"
