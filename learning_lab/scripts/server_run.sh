#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
CONFIG="${1:-learning_lab/configs/server.json}"
RUN_DIR="${2:-runs/server-$(date -u +%Y%m%dT%H%M%SZ)}"
if (( $# > 0 )); then shift; fi
if (( $# > 0 )); then shift; fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MPLBACKEND=Agg
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/.cache/matplotlib}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
PYTHON="${PYTHON:-python}"
"$PYTHON" -u -m learning_lab.run --config "$CONFIG" --run-dir "$RUN_DIR" --preflight-only "$@"
"$PYTHON" -u -m learning_lab.run --config "$CONFIG" --run-dir "$RUN_DIR" "$@"
