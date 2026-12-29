#!/usr/bin/env bash
# 验收门禁: 1 步 probe 精确 dump -> 同口径 metrics -> 对比 baseline -> 输出表
# 用法: tools/run_accept.sh [TAG] [--no-probe] [--update-baseline]
# 口径固定: 1 个物理时间步 (POC_NSTEPS=1, 4 outer), 同一物理时刻 t=0.0019617331,
#           同一 final 相位; golden 末态 = refdump/case1step/<t> + after_steam/after_EEqn.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
TAG="ext15"; SKIP_PROBE=0; UPDATE_BASE=0
for arg in "$@"; do
  case "$arg" in
    --no-probe) SKIP_PROBE=1 ;;
    --update-baseline) UPDATE_BASE=1 ;;
    -*) echo "unknown option $arg" >&2; exit 2 ;;
    *) TAG="$arg" ;;
  esac
done
PROBE_DIR="${PROBE_DIR:-results/probe_${TAG}}"
LOG="logs/probe_${TAG}.log"
mkdir -p "$PROBE_DIR" logs results
if [ "$SKIP_PROBE" -eq 0 ]; then
  echo "[run_accept] probe: POC_NSTEPS=1 POC_PROBE=$PROBE_DIR bin/poc ref/case 0.0019616331 $PROBE_DIR"
  POC_NSTEPS=1 POC_PROBE="$PWD/$PROBE_DIR" bin/poc ref/case 0.0019616331 "$PWD/$PROBE_DIR" > "$LOG" 2>&1
fi
SNAP="$PROBE_DIR/0.0019617331"
if [ ! -d "$SNAP" ]; then echo "missing snapshot dir $SNAP" >&2; exit 1; fi
CMP=()
if [ -f results/accept_metrics_baseline.json ]; then
  CMP=(--compare-json results/accept_metrics_baseline.json)
fi
python3 tools/accept_metrics.py \
  --ours "$SNAP" --ours-probe "$PROBE_DIR" --dt 1e-7 \
  --out-json "results/accept_metrics_${TAG}.json" \
  --out-md "results/accept_metrics_${TAG}.md" \
  --write-bistable "results/bistable_cells_${TAG}.txt" \
  "${CMP[@]}" > "results/accept_metrics_${TAG}.txt"
cat "results/accept_metrics_${TAG}.txt"
if [ "$UPDATE_BASE" -eq 1 ]; then
  cp "results/accept_metrics_${TAG}.json" results/accept_metrics_baseline.json
  echo "[run_accept] baseline updated from $TAG"
fi