#!/usr/bin/env bash
# usage: run_loop2.sh <out_root> <parallel> <jobs_file: "split config device" per line>
set -Eeuo pipefail
HERE=/home/js/reconhid_claude_workspace/working/jisa_v2_code
OUT="$1"; PAR="$2"; JOBS="$3"
source "$HERE/run_env.sh"
export CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=6 HERE OUT JV2_PY
echo "START $(date -Is)" >> "$OUT/logs/CONTROLLER.log"
xargs -P "$PAR" -L1 bash -c 'cd "$HERE" && $JV2_PY -B loop2/loop.py --split "$0" --config "$1" --device "$2" --out "$OUT/loops" > "$OUT/logs/loop_$0_$1.log" 2>&1 && echo "PASS $0 $1" || echo "FAIL $0 $1"' < "$JOBS" | tee -a "$OUT/logs/CONTROLLER.log"
echo "END $(date -Is)" >> "$OUT/logs/CONTROLLER.log"
