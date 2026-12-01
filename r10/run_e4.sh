#!/usr/bin/env bash
# E4 outside-optimiser tool-space attacker on all 90 splits (2 attacker seeds), PAR workers, 1 BLAS thread each.
set -Eeuo pipefail
HERE=/home/js/reconhid_claude_workspace/working/jisa_v2_code
OUT="$1"; PAR="${2:-40}"
source "$HERE/run_env.sh"
export HERE OUT JV2_PY OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p "$OUT/logs"
echo "START $(date -Is)" >> "$OUT/logs/CONTROLLER.log"
xargs -P "$PAR" -I{} bash -c 'cd "$HERE" && $JV2_PY -B r10/tool_cem.py --split {} --out "$OUT" --seeds 0 1 > "$OUT/logs/{}.log" 2>&1 && echo "PASS {}" || echo "FAIL {}"' < /home/js/reconhid_claude_workspace/working/outputs/JISA_V2_20261130/R6_MAIN/logs/SPLITS.txt | tee -a "$OUT/logs/CONTROLLER.log"
echo "END $(date -Is)" >> "$OUT/logs/CONTROLLER.log"
