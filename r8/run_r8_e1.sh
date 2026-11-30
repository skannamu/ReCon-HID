#!/usr/bin/env bash
# R8 E1-v2: unchanged recon_adaptive (Q=120, score oracle) + random-parent control against R6 v2 models, 90 splits
set -Eeuo pipefail
HERE=/home/js/reconhid_claude_workspace/working/jisa_v2_code
OUT="$1"; PAR="$2"
source "$HERE/run_env.sh"
export HERE OUT JV2_PY OMP_NUM_THREADS=2
M=/home/js/reconhid_claude_workspace/working/outputs/JISA_V2_20261130/R6_MAIN/runner
export M
echo "START $(date -Is)" >> "$OUT/logs/CONTROLLER.log"
xargs -P "$PAR" -I{} bash -c 'cd "$HERE" && $JV2_PY -B r8/run_e_v2.py adaptive_search --models-root "$M" --split {} --out "$OUT" --banks spec__V2_rf_ext_G spec__V2_rf_ext_R spec__V2_smix_ext spec__H_V2 spec__V2_gru_old_G spec__V2_gru_old_R > "$OUT/logs/{}.log" 2>&1 && echo "PASS {}" || echo "FAIL {}"' < /home/js/reconhid_claude_workspace/working/outputs/JISA_V2_20261130/R6_MAIN/logs/SPLITS.txt | tee -a "$OUT/logs/CONTROLLER.log"
echo "END $(date -Is)" >> "$OUT/logs/CONTROLLER.log"
