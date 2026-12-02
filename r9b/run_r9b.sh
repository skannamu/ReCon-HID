#!/usr/bin/env bash
# R9b reruns with score saving (same seeds as R8): E3 and E2-v2 (v1 and v2 models), 90 splits
set -Eeuo pipefail
HERE=/home/js/reconhid_claude_workspace/working/jisa_v2_code
D=/home/js/reconhid_claude_workspace/working/drafts/r9b
O=/home/js/reconhid_claude_workspace/working/outputs/JISA_V2_20261130
SPL=$O/R6_MAIN/logs/SPLITS.txt
M=$O/R6_MAIN/runner
source "$HERE/run_env.sh"
export HERE D O M JV2_PY OMP_NUM_THREADS=2
cd "$HERE"
run() {
  local name=$1 par=$2; shift 2
  mkdir -p "$O/$name/logs"; export CMD="$*" NAME=$name
  echo "START $(date -Is)" >> "$O/$name/logs/CONTROLLER.log"
  xargs -P "$par" -I{} bash -c 'eval "${CMD//@S@/{}}" > "$O/$NAME/logs/{}.log" 2>&1 && echo "PASS {}" || echo "FAIL {}"' < "$SPL" | tee -a "$O/$name/logs/CONTROLLER.log"
  echo "END $(date -Is)" >> "$O/$name/logs/CONTROLLER.log"
}
run R9B_E3 14 '$JV2_PY -B $D/surrogate_attack_scores.py --split @S@ --out $O/R9B_E3' &
run R9B_E2V2_V1 14 '$JV2_PY -B $D/human_space_v2_scores.py --models-root $O/B_MAIN --split @S@ --out $O/R9B_E2V2_V1 --banks rq2__random_iterative rq2__recon_hid spec__STAT960 spec__H_GG' &
run R9B_E2V2_V2 14 '$JV2_PY -B $D/human_space_v2_scores.py --models-root $M --split @S@ --out $O/R9B_E2V2_V2 --banks spec__V2_rf_ext_G spec__V2_rf_ext_R spec__H_V2' &
wait
echo ALL_DONE
