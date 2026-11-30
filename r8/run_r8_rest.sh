#!/usr/bin/env bash
# R8 (after R7 scoring): E2-v2 on v1 (B_MAIN) and v2 (R6) models, E3 zero-query surrogate, Q600 on 10 designated
# splits for V2_G/H_V2, physical re-scoring of v2 arms. All scripts are unchanged Phase E/F code via wrappers.
set -Eeuo pipefail
HERE=/home/js/reconhid_claude_workspace/working/jisa_v2_code
D=/home/js/reconhid_claude_workspace/working/drafts/r8
O=/home/js/reconhid_claude_workspace/working/outputs/JISA_V2_20261130
SPL=$O/R6_MAIN/logs/SPLITS.txt
DES=$HERE/protocols/E_DESIGNATED_SPLITS.txt
M=$O/R6_MAIN/runner
source "$HERE/run_env.sh"
export HERE D O M JV2_PY OMP_NUM_THREADS=2
cd "$HERE"
run() { # name parallel splits_file command-with-{}
  local name=$1 par=$2 sf=$3; shift 3
  mkdir -p "$O/$name/logs"; export CMD="$*" NAME=$name
  echo "START $(date -Is)" >> "$O/$name/logs/CONTROLLER.log"
  xargs -P "$par" -I{} bash -c 'eval "${CMD//@S@/{}}" > "$O/$NAME/logs/{}.log" 2>&1 && echo "PASS {}" || echo "FAIL {}"' < "$sf" | tee -a "$O/$name/logs/CONTROLLER.log"
  echo "END $(date -Is)" >> "$O/$name/logs/CONTROLLER.log"
}
run R8_E1 12 "$SPL" '$JV2_PY -B $D/run_e_v2.py adaptive_search --models-root $M --split @S@ --out $O/R8_E1 --banks spec__V2_rf_ext_G spec__V2_rf_ext_R spec__V2_smix_ext spec__H_V2 spec__V2_gru_old_G spec__V2_gru_old_R' &
run R8_E3 12 "$SPL" '$JV2_PY -B $D/surrogate_attack.py --split @S@ --out $O/R8_E3' &
wait
run R8_E2V2_V1 12 "$SPL" '$JV2_PY -B $D/human_space_v2.py --models-root $O/B_MAIN --split @S@ --out $O/R8_E2V2_V1 --banks rq2__random_iterative rq2__recon_hid spec__STAT960 spec__H_GG' &
run R8_E2V2_V2 12 "$SPL" '$JV2_PY -B $D/human_space_v2.py --models-root $M --split @S@ --out $O/R8_E2V2_V2 --banks spec__V2_rf_ext_G spec__V2_rf_ext_R spec__H_V2' &
wait
run R8_Q600 10 "$DES" '$JV2_PY -B $D/run_e_v2.py adaptive_search_q --models-root $M --split @S@ --out $O/R8_Q600 --rounds 25 --banks spec__V2_rf_ext_G spec__H_V2' &
run R8_FPHYS 12 "$SPL" '$JV2_PY -B $D/run_f_v2.py --models-root $M --split @S@ --out $O/R8_FPHYS --physical-manifest $HERE/protocols/PHYSICAL_49_MANIFEST.json' &
wait
echo ALL_DONE
