#!/usr/bin/env bash
# R6 full run: loops (rf_ext, gru_old, smix_ext) on 90 splits -> H_V2 spec -> runner (6 banks x RF/XGB/MLP,
# models saved) -> dev scoring (A_conf + SBU) -> OOF M1 thresholds (V2_G, H_V2; RF/XGB)
set -Eeuo pipefail
HERE=/home/js/reconhid_claude_workspace/working/jisa_v2_code
ROOT="$1"; LPAR="$2"; EPAR="$3"
source "$HERE/run_env.sh"
mkdir -p "$ROOT/logs"
SPL="$ROOT/logs/SPLITS.txt"
"$JV2_PY" -I -c 'import json;print("\n".join(json.load(open("/data/reconhid_js/paper_readiness/phase4_transfer_all90_v1/MANIFEST.json"))["splits"]))' > "$SPL"
[[ "$(wc -l < "$SPL")" == 90 ]] || { echo "STOP: split list != 90"; exit 2; }
i=0; : > "$ROOT/logs/JOBS.txt"
for c in gru_old rf_ext smix_ext; do while read -r s; do echo "$s $c cuda:$((i%2))" >> "$ROOT/logs/JOBS.txt"; i=$((i+1)); done < "$SPL"; done
bash "$HERE/r5/run_loop2.sh" "$ROOT" "$LPAR" "$ROOT/logs/JOBS.txt"
grep -q '^FAIL' "$ROOT/logs/CONTROLLER.log" && { echo "STOP: loop failures"; exit 3; }
export HERE ROOT JV2_PY
B="spec:$ROOT/loops/{split}/V2_rf_ext_G.json spec:$ROOT/loops/{split}/V2_rf_ext_R.json spec:$ROOT/loops/{split}/V2_smix_ext.json spec:$ROOT/loops/{split}/H_V2.json spec:$ROOT/loops/{split}/V2_gru_old_G.json spec:$ROOT/loops/{split}/V2_gru_old_R.json"
D="spec__V2_rf_ext_G spec__V2_rf_ext_R spec__V2_smix_ext spec__H_V2 spec__V2_gru_old_G spec__V2_gru_old_R"
O="spec:$ROOT/loops/{split}/V2_rf_ext_G.json spec:$ROOT/loops/{split}/H_V2.json"
export B D O
echo "EVAL_START $(date -Is)" >> "$ROOT/logs/EVAL.log"
xargs -P "$EPAR" -I{} bash -c 'cd "$HERE" && $JV2_PY -B r6/make_hv2.py --split {} --loops "$ROOT/loops" --config rf_ext > "$ROOT/logs/hv2_{}.log" 2>&1 && $JV2_PY -B transfer/runner.py --split {} --out-root "$ROOT/runner" --banks $(echo $B | sed "s/{split}/{}/g") --targets random_forest xgboost mlp > "$ROOT/logs/runner_{}.log" 2>&1 && $JV2_PY -B r5/score_dev.py --split {} --models-root "$ROOT/runner" --banks $D --out "$ROOT/dev" > "$ROOT/logs/dev_{}.log" 2>&1 && $JV2_PY -B r6/oof_v2.py --split {} --out-root "$ROOT/oof" --main-root "$ROOT/runner" --banks $(echo $O | sed "s/{split}/{}/g") > "$ROOT/logs/oof_{}.log" 2>&1 && echo "PASS {}" || echo "FAIL {}"' < "$SPL" | tee -a "$ROOT/logs/EVAL.log"
echo "EVAL_END $(date -Is)" >> "$ROOT/logs/EVAL.log"
