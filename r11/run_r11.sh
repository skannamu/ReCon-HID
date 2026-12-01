#!/usr/bin/env bash
# X6/X7 (2026-12-02, post hoc, exploratory; pre-registered in working/LOG.md) on the ten designated splits
# (one per Test participant; Calibration = next participant in sorted order, as E1 Q600 and the R5 pilot):
# tool-covered loop (rf_tool G/R, smix_tool) -> runner (RF/XGB/MLP) -> dev scoring (A_conf, SBU),
# exploratory A_conf2/Aalto scoring, E4 extension (reference banks, T banks, layered detectors).
set -Eeuo pipefail
HERE=/home/js/reconhid_claude_workspace/working/jisa_v2_code
ROOT="$1"; PAR="${2:-10}"
source "$HERE/run_env.sh"
mkdir -p "$ROOT/logs"
[ -e "$ROOT/logs/CONTROLLER.log" ] && mv "$ROOT/logs/CONTROLLER.log" "$ROOT/logs/CONTROLLER_$(date +%H%M%S).log"
SPL="$ROOT/logs/SPLITS.txt"
printf '%s\n' test_p001__cal_p003 test_p003__cal_p004 test_p004__cal_p005 test_p005__cal_p006 test_p006__cal_p011 \
  test_p011__cal_p012 test_p012__cal_p013 test_p013__cal_p014 test_p014__cal_p015 test_p015__cal_p001 > "$SPL"
: > "$ROOT/logs/JOBS.txt"
for c in rf_tool smix_tool; do while read -r s; do echo "$s $c" >> "$ROOT/logs/JOBS.txt"; done < "$SPL"; done
export HERE ROOT JV2_PY OMP_NUM_THREADS=4
echo "LOOP_START $(date -Is)" >> "$ROOT/logs/CONTROLLER.log"
xargs -P 20 -L1 bash -c '[ -e "$ROOT/loops/$0/DONE_$1" ] && echo "PASS $0 $1 (already done)" && exit 0; cd "$HERE" && $JV2_PY -B r11/loop_tool.py --split "$0" --config "$1" --device cpu --out "$ROOT/loops" > "$ROOT/logs/loop_$0_$1.log" 2>&1 && echo "PASS $0 $1" || echo "FAIL $0 $1"' < "$ROOT/logs/JOBS.txt" | tee -a "$ROOT/logs/CONTROLLER.log"
grep -q '^FAIL' "$ROOT/logs/CONTROLLER.log" && { echo "STOP: loop failures"; exit 3; }
B="spec:$ROOT/loops/{split}/V2_rf_tool_G.json spec:$ROOT/loops/{split}/V2_rf_tool_R.json spec:$ROOT/loops/{split}/V2_smix_tool.json"
D="spec__V2_rf_tool_G spec__V2_rf_tool_R spec__V2_smix_tool"
export B D
echo "RUNNER_START $(date -Is)" >> "$ROOT/logs/CONTROLLER.log"
xargs -P "$PAR" -I{} bash -c 'cd "$HERE" && $JV2_PY -B transfer/runner.py --split {} --out-root "$ROOT/runner" --banks $(echo $B | sed "s/{split}/{}/g") --targets random_forest xgboost mlp > "$ROOT/logs/runner_{}.log" 2>&1 && echo "PASS runner {}" || echo "FAIL runner {}"' < "$SPL" | tee -a "$ROOT/logs/CONTROLLER.log"
grep -q '^FAIL runner' "$ROOT/logs/CONTROLLER.log" && { echo "STOP: runner failures"; exit 4; }
echo "EVAL_START $(date -Is)" >> "$ROOT/logs/CONTROLLER.log"
xargs -P "$PAR" -I{} bash -c 'cd "$HERE" && OMP_NUM_THREADS=1 $JV2_PY -B r11/e4_ext.py --split {} --out "$ROOT/e4x" --t-runner "$ROOT/runner" > "$ROOT/logs/e4x_{}.log" 2>&1 && echo "PASS e4x {}" || echo "FAIL e4x {}"' < "$SPL" | tee -a "$ROOT/logs/CONTROLLER.log" &
xargs -P 5 -I{} bash -c 'cd "$HERE" && $JV2_PY -B r5/score_dev.py --split {} --models-root "$ROOT/runner" --banks $D --out "$ROOT/dev" > "$ROOT/logs/dev_{}.log" 2>&1 && $JV2_PY -B r11/score_conf2_x.py --split {} --models-root "$ROOT/runner" --banks $D --out "$ROOT/conf2" > "$ROOT/logs/conf2_{}.log" 2>&1 && echo "PASS score {}" || echo "FAIL score {}"' < "$SPL" | tee -a "$ROOT/logs/CONTROLLER.log"
wait
echo "END $(date -Is)" >> "$ROOT/logs/CONTROLLER.log"
