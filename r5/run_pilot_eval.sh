#!/usr/bin/env bash
# usage: run_pilot_eval.sh <phase_root> <splits_file> <parallel> <spec names...>
# 1) transfer/runner.py fits RF/XGB/MLP on each spec bank (models saved) 2) r5/score_dev.py scores A_conf dev sets + SBU
set -Eeuo pipefail
HERE=/home/js/reconhid_claude_workspace/working/jisa_v2_code
ROOT="$1"; SPLITS="$2"; PAR="$3"; shift 3
source "$HERE/run_env.sh"
BANKS=""; DIRS=""
for n in "$@"; do BANKS="$BANKS spec:$ROOT/loops/{split}/$n.json"; DIRS="$DIRS spec__$n"; done
export HERE ROOT JV2_PY BANKS DIRS
mkdir -p "$ROOT/logs"
echo "START $(date -Is)" >> "$ROOT/logs/EVAL.log"
xargs -P "$PAR" -I{} bash -c 'cd "$HERE" && $JV2_PY -B transfer/runner.py --split {} --out-root "$ROOT/runner" --banks $(echo $BANKS | sed "s/{split}/{}/g") --targets random_forest xgboost mlp > "$ROOT/logs/runner_{}.log" 2>&1 && $JV2_PY -B r5/score_dev.py --split {} --models-root "$ROOT/runner" --banks $DIRS --out "$ROOT/dev" > "$ROOT/logs/dev_{}.log" 2>&1 && echo "PASS {}" || echo "FAIL {}"' < "$SPLITS" | tee -a "$ROOT/logs/EVAL.log"
echo "END $(date -Is)" >> "$ROOT/logs/EVAL.log"
