#!/usr/bin/env bash
# Run transfer/runner.py for all 90 N10 splits in parallel (CPU only).
# Usage: run_all_splits.sh <out_root> <parallel> -- <runner args except --split/--out-root>
# Example:
#   run_all_splits.sh /data/reconhid_js/paper_readiness/JISA_V2_20261130/A2_G0 30 -- \
#       --banks rq2:random_iterative ablation:guided_window_random_parent \
#               ablation:random_window_guided_parent rq2:recon_hid --targets random_forest xgboost
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$1"; PAR="$2"; shift 2
[[ "${1:-}" == "--" ]] && shift
case "$OUT" in /data/reconhid_js/paper_readiness/JISA_V2_20261130/?*) ;; *) echo "STOP: out root outside JISA_V2"; exit 2;; esac
source "$HERE/run_env.sh"
mkdir -p "$OUT/logs"
SPLITS="$OUT/logs/SPLITS.txt"
"$JV2_PY" -I -c 'import json;print("\n".join(json.load(open("/data/reconhid_js/paper_readiness/phase4_transfer_all90_v1/MANIFEST.json"))["splits"]))' > "$SPLITS"
[[ "$(wc -l < "$SPLITS")" == 90 ]] || { echo "STOP: split list != 90"; exit 2; }
export HERE OUT JV2_PY
ARGS="$(printf '%q ' "$@")"; export ARGS
echo "START $(date -Is) parallel=$PAR args=$ARGS" >> "$OUT/logs/CONTROLLER.log"
xargs -P "$PAR" -I{} bash -c 'cd "$HERE" && eval "$JV2_PY -B transfer/runner.py --split {} --out-root \"$OUT\" $ARGS" > "$OUT/logs/{}.log" 2>&1 && echo "PASS {}" || echo "FAIL {}"' < "$SPLITS" | tee -a "$OUT/logs/CONTROLLER.log"
echo "END $(date -Is)" >> "$OUT/logs/CONTROLLER.log"
grep -c '^PASS' "$OUT/logs/CONTROLLER.log" || true
