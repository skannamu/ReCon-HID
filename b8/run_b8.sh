#!/usr/bin/env bash
# Run B8 OOF thresholds for all 90 splits in parallel (CPU only).
# Usage: b8/run_b8.sh <out_root> <parallel> [extra args for oof_threshold.py]
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$1"; PAR="$2"; shift 2
case "$OUT" in /home/js/reconhid_claude_workspace/working/outputs/JISA_V2_20261130/?*) ;; *) echo "STOP: out root outside JISA_V2 output root"; exit 2;; esac
FREE_GB=$(df -BG --output=avail /home/js | tail -1 | tr -dc 0-9); [[ "$FREE_GB" -ge 20 ]] || { echo "STOP: only ${FREE_GB}G free on /home"; exit 2; }
source "$HERE/run_env.sh"
mkdir -p "$OUT/logs"
SPLITS="$OUT/logs/SPLITS.txt"
"$JV2_PY" -I -c 'import json;print("\n".join(json.load(open("/data/reconhid_js/paper_readiness/phase4_transfer_all90_v1/MANIFEST.json"))["splits"]))' > "$SPLITS"
[[ "$(wc -l < "$SPLITS")" == 90 ]] || { echo "STOP: split list != 90"; exit 2; }
export HERE OUT JV2_PY
if [[ $# -gt 0 ]]; then ARGS="$(printf '%q ' "$@")"; else ARGS=""; fi; export ARGS
echo "START $(date -Is) parallel=$PAR args=$ARGS" >> "$OUT/logs/CONTROLLER.log"
xargs -P "$PAR" -I{} bash -c 'cd "$HERE" && eval "$JV2_PY -B b8/oof_threshold.py --split {} --out-root \"$OUT\" $ARGS" > "$OUT/logs/{}.log" 2>&1 && echo "PASS {}" || echo "FAIL {}"' < "$SPLITS" | tee -a "$OUT/logs/CONTROLLER.log"
echo "END $(date -Is)" >> "$OUT/logs/CONTROLLER.log"
