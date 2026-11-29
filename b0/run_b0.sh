#!/usr/bin/env bash
# Run B0 LOTPO for all 45 training-participant sets in parallel (CPU only).
# Usage: b0/run_b0.sh <out_root> <parallel> [extra args for normal_rule_lotpo.py]
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$1"; PAR="$2"; shift 2
case "$OUT" in /home/js/reconhid_claude_workspace/working/outputs/JISA_V2_20261130/?*) ;; *) echo "STOP: out root outside JISA_V2 output root"; exit 2;; esac
FREE_GB=$(df -BG --output=avail /home/js | tail -1 | tr -dc 0-9); [[ "$FREE_GB" -ge 20 ]] || { echo "STOP: only ${FREE_GB}G free on /home"; exit 2; }
source "$HERE/run_env.sh"
mkdir -p "$OUT/logs"
export HERE OUT JV2_PY
if [[ $# -gt 0 ]]; then ARGS="$(printf '%q ' "$@")"; else ARGS=""; fi; export ARGS
echo "START $(date -Is) parallel=$PAR args=$ARGS" >> "$OUT/logs/CONTROLLER.log"
seq 0 44 | xargs -P "$PAR" -I{} bash -c 'cd "$HERE" && eval "$JV2_PY -B b0/normal_rule_lotpo.py --t-index {} --out-root \"$OUT\" $ARGS" > "$OUT/logs/T{}.log" 2>&1 && echo "PASS {}" || echo "FAIL {}"' | tee -a "$OUT/logs/CONTROLLER.log"
echo "END $(date -Is)" >> "$OUT/logs/CONTROLLER.log"
