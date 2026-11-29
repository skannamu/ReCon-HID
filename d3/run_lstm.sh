#!/usr/bin/env bash
# usage: [EXTRA="--physical-list F"] d3/run_lstm.sh <out_root> <parallel_per_gpu> <inputs: aconf|physical|selftest>
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
source "$here/run_env.sh"
out="$1"; par="$2"; inp="$3"
export EXTRA="${EXTRA:-}"
mkdir -p "$out/logs"
free=$(df --output=avail -BG "$out" | tail -1 | tr -dc 0-9)
[ "$free" -ge 20 ] || { echo "only ${free} GB free"; exit 3; }
ls -d /home/js/reconhid_claude_workspace/working/outputs/JISA_V2_20261130/B_MAIN/test_*__cal_* | xargs -n1 basename > "$out/logs/splits.txt"
[ "$(wc -l < "$out/logs/splits.txt")" -eq 90 ] || { echo "split list"; exit 4; }
awk '{print NR%2, $0}' "$out/logs/splits.txt" > "$out/logs/jobs.txt"
xargs -P "$((2 * par))" -L1 bash -c 'CUDA_VISIBLE_DEVICES=$4 "$0" "$1/d3/score_lstm.py" --split "$5" --out "$2" --inputs "$3" --device cuda:0 $EXTRA > "$2/logs/$5.log" 2>&1 || echo "FAIL $5"' \
  "$JV2_PY" "$here" "$out" "$inp" < "$out/logs/jobs.txt"
echo "done: $(ls "$out"/test_*/DONE 2>/dev/null | wc -l) / 90"
