#!/usr/bin/env bash
# usage: d3/run_score.sh <out_root> <parallel> [extra score_conf args...]
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
source "$here/run_env.sh"
out="$1"; par="$2"; shift 2
mkdir -p "$out/logs"
free=$(df --output=avail -BG "$out" | tail -1 | tr -dc 0-9)
[ "$free" -ge 20 ] || { echo "only ${free} GB free"; exit 3; }
ls -d /home/js/reconhid_claude_workspace/working/outputs/JISA_V2_20261130/B_MAIN/test_*__cal_* | xargs -n1 basename > "$out/logs/splits.txt"
[ "$(wc -l < "$out/logs/splits.txt")" -eq 90 ] || { echo "split list"; exit 4; }
xargs -P "$par" -I{} bash -c '"$0" "$1/d3/score_conf.py" --split {} --out "$2" "${@:3}" > "$2/logs/{}.log" 2>&1 || echo "FAIL {}"' \
  "$JV2_PY" "$here" "$out" "$@" < "$out/logs/splits.txt"
echo "done: $(ls "$out"/test_*/DONE 2>/dev/null | wc -l) / 90"
