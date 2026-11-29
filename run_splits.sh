#!/usr/bin/env bash
# usage: run_splits.sh <script.py> <out_root> <parallel> <split_list_file|all> [script args...]
# Runs <script.py> --split S --out <out_root> [args] for every split (CPU env), logs per split.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/run_env.sh"
script="$1"; out="$2"; par="$3"; list="$4"; shift 4
mkdir -p "$out/logs"
free=$(df --output=avail -BG "$out" | tail -1 | tr -dc 0-9)
[ "$free" -ge 20 ] || { echo "only ${free} GB free"; exit 3; }
if [ "$list" = all ]; then
  ls -d /home/js/reconhid_claude_workspace/working/outputs/JISA_V2_20261130/B_MAIN/test_*__cal_* | xargs -n1 basename > "$out/logs/splits.txt"
else
  cp "$list" "$out/logs/splits.txt"
fi
xargs -P "$par" -I{} bash -c '"$0" "$1" --split {} --out "$2" "${@:3}" > "$2/logs/{}.log" 2>&1 || echo "FAIL {}"' \
  "$JV2_PY" "$here/$script" "$out" "$@" < "$out/logs/splits.txt"
echo "done: $(ls "$out"/test_*/DONE 2>/dev/null | wc -l) / $(wc -l < "$out/logs/splits.txt")"
