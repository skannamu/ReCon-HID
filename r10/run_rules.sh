#!/usr/bin/env bash
# Rule baselines through the R2 pipeline: bash run_rules.sh OUT MANIFEST [ANALYZE_FLAGS...]
set -euo pipefail
source /home/js/reconhid_claude_workspace/working/jisa_v2_code/run_env.sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
V2=/home/js/reconhid_claude_workspace/working/outputs/JISA_V2_20261130
HERE=/home/js/reconhid_claude_workspace/working/jisa_v2_code/r10
OUT=$1; MAN=$2; shift 2; AFLAGS=("$@")
mkdir -p "$OUT/logs"; cd "$HERE"
pids=()
for p in p001 p003 p004 p005 p006 p011 p012 p013 p014 p015; do
  splits=$(cd "$V2/B_MAIN" && ls -d test_${p}__cal_* | sort)
  $JV2_PY rule_baselines.py score --splits $splits --out "$OUT" --attack-manifest "$MAN" --no-sbu > "$OUT/logs/score_$p.log" 2>&1 &
  pids+=($!)
done
fail=0; for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
[ $fail -eq 0 ] || { echo "SCORE_FAILED $OUT"; exit 1; }
$JV2_PY rule_baselines.py analyze --out "$OUT" "${AFLAGS[@]}" > "$OUT/logs/analyze.log" 2>&1
echo "RULES_DONE $OUT $(date -Is)"
