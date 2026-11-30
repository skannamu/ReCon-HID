#!/usr/bin/env bash
# R2 launcher: score the four prior-work detectors on all 90 splits (one worker per Test
# participant, 4 BLAS threads each -> <= 40 cores), then analyse.
#   bash run_r2.sh [OUT] [ATTACK_MANIFEST] [ANALYZE_FLAGS...]
# Defaults: OUT = outputs/JISA_V2_20261130/R2_PRIOR, manifest = D1_CONF/A_CONF_MANIFEST.json,
# analyze flags = --compare. For a new attack manifest use a new OUT and e.g.
#   bash run_r2.sh <OUT_NEW> <MANIFEST_NEW> --primary <sets>
set -euo pipefail
source /home/js/reconhid_claude_workspace/working/jisa_v2_code/run_env.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
V2=/home/js/reconhid_claude_workspace/working/outputs/JISA_V2_20261130
HERE=/home/js/reconhid_claude_workspace/working/jisa_v2_code/r2
OUT=${1:-$V2/R2_PRIOR}
MAN=${2:-$V2/D1_CONF/A_CONF_MANIFEST.json}
shift $(( $# > 2 ? 2 : $# )) || true
AFLAGS=("$@")
[ ${#AFLAGS[@]} -eq 0 ] && AFLAGS=(--compare)
mkdir -p "$OUT/logs"
cd "$HERE"
pids=()
for p in p001 p003 p004 p005 p006 p011 p012 p013 p014 p015; do
  splits=$(cd "$V2/B_MAIN" && ls -d test_${p}__cal_* | sort)
  $JV2_PY prior_detectors.py score --splits $splits --out "$OUT" --attack-manifest "$MAN" \
    > "$OUT/logs/score_$p.log" 2>&1 &
  pids+=($!)
done
fail=0
for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
[ $fail -eq 0 ] || { echo "SCORE_FAILED (see $OUT/logs)"; exit 1; }
$JV2_PY prior_detectors.py analyze --out "$OUT" "${AFLAGS[@]}" > "$OUT/logs/analyze.log" 2>&1
echo "R2_DONE $(date -Is)"
