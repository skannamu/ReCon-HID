#!/usr/bin/env bash
# R12 analysis chain on the uploaded lab bundle: bash run_r12.sh <R12_UPLOAD_*.zip>
# intake -> windows -> score (10 participants in parallel, 4 BLAS threads each) -> analyze. CPU only, no training.
set -euo pipefail
source /home/js/reconhid_claude_workspace/working/jisa_v2_code/run_env.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
HERE=/home/js/reconhid_claude_workspace/working/jisa_v2_code
V2=/home/js/reconhid_claude_workspace/working/outputs/JISA_V2_20261130
OUT=$V2/R12
UP=$1
mkdir -p "$OUT/logs"
cd "$HERE"
[ -f "$OUT/INTAKE/DONE" ] || $JV2_PY r12/intake.py --upload "$UP" --out "$OUT/INTAKE" > "$OUT/logs/intake.log" 2>&1
[ -f "$OUT/WINDOWS/DONE" ] || $JV2_PY r12/build_windows.py --intake "$OUT/INTAKE" --out "$OUT/WINDOWS" > "$OUT/logs/windows.log" 2>&1
pids=()
for p in p001 p003 p004 p005 p006 p011 p012 p013 p014 p015; do
  ( for sp in $(cd "$V2/B_MAIN" && ls -d test_${p}__cal_* | sort); do
      [ -f "$OUT/SCORES/$sp/DONE" ] && continue
      $JV2_PY r12/score_r12.py --split "$sp" --windows "$OUT/WINDOWS" --out "$OUT/SCORES" || exit 1
    done ) > "$OUT/logs/score_$p.log" 2>&1 &
  pids+=($!)
done
fail=0; for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
[ $fail -eq 0 ] || { echo "R12_SCORE_FAILED"; exit 1; }
$JV2_PY r12/analyze_r12.py --intake "$OUT/INTAKE" --scores "$OUT/SCORES" --out "$OUT/ANALYSIS" > "$OUT/logs/analyze.log" 2>&1
echo "R12_DONE $(date -Is)"
