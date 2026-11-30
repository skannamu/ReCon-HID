#!/usr/bin/env bash
# R1c enrolment-threshold operating curves + independent verification (CPU, <= 36 workers).
# Usage: bash run_enr_curves.sh [OUT_DIR] [extra enr_curves.py args...]
set -euo pipefail
W=/home/js/reconhid_claude_workspace/working
OUT=${1:-$W/outputs/JISA_V2_20261130/R1C_ENR_CURVES}
shift || true
source $W/jisa_v2_code/run_env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd $W/jisa_v2_code/r1c
$JV2_PY enr_curves.py --out "$OUT" --workers 36 "$@"
# the verifier reads the B_MAIN / D3_CONF layout; skip it for other roots
if [ $# -eq 0 ]; then $JV2_PY verify_r1c.py --dir "$OUT"; fi
