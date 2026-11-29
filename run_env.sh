#!/usr/bin/env bash
# Source or prefix: environment for every JISA v2 CPU job.
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="/home/js/reconhid_claude_workspace/working/jisa_v2_code/vendor/n10_03_code:/home/js/reconhid_claude_workspace/working/jisa_v2_code"
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-4}"
JV2_PY=/home/js/venv/bin/python
