#!/usr/bin/env bash
set -euo pipefail
source /data6/user21312216/miniconda3/etc/profile.d/conda.sh
conda activate dosa
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
python -m rsi_demo.cli "$@"
