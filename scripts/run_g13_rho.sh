#!/usr/bin/env bash
# GPU DRAM+L2 sensitivity, ECC off; reuse rho=1, supplement rho=100.
set -euo pipefail
cd /data1/luojx/GPU_M2D
exec /data1/luojx/miniforge3/envs/vit_fault/bin/python -B tools/g13_rho/run.py "$@"
