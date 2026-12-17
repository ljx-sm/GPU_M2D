#!/usr/bin/env bash
set -euo pipefail
project=$(cd -- "$(dirname -- "$0")/../.." && pwd)
uuid=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
if [[ -n "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)" ]]; then
    printf 'GPU 0 already has a CUDA process\n' >&2
    exit 1
fi
root="$project/artifacts/g14_l1/checkpoints"
mkdir -p "$root"
output=$(mktemp -d "$root/latency.XXXXXXXX")
printf 'GPU 0 L1 calibration output %s\n' "$output"
CUDA_VISIBLE_DEVICES="$uuid" timeout --kill-after=3s 30s \
    "$project/artifacts/g14_l1/staging/m2d_l1_calibrate" | tee "$output/latency.log"
