#!/usr/bin/env bash
set -euo pipefail

if (( $# < 2 || $# > 3 )); then
    echo 'Usage: run_shared_pool_multi_image.sh PROFILE_DIR REPORT_DIR [WAIT_SECONDS]' >&2
    exit 2
fi

profile=$1
report=$2
wait_seconds=0
if (( $# == 3 )); then
    wait_seconds=$3
fi
stage=artifacts/g14_l1/shared_staging_20261207
reference=artifacts/g14_l1/analysis/multi_image_20261202
paths=artifacts/g14_l1/analysis/model_paths_20261202
plot_python=/data1/luojx/miniforge3/envs/vit_fault/bin/python

mkdir -p -- "$report"
exec > >(tee -a "$report/run.log") 2>&1

replay=$(mktemp -d /tmp/m2d_replay_shared.XXXXXX)/replay_shared_exposure
g++ -std=c++17 -O3 -Wall -Wextra -Werror tools/g14_l1/replay_shared_exposure.cpp -o "$replay"
python3 -B tools/g14_l1/profile_shared_exposure.py "$reference" "$paths" "$profile" \
    "$stage/m2d_l1.so" "$replay" \
    --runner "$stage/gpu_m2d_g14_l1" --images 5 --wait-for-gpu "$wait_seconds"
MPLCONFIGDIR=/tmp/m2d_shared_paper_mpl "$plot_python" -B tools/g14_l1/plot_shared_pool.py \
    "$reference" "$report" "$profile"
python3 -B tools/g14_l1/l2_flip_lifetimes.py "$report/model_summary.csv" "$report/l2_flip_lifetimes.csv"
