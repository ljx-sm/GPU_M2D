#!/usr/bin/env bash
set -euo pipefail

project=$(cd -- "$(dirname -- "$0")/../.." && pwd)
stage="$project/artifacts/g14_l1/staging"
engine=/data1/luojx/g7_models/resnet50/clean.engine
samples=/data1/luojx/datasets/imagenet1k/splits/g7_eval_10000_perclass10.csv
gpu_uuid=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
mode=${1:-lazy}
case "$mode" in
    eager|lazy|baseline) ;;
    *) printf 'usage: %s [eager|lazy|baseline]\n' "$0" >&2; exit 2 ;;
esac

mkdir -p "$project/artifacts/g14_l1/checkpoints"
run=$(mktemp -d "$project/artifacts/g14_l1/checkpoints/resnet50_inventory.XXXXXXXX")
printf 'ResNet-50 inventory output %s\n' "$run"
head -n 2 "$samples" > "$run/one_image.csv"

checkpoint=(--l1-inventory 0)
tool_env=(-u LD_PRELOAD -u CUDA_INJECTION64_PATH)
if [[ "$mode" != baseline ]]; then
    lazy_load=0
    [[ "$mode" == lazy ]] && lazy_load=1
    tool_env+=(NO_EAGER_LOAD="$lazy_load" LD_PRELOAD="$stage/m2d_l1.so")
    checkpoint=(--l1-inventory 1 --l1-reference "$run/inventory.tsv" --l1-image 0)
fi
timeout --kill-after=5s 60s env "${tool_env[@]}" \
    CUDA_VISIBLE_DEVICES="$gpu_uuid" M2D_L1_GPU0_UUID="$gpu_uuid" \
    "$stage/gpu_m2d_g14_l1" \
    --engine "$engine" --sample-csv "$run/one_image.csv" --sample-index 0 \
    --device 0 --output-prefix "$run/check" \
    --class-count 1000 --preprocess canonical --resize-scale 235 --interp bicubic \
    --mean 0.485,0.456,0.406 --std 0.229,0.224,0.225 \
    "${checkpoint[@]}" \
    > "$run/runner.log" 2>&1 || {
        cat "$run/runner.log" >&2
        exit 1
    }
rg '^M2D_L1_' "$run/runner.log"
