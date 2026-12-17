#!/usr/bin/env bash
set -euo pipefail

project=$(cd -- "$(dirname -- "$0")/../.." && pwd)
if [[ -n "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)" ]]; then
    printf 'GPU 0 already has a CUDA process\n' >&2
    exit 1
fi
uuid=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
output="$project/artifacts/g14_l1/checkpoints"
mkdir -p "$output"
run=$(mktemp -d "$output/native_timing.XXXXXXXX")
printf 'GPU 0 native TensorRT profile output %s\n' "$run"
head -n 2 /data1/luojx/datasets/imagenet1k/splits/g7_eval_10000_perclass10.csv \
    > "$run/samples.csv"

nsys=/usr/local/cuda-12.4/bin/nsys
timeout --kill-after=5s 60s env -u LD_PRELOAD -u CUDA_INJECTION64_PATH \
    CUDA_VISIBLE_DEVICES="$uuid" "$nsys" profile --trace=cuda --sample=none --cpuctxsw=none \
    --output "$run/resnet50" "$project/artifacts/g14_l1/staging/gpu_m2d_g14_l1" \
    --engine /data1/luojx/g7_models/resnet50/clean.engine --sample-csv "$run/samples.csv" \
    --device 0 --output-prefix "$run/clean" --sample-index 0 --class-count 1000 \
    --preprocess canonical --resize-scale 235 --interp bicubic \
    --mean 0.485,0.456,0.406 --std 0.229,0.224,0.225 --l1-inventory 0 \
    --l1-clean-repeats 9 2>&1 \
    | tee "$run/profile.log"
"$nsys" export --type sqlite --output "$run/resnet50.sqlite" "$run/resnet50.nsys-rep"
python3 -B "$project/tools/g14_l1/analyze_native_timing.py" "$run/resnet50.sqlite" \
    "$run/timing.json"
