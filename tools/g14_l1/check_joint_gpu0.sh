#!/usr/bin/env bash
set -euo pipefail
project=$(cd -- "$(dirname -- "$0")/../.." && pwd)
mode="$1"
case "$mode" in
    baseline|zero|timed|early|batch) ;;
    *) printf 'Usage: %s baseline|zero|timed|early|batch [level]\n' "$0" >&2; exit 2 ;;
esac
if [[ -n "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)" ]]; then
    printf 'GPU 0 already has a CUDA process\n' >&2
    exit 1
fi
cd "$project"
root="$project/artifacts/g14_l1/checkpoints"
mkdir -p "$root"
contract="$root/pte_contract_$(uname -r).json"
if [[ ! -f "$contract" ]]; then
    printf 'Current kernel needs a validated G2 contract at %s\n' "$contract" >&2
    exit 1
fi
run=$(mktemp -d "$root/joint_$mode.XXXXXXXX")
printf 'GPU 0 joint checkpoint output %s\n' "$run"
head -n 33 /data1/luojx/datasets/imagenet1k/splits/g7_eval_10000_perclass10.csv \
    > "$run/samples.csv"
runner="$project/build-g1.5/gpu_m2d_resnet50_int8_g1_5"
level=L3
trials=1
l1_args=()
if [[ "$mode" != baseline ]]; then
    runner="$project/artifacts/g14_l1/staging/gpu_m2d_g14_l1"
    l1_args+=(--g14-l1-checkpoint "$mode")
fi
if [[ "$mode" == batch ]]; then
    level="$2"
    trials=2
fi
sudo -n "$project/scripts/run_g2_observer_probe.sh" \
    --api g5campaign --device 0 \
    --runner "$runner" "${l1_args[@]}" \
    --workload g7v2_imagenet1k_resnet50 \
    --engine /data1/luojx/g7_models/resnet50/clean.engine --sample-csv "$run/samples.csv" \
    --class-count 1000 --preprocess canonical --resize-scale 235 --interp bicubic \
    --mean 0.485,0.456,0.406 --std 0.229,0.224,0.225 \
    --table "$project/artifacts/g3/table_v4" --output-root "$run" \
    --contract "$contract" \
    --level "$level" --trials "$trials" --seed 7 --cache-faults --cache-rho 10 --require-idle-gpu \
    --timeout-seconds 180 --engine-init-timeout-seconds 90 2>&1 | tee "$run/controller.log"
