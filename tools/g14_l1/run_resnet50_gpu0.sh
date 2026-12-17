#!/usr/bin/env bash
set -euo pipefail
project=$(cd -- "$(dirname -- "$0")/../.." && pwd)
cd "$project"

dry=0
case "$#" in
    0) ;;
    1) [[ "$1" == --dry-run ]] || { printf 'Usage: %s [--dry-run]\n' "$0" >&2; exit 2; }; dry=1 ;;
    *) printf 'Usage: %s [--dry-run]\n' "$0" >&2; exit 2 ;;
esac
result="$project/artifacts/g14_l1/formal_resnet50"
contract="$project/artifacts/g14_l1/checkpoints/pte_contract_$(uname -r).json"
runner="$project/artifacts/g14_l1/staging/gpu_m2d_g14_l1"
readiness="$project/artifacts/g14_l1/checkpoints/sparse_batch_verified.json"
if [[ "$dry" == 0 ]]; then
    python3 -B "$project/tools/g14_l1/verify_readiness.py" "$readiness"
    [[ -f "$contract" && -x "$runner" ]] || { printf 'Missing current G2 contract or staged runner\n' >&2; exit 1; }
    mkdir -p "$result"
    exec 9>"$result/.run.lock"
    flock -n 9 || { printf 'A G14 ResNet-50 driver is already running\n' >&2; exit 1; }
fi

for level in L3 L4 L5 L6 L7 L8 L9; do
    level_dir="$result/$level"
    cmd=(sudo -n "$project/scripts/run_g2_observer_probe.sh"
        --api g5campaign --device 0 --g14-l1-campaign --runner "$runner"
        --workload g7v2_imagenet1k_resnet50 --engine /data1/luojx/g7_models/resnet50/clean.engine
        --sample-csv /data1/luojx/datasets/imagenet1k/splits/g7_eval_10000_perclass10.csv
        --class-count 1000 --preprocess canonical --resize-scale 235 --interp bicubic
        --mean 0.485,0.456,0.406 --std 0.229,0.224,0.225
        --image-cache-dir "$project/artifacts/g8/image_cache"
        --table "$project/artifacts/g3/table_v4" --contract "$contract"
        --level "$level" --trials 100 --seed 7
        --cache-faults --cache-rho 10 --require-idle-gpu --compact-crashed-cache-work
        --timeout-seconds 43200 --output-root "$level_dir")
    if [[ "$dry" == 1 ]]; then
        printf '%q ' "${cmd[@]}"
        printf '\n'
        continue
    fi
    mkdir -p "$level_dir"
    shopt -s nullglob
    previous=("$level_dir"/run_"$level"_gpu0_*)
    if ((${#previous[@]} > 0)); then
        if ((${#previous[@]} == 1)) &&
            python3 -B "$project/tools/g14_l1/verify_readiness.py" --completed-level \
                "$level" "${previous[0]}/summary.json"; then
            printf 'Already verified %s\n' "$level"
            continue
        fi
        printf 'Inspect the existing attempt in %s before retrying\n' "$level_dir" >&2
        exit 1
    fi
    printf 'Starting historical ResNet-50 level %s on GPU 0\n' "$level"
    "${cmd[@]}" 2>&1 | tee "$level_dir/controller.log"
    completed=("$level_dir"/run_"$level"_gpu0_*/summary.json)
    if ((${#completed[@]} != 1)); then
        printf 'Expected one completed summary for %s\n' "$level" >&2
        exit 1
    fi
    python3 -B "$project/tools/g14_l1/verify_readiness.py" --completed-level \
        "$level" "${completed[0]}"
done
