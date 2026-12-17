#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 4 ]]; then
    echo 'Usage: check_shared_fixture_gpu0.sh FIXTURE LIBRARY REPLAY NEW_OUTPUT' >&2
    exit 2
fi
binary=$1
library=$2
replay=$3
out=$4
cuda=/usr/local/cuda-12.4/bin
gpu_uuid=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
[[ -z $(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader) ]]
mkdir -- "$out"
env -u CUDA_INJECTION64_PATH -u LD_PRELOAD CUDA_VISIBLE_DEVICES="$gpu_uuid" \
    "$binary" flip > "$out/xor.log" 2>&1
env -u CUDA_INJECTION64_PATH CUDA_VISIBLE_DEVICES="$gpu_uuid" M2D_L1_GPU0_UUID="$gpu_uuid" \
    M2D_L1_SHARED_MEASURE=1 NO_EAGER_LOAD=1 PATH="$cuda:$PATH" LD_PRELOAD="$library" \
    "$binary" trace "$out/trace.bin" > "$out/trace.log" 2>&1
printf '2\t32\t512\t8192\n' > "$out/launch.tsv"
"$replay" "$out/launch.tsv" < "$out/trace.bin" > "$out/replay.tsv"
python3 -B - "$out" <<'PY'
from pathlib import Path
import sys

root = Path(sys.argv[1])
assert "SHARED_XOR_CTA_AND_OVERWRITE_VERIFIED" in (root / "xor.log").read_text()
assert "SHARED_TRACE_NEUTRAL" in (root / "trace.log").read_text()
launch, records, span, issue, confirmed, visible, allocated, reads, missing, writes, async_writes, peak, inferred = (
    map(int, (root / "replay.tsv").read_text().split())
)
assert launch == 1 and records == 386, records
assert reads == 768 and missing == 0, (reads, missing)
assert writes == 1280 and async_writes == 1024, (writes, async_writes)
assert span and 0 < visible <= confirmed <= issue <= allocated
assert peak in (512, 1024) and inferred == 0, (peak, inferred)
print("GPU 0 shared-memory trace, output neutrality, and single-bit XOR verified")
PY
