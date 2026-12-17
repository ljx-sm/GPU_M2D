#!/usr/bin/env bash
set -euo pipefail
sdk=${1:?supply the extracted NVBit 1.7.6 SDK directory}
out=${2:?supply a fresh output directory}
nvcc=${NVCC:-/usr/local/cuda-12.4/bin/nvcc}
src=$(cd -- "$(dirname -- "$0")" && pwd)
mkdir -p -- "$out"
flags=(-std=c++17 -arch=sm_89 -I"$sdk/core" -Xcompiler=-fPIC -D_FORCE_INLINES)
"$nvcc" "${flags[@]}" -dc -Xptxas=-cloning=no "$src/tool.cu" -o "$out/tool.o"
"$nvcc" "${flags[@]}" -c -Xptxas=-astoolspatch --keep-device-functions "$src/device.cu" -o "$out/device.o"
"$nvcc" -arch=sm_89 -shared "$out/tool.o" "$out/device.o" "$sdk/core/libnvbit.a" \
    -L"$(dirname -- "$nvcc")/../lib64/stubs" -lcuda -lcudart_static -o "$out/m2d_l1.so"
