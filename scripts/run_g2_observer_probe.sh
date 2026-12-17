#!/usr/bin/env bash
# GPU_M2D G2 observer probes across the visible GPUs.
#
# Designed to be whitelisted for passwordless sudo (visudo) and to run
# as root only for the kprobe attachment:
#   - the CUDA harness / TensorRT runner child is dropped back to the
#     invoking user by the orchestrator, and no other GPU process is
#     touched;
#   - nothing is compiled as root: build the harnesses as the normal user
#     first (`make -C tools/g2_observer all check` and the G1.5 runner via
#     scripts/run_g1_5_validation.sh or cmake);
#   - all run artifacts are chowned back to the invoking user.
#
# Usage:
#   sudo scripts/run_g2_observer_probe.sh --api device   # cudaMalloc scratch
#   sudo scripts/run_g2_observer_probe.sh --api vmm      # CUDA VMM scratch
#   sudo scripts/run_g2_observer_probe.sh --api alias    # VMM alias double-mapping
#   sudo scripts/run_g2_observer_probe.sh --api tensorrt # full G1.5 workload
#   sudo scripts/run_g2_observer_probe.sh --api g3pool --device N  # G3 timing pool
#   sudo scripts/run_g2_observer_probe.sh --api g4t2 [--device N]   # G4-T2 gated
#                       # dual-addressing XOR runs; without --device it loops
#                       # over all GPUs SEQUENTIALLY (one eBPF observer at a
#                       # time). No idle-GPU requirement (post-timing policy);
#                       # co-tenant state is recorded, never a refusal.
#   sudo scripts/run_g2_observer_probe.sh --api g5campaign --level L3 \
#                       [--device N] [--trials N] [--seed N]   # G5 fault-
#                       # injection campaign of one frozen BER level; same
#                       # gated skeleton and sequential-device policy as g4t2.
#                       # One campaign per invocation (one level).
#                       # --bootstrap instead of --level: measure-only run
#                       # (observer + per-run snapshot + record this
#                       # engine's resident-byte total R into bootstrap.json,
#                       # then stop -- no trials, no flips).
#                       # Restart protocol: if the runner PROCESS dies on a
#                       # trial with a KNOWN fatal CUDA signature (flip in
#                       # TRT ctx-phase control state; 'illegal memory
#                       # access' or 'operation not supported on
#                       # global/shared address space' so far), that trial
#                       # is counted PROCESS_FATAL and the campaign
#                       # relaunches fresh gated segments for the remaining
#                       # trial slots;
#                       # every other death fails the level closed.
#
# Common options:
#   [--size-mib N] [--hold-seconds N]
# TensorRT-only options:
#   [--runner PATH]   prebuilt gpu_m2d_resnet50_int8_g1_5 binary
#                     (default: <project>/build-g1.5/gpu_m2d_resnet50_int8_g1_5)
# G3-pool-only options (timing needs an idle GPU, so the device is explicit
# instead of looping over all GPUs):
#   [--device N] [--chunks N] [--chunk-mib N] [--iters N] [--modifier 0-5]
#   [--cross-page N] [--work-mode sanity|bit-scan|pair-scan|census|table-build]
#   [--in-page-bases N] [--pairs-per-bit N]
#   [--page-samples N] [--anchor-samples N]
#   census-only: [--reprobe-csv PATH]... [--row-pilot-from DIR]
#                [--row-pilot-pages N] [--census-stride N] [--repeat-pages N]
#   table-build-only: [--seed-table DIR] [--bank-map-from DIR]
#                     [--bank-map-pages N]
# G4-T2-only options:
#   [--table DIR]       G3 EMT table (default: artifacts/g3/table_v4)
#   [--binding-bit N] [--internal-bit N]   fixed target-bit policy constants
#   [--sample-index N]
#   [--timeout-seconds N]
# G5-campaign-only options:
#   --level L1|...      frozen BER level (required unless --bootstrap)
#   [--trials N]        trials of the campaign (default 100)
#   [--seed N]          campaign RNG seed (default 7)
#   [--workload NAME]   fault-model workload (g5_resisc45_resnet50 |
#                       g7_imagenet1k_resnet50 | g7v2_imagenet1k_resnet50 |
#                       g7v2_imagenet1k_{mobilenetv3_large_100,
#                       efficientnet_b0, vit_base_patch16_224,
#                       deit_small_patch16_224, swin_tiny_patch4_window7_224}
#                       -- the v2 head-quantized engines; run --bootstrap
#                       first, then freeze the level table with
#                       tools/g7_prep/freeze_g7v2_levels.py (resnet50;
#                       L6-L9 appended by extend_g7v2_levels.py) or
#                       tools/g7_prep/freeze_g7v2_workload.py (five-model
#                       extension, seven-level ladder 1e-7 .. 1e-5);
#                       mobilenetv3's frozen R is its EXCLUSION-scoped
#                       injection surface -- fault_model.surface_rows_for)
#   [--bootstrap]       measure-only R run; no --level (see above)
#   [--cache-faults]    G8 L2 cache faults with the FROZEN model (G8-T3):
#                       BER_cache = rho x the level's DRAM BER, rho = 1
#   [--cache-rho R]     with --cache-faults: frozen rho choice (1, 10, 300, 5000)
#   [--require-idle-gpu] G8-T4 idle rule: wait for an idle GPU before every
#                       segment; fail closed if the residency pass was not idle
#   [--no-dram-faults]  G8 SRAM-only: the level's cache faults, no DRAM faults
#                       (with --cache-faults or --cache-ber)
#   [--cache-ber X]     G8 L2 cache faults on top of the level's DRAM faults:
#                       in-process residency pass + map self-checks before
#                       the gate, n_cache = round(X * R_eff_bits) cache SBUs
#                       per trial applied/removed per image (unfrozen value
#                       until G8-T3; recorded in summary.json)
#   G7 runner passthrough (unset flags keep the G5 defaults byte-identical):
#   [--engine PATH] [--sample-csv PATH] [--output-root DIR]
#   [--class-count N] [--preprocess legacy|canonical] [--resize-scale N]
#   [--interp bicubic|bilinear] [--mean R,G,B] [--std R,G,B]
#   [--prelude-seconds N]   host-preprocessing budget (G7 10K needs more)
#   [--plugin-lib PATH]     G9: TensorRT plugin library for the runner
#                           (with --runner build-g9/gpu_m2d_resnet50_int8_g1_5)
#   [--image-cache-dir DIR] host preprocessed-image cache (default
#                           <output-root>/../image_cache; the first run
#                           populates it, restart segments reload it in
#                           seconds -- key-checked, safe fallback)
#   (also honors --table / --sample-index / --timeout-seconds above)
#
# The tensorrt mode also regenerates artifacts/g2/gpu_va_pa_map.csv from the
# newest passing run of each GPU; mappings are never reused across runs.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="$(cd "${HERE}/.." && pwd)"
OBSERVER="${PROJECT}/tools/g2_observer"
OUTPUT_ROOT="${PROJECT}/artifacts/g2/observer"

# G10 fixed Host/PFN bridge; validate frozen inputs before the inject-only program.
if [[ "${1:-}" == "--api" && "${2:-}" == "g10hostdram" ]]; then
    shift 2
    exec /bin/bash "${PROJECT}/scripts/run_g10_host_dram.sh" "$@"
fi

API="device"
RUNNER="${PROJECT}/build-g1.5/gpu_m2d_resnet50_int8_g1_5"
EXTRA_ARGS=()
G3_DEVICE=""
CUSTOM_OUTPUT_ROOT=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --api) API="$2"; shift 2 ;;
        --size-mib|--hold-seconds) EXTRA_ARGS+=("$1" "$2"); shift 2 ;;
        --chunks|--chunk-mib|--iters|--modifier|--cross-page|\
        --work-mode|--in-page-bases|--pairs-per-bit|\
        --page-samples|--anchor-samples|--timeout-seconds|--engine-init-timeout-seconds|\
        --row-pilot-pages|--census-stride|--repeat-pages) \
            EXTRA_ARGS+=("$1" "$2"); shift 2 ;;
        --reprobe-csv|--row-pilot-from) EXTRA_ARGS+=("$1" "$2"); shift 2 ;;
        --seed-table|--bank-map-from|--bank-map-pages|--pairs-csv|\
        --rep-uniform|--rep-seed) \
            EXTRA_ARGS+=("$1" "$2"); shift 2 ;;
        --table|--binding-bit|--internal-bit|--sample-index|\
        --level|--trials|--seed|--cache-ber|--cache-rho) \
            EXTRA_ARGS+=("$1" "$2"); shift 2 ;;
        --engine|--sample-csv|--workload|--class-count|\
        --preprocess|--resize-scale|--interp|--mean|--std|\
        --prelude-seconds|--image-cache-dir|--plugin-lib|--resume-run|--g14-l1-checkpoint|--contract) \
            EXTRA_ARGS+=("$1" "$2"); shift 2 ;;
        --output-root) CUSTOM_OUTPUT_ROOT="$2"; EXTRA_ARGS+=("$1" "$2"); shift 2 ;;
        --bootstrap|--cache-faults|--no-dram-faults|--require-idle-gpu|--ecc-sbu-correct|--compact-crashed-cache-work|--g14-l1-campaign) EXTRA_ARGS+=("$1"); shift 1 ;;
        --device) G3_DEVICE="$2"; shift 2 ;;
        --runner) RUNNER="$2"; shift 2 ;;
        *) echo "unknown option: $1" >&2; exit 1 ;;
    esac
done
case "${API}" in
    device|vmm|alias|tensorrt|g3pool|g4t2|g5campaign) ;;
    *) echo "--api must be device, vmm, alias, tensorrt, g3pool, g4t2, or g5campaign" >&2; exit 1 ;;
esac
if [[ "${API}" == "g3pool" && -z "${G3_DEVICE}" ]]; then
    echo "--api g3pool requires --device N (the timing pool needs one idle GPU" \
         "and never loops over all GPUs)" >&2
    exit 1
fi

if [[ "$(id -un)" != "root" ]]; then
    echo "run through sudo; the CUDA child is dropped back to the invoking user" >&2
    exit 1
fi
INVOKING_UID="${SUDO_UID:-$(id -u)}"
INVOKING_GID="${SUDO_GID:-$(id -g)}"

if [[ "${API}" == "g3pool" ]]; then
    G3_HARNESS="${PROJECT}/tools/g3_probe/g3_pool_harness"
    if [[ ! -x "${G3_HARNESS}" ]]; then
        echo "G3 pool harness missing; build it as the normal user first:" \
             "make -C tools/g3_probe all" >&2
        exit 1
    fi
elif [[ "${API}" != "tensorrt" && "${API}" != "g4t2" && "${API}" != "g5campaign" ]]; then
    HARNESS="g2_scratch_harness"
    [[ "${API}" == "alias" ]] && HARNESS="g2_alias_harness"
    if [[ ! -x "${OBSERVER}/${HARNESS}" ]]; then
        echo "harness missing; build it as the normal user first:" \
             "make -C tools/g2_observer all check" >&2
        exit 1
    fi
else
    if [[ ! -x "${RUNNER}" ]]; then
        echo "G1.5 runner missing; build it as the normal user first:" \
             "scripts/run_g1_5_validation.sh (or cmake with" \
             "-DGPU_M2D_BUILD_TENSORRT_RUNNER=ON)" >&2
        exit 1
    fi
fi

GPU_COUNT="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)"
mkdir -p "${OUTPUT_ROOT}"

FAILURES=0
if [[ "${API}" == "g3pool" ]]; then
    if ! /usr/bin/python3 "${OBSERVER}/run_g3_pool_probe.py" \
        --device "${G3_DEVICE}" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"; then
        FAILURES=$((FAILURES + 1))
    fi
else
    if [[ "${API}" == "g5campaign" ]]; then
        if [[ -z "$(grep -o '\-\-bootstrap' <<<"${EXTRA_ARGS[*]+"${EXTRA_ARGS[*]}"}")" ]] && \
           [[ -z "$(grep -o '\-\-level' <<<"${EXTRA_ARGS[*]+"${EXTRA_ARGS[*]}"}")" ]]; then
            echo "--api g5campaign requires --level (one frozen BER level per" \
                 "campaign) unless --bootstrap is given" >&2
            exit 1
        fi
    fi
    if [[ "${API}" == "g4t2" || "${API}" == "g5campaign" ]] && [[ -n "${G3_DEVICE}" ]]; then
        DEVICE_LIST="${G3_DEVICE}"
    else
        DEVICE_LIST="$(seq 0 $((GPU_COUNT - 1)))"
    fi
    for DEVICE in ${DEVICE_LIST}; do
        case "${API}" in
            device|vmm)
                if ! /usr/bin/python3 "${OBSERVER}/run_g2_scratch_probe.py" \
                    --api "${API}" --device "${DEVICE}" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"; then
                    FAILURES=$((FAILURES + 1))
                fi
                ;;
            alias)
                if ! /usr/bin/python3 "${OBSERVER}/run_g2_alias_probe.py" \
                    --device "${DEVICE}" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"; then
                    FAILURES=$((FAILURES + 1))
                fi
                ;;
            tensorrt)
                if ! /usr/bin/python3 "${OBSERVER}/run_g2_tensorrt_probe.py" \
                    --runner "${RUNNER}" --device "${DEVICE}" \
                    "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"; then
                    FAILURES=$((FAILURES + 1))
                fi
                ;;
            g4t2)
                if ! /usr/bin/python3 "${PROJECT}/tools/g4_dualaddr/run_g4_t2_injection.py" \
                    --device "${DEVICE}" --runner "${RUNNER}" \
                    "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"; then
                    FAILURES=$((FAILURES + 1))
                fi
                ;;
            g5campaign)
                if ! /usr/bin/python3 "${PROJECT}/tools/g5_faultinj/run_g5_campaign.py" \
                    --device "${DEVICE}" --runner "${RUNNER}" \
                    "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"; then
                    FAILURES=$((FAILURES + 1))
                fi
                ;;
        esac
    done
fi

if [[ "${API}" == "tensorrt" && "${FAILURES}" -eq 0 ]]; then
    /usr/bin/python3 "${OBSERVER}/aggregate_va_pa_map.py" \
        --output "${PROJECT}/artifacts/g2/gpu_va_pa_map.csv"
fi

chown -R "${INVOKING_UID}:${INVOKING_GID}" "${OUTPUT_ROOT}" \
    "${PROJECT}/artifacts/g2/gpu_va_pa_map.csv" 2>/dev/null || true
if [[ "${API}" == "g4t2" ]]; then
    chown -R "${INVOKING_UID}:${INVOKING_GID}" "${PROJECT}/artifacts/g4" \
        2>/dev/null || true
fi
if [[ "${API}" == "g5campaign" ]]; then
    chown -R "${INVOKING_UID}:${INVOKING_GID}" "${PROJECT}/artifacts/g5" \
        2>/dev/null || true
    if [[ -n "${CUSTOM_OUTPUT_ROOT}" ]]; then
        chown -R "${INVOKING_UID}:${INVOKING_GID}" "${CUSTOM_OUTPUT_ROOT}" \
            2>/dev/null || true
    fi
fi

if [[ "${FAILURES}" -gt 0 ]]; then
    echo "G2_OBSERVER_PROBE_FAILED api=${API} failed_devices=${FAILURES}" >&2
    exit 2
fi
echo "G2_OBSERVER_PROBE_PASS api=${API} devices=${GPU_COUNT}"
