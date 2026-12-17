#!/usr/bin/env bash
# Unprivileged controller. Only the fixed existing research entry uses sudo.
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${project_root}"
device=0
host_workers=8
checkpoint_only=0
formal_only=0
while (($#)); do
    case "$1" in
        --device) device="$2"; shift 2 ;;
        --host-workers) host_workers="$2"; shift 2 ;;
        --checkpoint-only) checkpoint_only=1; shift ;;
        --formal-only) formal_only=1; shift ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done
if ((checkpoint_only && formal_only)); then
    echo "--checkpoint-only and --formal-only are mutually exclusive" >&2
    exit 2
fi
export PYTHONDONTWRITEBYTECODE=1
/usr/bin/python3 -B tools/g10_host_gpu/prepare.py
if ((formal_only)); then
    # Readiness requires all twelve original t000 checkpoints and the complete
    # SRAM audit; it performs no GPU work and never resamples an existing seed.
    /usr/bin/python3 -B tools/g10_host_gpu/readiness.py
else
/usr/bin/python3 -B tools/g10_host_gpu/checkpoint_dram.py
/usr/bin/python3 -B tools/g10_host_gpu/capture.py --device "${device}"
# These are the original t000 identities, promoted into the final population
# only after the unchanged GPU verifier accepts them. No extra random samples.
/usr/bin/python3 -B tools/g10_host_gpu/run.py --device "${device}" \
    --levels 1 7 --trials 1 --host-workers 2
/usr/bin/python3 -B tools/g10_host_gpu/analyze.py --verify-evidence
/usr/bin/python3 -B tools/g10_host_gpu/readiness.py --audit-sram
if ((checkpoint_only)); then
    exit 0
fi
fi
/usr/bin/python3 -B tools/g10_host_gpu/run.py --device "${device}" \
    --host-workers "${host_workers}"
/usr/bin/python3 -B tools/g10_host_gpu/analyze.py --verify-evidence
