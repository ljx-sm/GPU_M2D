#!/usr/bin/env bash
# Fixed Host DRAM/PFN entry; invoked through the approved research dispatcher.
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ "$(id -u)" != 0 || -z "${SUDO_UID:-}" || "${SUDO_UID}" == 0 ]]; then
    echo "Run the fixed research entry through sudo from the experiment account." >&2
    exit 77
fi
exec /usr/bin/python3 -B "${project_root}/tools/g10_host_gpu/root_host_dram.py" "$@"
