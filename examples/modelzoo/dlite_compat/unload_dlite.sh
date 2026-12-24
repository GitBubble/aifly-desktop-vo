#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Safely unload Hi3403V100 DLite (NNN) Linux 6.6.86 compatibility kernel modules
# in reverse dependency order without touching ot_svp_npu or desktop VO.

set -euo pipefail

MODS=(ot_npu_tsfw ot_npu_dfx ot_npu_aicpu ot_npu_device ot_npu_66_compat)

if [[ "$(id -u)" -ne 0 ]]; then
    echo "[ERROR] Run as root (sudo $0)" >&2
    exit 1
fi

for m in "${MODS[@]}"; do
    if lsmod | awk '{print $1}' | grep -qx "$m"; then
        echo "[UNLOAD] rmmod $m"
        rmmod "$m"
    else
        echo "[SKIP] $m not loaded"
    fi
done

echo "[OK] DLite (NNN) kernel modules unloaded cleanly."
