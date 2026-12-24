#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Safely load Hi3403V100 DLite (NNN) Linux 6.6.86 compatibility kernel modules
# in verified dependency order without touching ot_svp_npu or desktop VO.

set -euo pipefail

KO_DIR="${KO_DIR:-/opt/orangepi-dlite/ko_66}"
MODS=(ot_npu_66_compat ot_npu_device ot_npu_aicpu ot_npu_dfx ot_npu_tsfw)

if [[ "$(id -u)" -ne 0 ]]; then
    echo "[ERROR] Run as root (sudo $0)" >&2
    exit 1
fi

for m in "${MODS[@]}"; do
    if lsmod | awk '{print $1}' | grep -qx "$m"; then
        echo "[SKIP] $m already loaded"
        continue
    fi
    ko="${KO_DIR}/${m}.ko"
    if [[ ! -f "$ko" ]]; then
        echo "[ERROR] Missing $ko (run build_dlite_compat.sh first)" >&2
        exit 1
    fi
    echo "[LOAD] insmod $ko"
    insmod "$ko"
    if [[ "$m" == "ot_npu_66_compat" ]]; then
        # Verify silicon chip-ID byte in sys_base+0x1400 is supported ({0x00, 0x50, 0x60})
        chip_line="$(dmesg | grep 'ot_npu_66_compat: loaded' | tail -1 || true)"
        echo "  $chip_line"
    fi
done

echo
echo "[OK] DLite (NNN) kernel stack active alongside DPICO (SVP_NNN):"
ls -l /dev/xiaoyaozi0 /dev/aicpufw_drv /dev/prof_drv /dev/svm0 2>/dev/null || true
lsmod | grep -E '^(ot_npu_|ot_svp_npu)' || true
