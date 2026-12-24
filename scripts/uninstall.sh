#!/bin/bash
# SPDX-License-Identifier: MIT
# uninstall.sh: Cleanly remove aifly-desktop-vo and restore original Orange Pi
# Ai Fly boot scripts from backup.

set -euo pipefail

if [ "$(id -u)" != "0" ]; then
    echo "[uninstall] must run as root (try: sudo $0)" >&2
    exit 1
fi

if [ -x /usr/local/bin/aifly-desktop-switch ]; then
    echo "[uninstall] switching back to legacy sample_gfbg mode before uninstall..."
    /usr/local/bin/aifly-desktop-switch legacy || true
fi

systemctl stop aifly-desktop-vo.service 2>/dev/null || true
rm -f /etc/systemd/system/aifly-desktop-vo.service
rm -f /etc/default/aifly-desktop
rm -f /usr/local/bin/aifly-desktop-vo \
      /usr/local/bin/aifly-npu-run \
      /usr/local/bin/aifly-desktop-switch \
      /usr/local/lib/libaifly_vo_guard.so
systemctl daemon-reload

for target in /usr/lib/orangepi/orangepi-hardware-optimization /usr/bin/media-test; do
    if [ -f "${target}.orig_gfbg_backup" ]; then
        cp -a "${target}.orig_gfbg_backup" "$target"
        echo "[uninstall] restored $target from ${target}.orig_gfbg_backup"
    fi
done

echo "[uninstall] done."
