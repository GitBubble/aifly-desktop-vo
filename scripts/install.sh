#!/bin/bash
# SPDX-License-Identifier: MIT
# install.sh: Build (if needed), install, and integrate aifly-desktop-vo on
# Orange Pi Ai Fly (Hi3403 / SS928V100).
#
# Usage:
#   sudo ./scripts/install.sh            # build + install + integrate boot scripts
#   sudo ./scripts/install.sh --apply    # same, plus live-switch to decoupled mode now
#   sudo ./scripts/install.sh --prebuilt # skip gcc build and use ./build/ binaries if present

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

APPLY_NOW=0
USE_PREBUILT=0

while [ $# -gt 0 ]; do
    case "$1" in
        --apply) APPLY_NOW=1 ;;
        --prebuilt) USE_PREBUILT=1 ;;
        -h|--help)
            echo "Usage: sudo $0 [--apply] [--prebuilt]"
            exit 0
            ;;
        *)
            echo "[install] Unknown option: $1" >&2
            exit 2
            ;;
    esac
    shift
done

if [ "$(id -u)" != "0" ]; then
    echo "[install] must run as root (try: sudo $0 $*)" >&2
    exit 1
fi

if [ "$USE_PREBUILT" = "0" ] || [ ! -x "$ROOT_DIR/build/aifly-desktop-vo" ] || [ ! -f "$ROOT_DIR/build/libaifly_vo_guard.so" ]; then
    echo "[install] building binaries from source..."
    make -C "$ROOT_DIR" all
else
    echo "[install] using prebuilt binaries in $ROOT_DIR/build/"
fi

echo "[install] installing binaries and scripts to /usr/local..."
install -m 0755 "$ROOT_DIR/build/aifly-desktop-vo" /usr/local/bin/aifly-desktop-vo
install -m 0755 "$ROOT_DIR/build/libaifly_vo_guard.so" /usr/local/lib/libaifly_vo_guard.so
install -m 0755 "$ROOT_DIR/scripts/aifly-npu-run" /usr/local/bin/aifly-npu-run
install -m 0755 "$ROOT_DIR/scripts/aifly-desktop-switch" /usr/local/bin/aifly-desktop-switch

echo "[install] installing systemd unit and default config..."
install -m 0644 "$ROOT_DIR/systemd/aifly-desktop-vo.service" /etc/systemd/system/aifly-desktop-vo.service
if [ ! -f /etc/default/aifly-desktop ]; then
    install -m 0644 "$ROOT_DIR/systemd/aifly-desktop.default" /etc/default/aifly-desktop
fi
systemctl daemon-reload

HW_OPT="/usr/lib/orangepi/orangepi-hardware-optimization"
if [ -f "$HW_OPT" ]; then
    if [ ! -f "${HW_OPT}.orig_gfbg_backup" ]; then
        cp -a "$HW_OPT" "${HW_OPT}.orig_gfbg_backup"
        echo "[install] backed up $HW_OPT -> ${HW_OPT}.orig_gfbg_backup"
    fi
    if ! grep -q 'AIFLY_DESKTOP_MODE' "$HW_OPT"; then
        python3 - "$HW_OPT" <<'PYEOF'
import sys

path = sys.argv[1]
with open(path, "r", encoding="utf-8") as f:
    text = f.read()

needle = "GFBG_QUICK_EXIT=1 GFBG_CAMERA=1 GFBG_CAMERA_SNS=sc4336 sample_gfbg 0 0 0 >/dev/null 2>&1 &"
idx = text.find(needle)
if idx < 0:
    print(f"[install] WARNING: expected sample_gfbg launch line not found in {path}; skipping auto-patch", file=sys.stderr)
    sys.exit(0)

line_start = text.rfind("\n", 0, idx) + 1
indent = text[line_start:idx]
line_end = text.find("\n", idx)
if line_end < 0:
    line_end = len(text)

replacement = (
    f"{indent}AIFLY_DESKTOP_MODE=decoupled\n"
    f"{indent}[[ -r /etc/default/aifly-desktop ]] && source /etc/default/aifly-desktop\n"
    f'{indent}if [[ ${{AIFLY_DESKTOP_MODE}} == "decoupled" && -x /usr/local/bin/aifly-desktop-vo ]]; then\n'
    f"{indent}\t# Decoupled pure-kernel VO/HDMI/GFBG daemon (desktop + NPU coexist).\n"
    f"{indent}\tsystemctl start --no-block aifly-desktop-vo.service 2>/dev/null || \\\n"
    f"{indent}\t\t/usr/local/bin/aifly-desktop-vo --clear --shutdown-vo >/var/log/aifly-desktop-vo.log 2>&1 &\n"
    f"{indent}else\n"
    f"{indent}\t# Legacy mode: original sample_gfbg 0 0 0.\n"
    f"{indent}\t{needle}\n"
    f"{indent}fi"
)

new_text = text[:line_start] + replacement + text[line_end:]
with open(path, "w", encoding="utf-8") as f:
    f.write(new_text)
print(f"[install] patched {path}")
PYEOF
        bash -n "$HW_OPT"
    else
        echo "[install] $HW_OPT already integrated"
    fi
fi

MEDIA_TEST="/usr/bin/media-test"
if [ -f "$MEDIA_TEST" ]; then
    if [ ! -f "${MEDIA_TEST}.orig_gfbg_backup" ]; then
        cp -a "$MEDIA_TEST" "${MEDIA_TEST}.orig_gfbg_backup"
        echo "[install] backed up $MEDIA_TEST -> ${MEDIA_TEST}.orig_gfbg_backup"
    fi
    if ! grep -q 'WAS_AIFLY_VO' "$MEDIA_TEST"; then
        python3 - "$MEDIA_TEST" <<'PYEOF'
import sys

path = sys.argv[1]
with open(path, "r", encoding="utf-8") as f:
    text = f.read()

old_block = """WAS_GFBG=0
pgrep -x "$GFBG_BIN" >/dev/null 2>&1 && WAS_GFBG=1

RESTORED=0
restore() {
    [ "$RESTORED" = "1" ] && return 0
    RESTORED=1
    if [ "$WAS_GFBG" = "1" ]; then"""

new_block = """WAS_AIFLY_VO=0
systemctl is-active aifly-desktop-vo.service >/dev/null 2>&1 && WAS_AIFLY_VO=1
WAS_GFBG=0
pgrep -x "$GFBG_BIN" >/dev/null 2>&1 && WAS_GFBG=1

RESTORED=0
restore() {
    [ "$RESTORED" = "1" ] && return 0
    RESTORED=1
    if [ "$WAS_AIFLY_VO" = "1" ]; then
        echo "[media-test] restarting aifly-desktop-vo.service (bring VO/HDMI back)..."
        systemctl start aifly-desktop-vo.service
        sleep 1
    elif [ "$WAS_GFBG" = "1" ]; then"""

old_stop = 'if [ "$WAS_GFBG" = "1" ]; then\n    echo "[media-test] stopping sample_gfbg'
new_stop = """if [ "$WAS_AIFLY_VO" = "1" ]; then
    echo "[media-test] stopping aifly-desktop-vo.service (exclusive VO mode; for concurrent NPU use aifly-npu-run)..."
    systemctl stop aifly-desktop-vo.service
    sleep 1
elif [ "$WAS_GFBG" = "1" ]; then
    echo "[media-test] stopping sample_gfbg"""

old_run = 'echo "[media-test] running: $*"\n"$@"'
new_run = 'echo "[media-test] running: $*"\nAIFLY_ALLOW_USER_VO=1 "$@"'

if old_block in text and old_stop in text and old_run in text:
    text = text.replace(old_block, new_block, 1).replace(old_stop, new_stop, 1).replace(old_run, new_run, 1)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"[install] patched {path}")
else:
    print(f"[install] WARNING: unexpected structure in {path}; skipping auto-patch", file=sys.stderr)
PYEOF
        bash -n "$MEDIA_TEST"
    else
        echo "[install] $MEDIA_TEST already integrated"
    fi
fi

if [ "$APPLY_NOW" = "1" ]; then
    echo "[install] applying decoupled mode live..."
    /usr/local/bin/aifly-desktop-switch decoupled --force
else
    echo ""
    echo "[install] Installation complete!"
    echo "  Switch to decoupled mode (live): sudo aifly-desktop-switch decoupled"
    echo "  Switch back to legacy mode     : sudo aifly-desktop-switch legacy"
    echo "  Toggle between modes           : sudo aifly-desktop-switch toggle"
    echo "  Check status                   : aifly-desktop-switch status"
fi
