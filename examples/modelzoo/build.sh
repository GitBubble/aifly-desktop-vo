#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
JOBS="${JOBS:-$(nproc)}"

cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release

if [ "$#" -gt 0 ]; then
    cmake --build "${BUILD_DIR}" --target "$@" -j"${JOBS}"
else
    cmake --build "${BUILD_DIR}" -j"${JOBS}"
fi

echo
echo "[OK] Built Hi3403 SVP_NNN ModelZoo binaries:"
find "${SCRIPT_DIR}/samples" -path "*/out/main" -o -path "*/out/perf_test" | sort | while read -r bin; do
    rel="${bin#${SCRIPT_DIR}/samples/}"
    if ldd "$bin" 2>/dev/null | grep -q "libot_vo"; then
        echo "  [WARN: links libot_vo!] $rel"
    else
        printf "  [OK] %s (%s)\n" "$rel" "$(du -h "$bin" | awk '{print $1}')"
    fi
done
