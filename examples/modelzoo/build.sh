#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
JOBS="${JOBS:-$(nproc)}"
ENGINE="AUTO"
NNN_LIB_DIR="${NNN_LIB_DIR:-}"
TARGETS=()

while [[ "$#" -gt 0 ]]; do
    case "$1" in
        --engine)
            ENGINE="$2"
            shift 2
            ;;
        --nnn-lib-dir)
            NNN_LIB_DIR="$2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: ./build.sh [--engine auto|svp_nnn|nnn|all] [--nnn-lib-dir <dir>] [target ...]"
            echo "Examples:"
            echo "  ./build.sh                                    # Auto-detect (SVP_NNN + NNN if libascendcl.so found)"
            echo "  ./build.sh --engine svp_nnn                   # Build all 48 DPICO (SVP_NNN) models"
            echo "  ./build.sh --engine nnn                       # Build all 43 DLite (NNN) models"
            echo "  ./build.sh --engine all                       # Build both DPICO (48) & DLite (43) models"
            echo "  ./build.sh --engine nnn mz_resnet50_nnn       # Build a single DLite target"
            exit 0
            ;;
        *)
            TARGETS+=("$1")
            shift
            ;;
    esac
done

CMAKE_ARGS=(-S "${SCRIPT_DIR}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release "-DAIFLY_ENGINE=${ENGINE}")
if [[ -n "${NNN_LIB_DIR}" ]]; then
    CMAKE_ARGS+=("-DNNN_LIB_DIR=${NNN_LIB_DIR}")
fi

cmake "${CMAKE_ARGS[@]}"

if [[ "${#TARGETS[@]}" -gt 0 ]]; then
    cmake --build "${BUILD_DIR}" --target "${TARGETS[@]}" -j"${JOBS}"
else
    cmake --build "${BUILD_DIR}" -j"${JOBS}"
fi

echo
echo "[OK] Built Hi3403 ModelZoo binaries:"
find "${SCRIPT_DIR}/samples" \( -path "*/out/main" -o -path "*/out/perf_test" -o -path "*/out/main_nnn" -o -path "*/out/perf_test_nnn" \) | sort | while read -r bin; do
    rel="${bin#${SCRIPT_DIR}/samples/}"
    if ldd "$bin" 2>/dev/null | grep -q "libot_vo"; then
        echo "  [WARN: links libot_vo!] $rel"
    else
        printf "  [OK] %s (%s)\n" "$rel" "$(du -h "$bin" | awk '{print $1}')"
    fi
done
