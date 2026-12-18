#!/bin/bash
# build.sh: Build HiSpark ModelZoo FastSpeech2 and MiniCPM-V 0.5B examples
# natively on Orange Pi Ai Fly (Hi3403 / SS928V100, Linux 6.6.86 community SDK).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="$SCRIPT_DIR/build"

mkdir -p "$BUILD_DIR"
cmake -S "$SCRIPT_DIR" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release
cmake --build "$BUILD_DIR" -j"$(nproc)"

echo "[modelzoo-build] Built executables:"
ls -lh "$SCRIPT_DIR/fastspeech2/out/main" "$SCRIPT_DIR/minicpm_v_0_5b/out/main"
