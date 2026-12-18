#!/bin/bash
# run_examples.sh: Run FastSpeech2 (TTS) and/or MiniCPM-V 0.5B (VLM) examples
# directly alongside the live decoupled desktop (NO LD_PRELOAD, NO lightdm stop).
#
# Usage:
#   ./run_examples.sh fastspeech2
#   ./run_examples.sh minicpm
#   ./run_examples.sh all

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET="${1:-all}"

run_fastspeech2() {
    local dir="$SCRIPT_DIR/fastspeech2"
    if [ ! -x "$dir/out/main" ]; then
        echo "[run] FastSpeech2 binary not built yet; running build.sh..."
        "$SCRIPT_DIR/build.sh"
    fi
    if [ ! -f "$dir/model/fastspeech_hifigan_en.om" ] || [ ! -f "$dir/data/lexicon/librispeech-lexicon.txt" ]; then
        echo "[run] FastSpeech2 model/lexicon missing; running download_models.sh fastspeech2..."
        "$SCRIPT_DIR/download_models.sh" fastspeech2
    fi
    echo "=== Running FastSpeech2 TTS on NPU (desktop remains live) ==="
    mkdir -p "$dir/out/result/wav" "$dir/out/result/bin" "$dir/data/preprocess/bin"
    (
        cd "$dir/out"
        ./main --acl ../src/acl.json --model ../model/fastspeech_hifigan_en.om --input ../data/file_list.json
    )
    echo "=== FastSpeech2 generated WAV files ==="
    ls -lh "$dir/out/result/wav/"
}

run_minicpm() {
    local dir="$SCRIPT_DIR/minicpm_v_0_5b"
    if [ ! -x "$dir/out/main" ]; then
        echo "[run] MiniCPM-V 0.5B binary not built yet; running build.sh..."
        "$SCRIPT_DIR/build.sh"
    fi
    if [ ! -f "$dir/model/vision.om" ] || [ ! -f "$dir/data/token_emb.bin" ]; then
        echo "[run] MiniCPM-V 0.5B models missing; running download_models.sh minicpm..."
        "$SCRIPT_DIR/download_models.sh" minicpm
    fi
    echo "=== Running MiniCPM-V 0.5B VLM on NPU (desktop remains live) ==="
    mkdir -p "$dir/out/result/txt"
    (
        cd "$dir/out"
        ./main --acl ../src/acl.json --input ../data/file_list.json
    )
    echo "=== MiniCPM-V 0.5B output logs ==="
    ls -lh "$dir/out/result/txt/"
}

case "$TARGET" in
    all)
        run_fastspeech2
        run_minicpm
        ;;
    fastspeech2)
        run_fastspeech2
        ;;
    minicpm)
        run_minicpm
        ;;
    -h|--help)
        echo "Usage: $0 [all|fastspeech2|minicpm]"
        exit 0
        ;;
    *)
        echo "Unknown target: $TARGET (expected: all|fastspeech2|minicpm)" >&2
        exit 2
        ;;
esac
