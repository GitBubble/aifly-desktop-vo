#!/bin/bash
# download_models.sh: Download pre-converted Hi3403/SS928V100 SVP_NNN (.om)
# models and auxiliary weights for FastSpeech2 and MiniCPM-V 0.5B from the
# HiSilicon Developer Portal Mirror (HuggingFace shadow-cann repositories).
#
# Usage:
#   ./download_models.sh              # download both FastSpeech2 and MiniCPM-V 0.5B
#   ./download_models.sh fastspeech2  # download FastSpeech2 only (~45 MB)
#   ./download_models.sh minicpm      # download MiniCPM-V 0.5B only (~1.24 GB)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET="${1:-all}"

HF_BASE="${HF_ENDPOINT:-https://huggingface.co}"
FS2_DIR="$SCRIPT_DIR/fastspeech2"
MCPM_DIR="$SCRIPT_DIR/minicpm_v_0_5b"

fetch() {
    local url="$1"
    local dst="$2"
    mkdir -p "$(dirname "$dst")"
    echo "[download] $dst"
    echo "           <- $url"
    curl -fL --retry 5 --retry-delay 2 -C - -o "$dst" "$url"
    ls -lh "$dst"
}

verify_pico_om() {
    local om="$1"
    local magic
    magic="$(head -c 4 "$om" 2>/dev/null || true)"
    if [ "$magic" != "PICO" ]; then
        echo "[download] WARNING: $om magic is '$magic' (expected 'PICO' for SS928V100 SVP_NNN)" >&2
        return 1
    fi
    echo "[download] verified SVP_NNN PICO magic: $om"
}

download_fastspeech2() {
    echo "=== Downloading FastSpeech2 (SS928V100 SVP_NNN) ==="
    fetch "${HF_BASE}/shadow-cann/hispark-modelzoo-fastspeech2/resolve/main/fastspeech_hifigan_en.om" \
          "$FS2_DIR/model/fastspeech_hifigan_en.om"
    verify_pico_om "$FS2_DIR/model/fastspeech_hifigan_en.om"

    fetch "https://raw.githubusercontent.com/ming024/FastSpeech2/master/lexicon/librispeech-lexicon.txt" \
          "$FS2_DIR/data/lexicon/librispeech-lexicon.txt"
}

download_minicpm() {
    echo "=== Downloading MiniCPM-V 0.5B (SS928V100 SVP_NNN) ==="
    local repo="${HF_BASE}/shadow-cann/minicpm-v-0.5B/resolve/main"
    for f in vision.om resample.om prefill_decode.om decode.om; do
        fetch "${repo}/${f}" "$MCPM_DIR/model/${f}"
        verify_pico_om "$MCPM_DIR/model/${f}"
    done
    for f in token_emb.bin rotary_position_emb0.bin rotary_position_emb1.bin tokenizer.json; do
        fetch "${repo}/${f}" "$MCPM_DIR/data/${f}"
    done
}

case "$TARGET" in
    all)
        download_fastspeech2
        download_minicpm
        ;;
    fastspeech2)
        download_fastspeech2
        ;;
    minicpm)
        download_minicpm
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

echo "[download] complete!"
