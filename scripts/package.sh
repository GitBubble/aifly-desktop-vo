#!/bin/bash
# package.sh: Create distributable source tarball and arm64 bundle tarball
# with SHA-256 checksums in ./dist/.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
VERSION="${1:-v1.1.0}"
DIST_DIR="$ROOT_DIR/dist"
PKG_NAME="aifly-desktop-vo-${VERSION}"

# 1. Build fresh core binaries for bundle verification
make -C "$ROOT_DIR" clean all
mkdir -p "$DIST_DIR"

# 2. Pure source + scripts + examples (excluding downloaded weights & build artifacts)
STAGE_SRC="$(mktemp -d)"
trap 'rm -rf "$STAGE_SRC"' EXIT
mkdir -p "$STAGE_SRC/$PKG_NAME"

cp -a "$ROOT_DIR/README.md" "$ROOT_DIR/LICENSE" "$ROOT_DIR/Makefile" \
      "$ROOT_DIR/src" "$ROOT_DIR/scripts" "$ROOT_DIR/systemd" \
      "$STAGE_SRC/$PKG_NAME/"

if [ -d "$ROOT_DIR/examples" ]; then
    tar -C "$ROOT_DIR" \
        --exclude='examples/modelzoo/build' \
        --exclude='examples/modelzoo/*/out' \
        --exclude='examples/modelzoo/*/model/*.om' \
        --exclude='examples/modelzoo/*/data/*.bin' \
        --exclude='examples/modelzoo/*/data/tokenizer.json' \
        --exclude='examples/modelzoo/*/data/lexicon' \
        --exclude='examples/modelzoo/*/data/preprocess' \
        -cf - examples | tar -C "$STAGE_SRC/$PKG_NAME" -xf -
fi

chmod 0755 "$STAGE_SRC/$PKG_NAME/scripts/"*
chmod 0755 "$STAGE_SRC/$PKG_NAME/examples/modelzoo/"*.sh 2>/dev/null || true

SRC_TAR="$DIST_DIR/${PKG_NAME}-src.tar.gz"
tar -C "$STAGE_SRC" -czf "$SRC_TAR" "$PKG_NAME"

# 3. Self-contained arm64 bundle (source + prebuilt Hi3403 core & example binaries)
mkdir -p "$STAGE_SRC/$PKG_NAME/build"
cp -a "$ROOT_DIR/build/aifly-desktop-vo" \
      "$ROOT_DIR/build/libaifly_vo_guard.so" \
      "$ROOT_DIR/build/npu_pure_test" \
      "$STAGE_SRC/$PKG_NAME/build/"

for ex in fastspeech2 minicpm_v_0_5b; do
    if [ -x "$ROOT_DIR/examples/modelzoo/$ex/out/main" ]; then
        mkdir -p "$STAGE_SRC/$PKG_NAME/examples/modelzoo/$ex/out"
        cp -a "$ROOT_DIR/examples/modelzoo/$ex/out/main" \
              "$STAGE_SRC/$PKG_NAME/examples/modelzoo/$ex/out/main"
    fi
done

BUNDLE_TAR="$DIST_DIR/${PKG_NAME}-arm64-bundle.tar.gz"
tar -C "$STAGE_SRC" -czf "$BUNDLE_TAR" "$PKG_NAME"

(cd "$DIST_DIR" && sha256sum "$(basename "$SRC_TAR")" "$(basename "$BUNDLE_TAR")" > "${PKG_NAME}.sha256")

echo "[package] created release archives in $DIST_DIR:"
ls -lh "$SRC_TAR" "$BUNDLE_TAR" "$DIST_DIR/${PKG_NAME}.sha256"
