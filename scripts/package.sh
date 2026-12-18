#!/bin/bash
# package.sh: Create distributable source tarball and arm64 bundle tarball
# with SHA-256 checksums in ./dist/.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
VERSION="${1:-v1.0.0}"
DIST_DIR="$ROOT_DIR/dist"
PKG_NAME="aifly-desktop-vo-${VERSION}"

# 1. Build fresh binaries for bundle verification
make -C "$ROOT_DIR" clean all
mkdir -p "$DIST_DIR"

# 2. Pure source + scripts archive
STAGE_SRC="$(mktemp -d)"
trap 'rm -rf "$STAGE_SRC"' EXIT
mkdir -p "$STAGE_SRC/$PKG_NAME"

cp -a "$ROOT_DIR/README.md" "$ROOT_DIR/LICENSE" "$ROOT_DIR/Makefile" \
      "$ROOT_DIR/src" "$ROOT_DIR/scripts" "$ROOT_DIR/systemd" \
      "$STAGE_SRC/$PKG_NAME/"

chmod 0755 "$STAGE_SRC/$PKG_NAME/scripts/"*

SRC_TAR="$DIST_DIR/${PKG_NAME}-src.tar.gz"
tar -C "$STAGE_SRC" -czf "$SRC_TAR" "$PKG_NAME"

# 3. Self-contained arm64 bundle (source + prebuilt Hi3403 binaries + scripts)
mkdir -p "$STAGE_SRC/$PKG_NAME/build"
cp -a "$ROOT_DIR/build/aifly-desktop-vo" \
      "$ROOT_DIR/build/libaifly_vo_guard.so" \
      "$ROOT_DIR/build/npu_pure_test" \
      "$STAGE_SRC/$PKG_NAME/build/"

BUNDLE_TAR="$DIST_DIR/${PKG_NAME}-arm64-bundle.tar.gz"
tar -C "$STAGE_SRC" -czf "$BUNDLE_TAR" "$PKG_NAME"

(cd "$DIST_DIR" && sha256sum "$(basename "$SRC_TAR")" "$(basename "$BUNDLE_TAR")" > "${PKG_NAME}.sha256")

echo "[package] created release archives in $DIST_DIR:"
ls -lh "$SRC_TAR" "$BUNDLE_TAR" "$DIST_DIR/${PKG_NAME}.sha256"
