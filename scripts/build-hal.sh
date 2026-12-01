#!/usr/bin/env zsh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
DRIVER_DIR="$ROOT_DIR/Drivers/SwiftMicHAL"
BUILD_DIR="$ROOT_DIR/build"
BUNDLE_DIR="$BUILD_DIR/SwiftMicHAL.driver"
BIN_DIR="$BUNDLE_DIR/Contents/MacOS"
RES_DIR="$BUNDLE_DIR/Contents"
OUT_BIN="$BIN_DIR/SwiftMicHAL"

DEVICE_NAME="${1:-SwiftMic Virtual Mic}"
ESCAPED_NAME="${DEVICE_NAME//\\/\\\\}"
ESCAPED_NAME="${ESCAPED_NAME//\"/\\\"}"

SDK_PATH="$(xcrun --sdk macosx --show-sdk-path)"

rm -rf "$BUNDLE_DIR"
mkdir -p "$BIN_DIR" "$RES_DIR"

xcrun clang++ \
  -std=c++20 \
  -O2 \
  -Wall \
  -Wextra \
  -bundle \
  -isysroot "$SDK_PATH" \
  -DSWIFTMIC_DEVICE_NAME="\"$ESCAPED_NAME\"" \
  -framework CoreAudio \
  -framework CoreFoundation \
  -Wl,-exported_symbol,_SwiftMicPlugInFactory \
  "$DRIVER_DIR/SwiftMicPlugIn.mm" \
  -o "$OUT_BIN"

cp "$DRIVER_DIR/Info.plist" "$RES_DIR/Info.plist"

codesign --force --sign - --timestamp=none "$BUNDLE_DIR"
codesign --verify --deep --strict --verbose=2 "$BUNDLE_DIR" >/dev/null

echo "Built & verified HAL driver bundle: $BUNDLE_DIR"
echo "Device Name: $DEVICE_NAME"
