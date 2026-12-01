#!/usr/bin/env zsh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SDK_PATH="$(xcrun --sdk macosx --show-sdk-path)"
"$ROOT_DIR/scripts/build-hal.sh"

xcrun clang++ \
  -std=c++20 \
  -O2 \
  -isysroot "$SDK_PATH" \
  -framework CoreAudio \
  -framework CoreFoundation \
  "$ROOT_DIR/Drivers/SwiftMicHAL/tests/hal_bundle_test.mm" \
  -o "$ROOT_DIR/build/hal_bundle_test"

"$ROOT_DIR/build/hal_bundle_test" "$ROOT_DIR/build/SwiftMicHAL.driver/Contents/MacOS/SwiftMicHAL"
