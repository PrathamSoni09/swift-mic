#!/usr/bin/env zsh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
BUNDLE_DIR="$ROOT_DIR/build/SwiftMicHAL.driver"
DEST_DIR="/Library/Audio/Plug-Ins/HAL/SwiftMicHAL.driver"

if [[ ! -d "$BUNDLE_DIR" ]]; then
  echo "Driver bundle not found at $BUNDLE_DIR; building first..."
  "$ROOT_DIR/scripts/build-hal.sh"
fi

echo "Installing SwiftMicHAL.driver to /Library/Audio/Plug-Ins/HAL/ (requires sudo)..."
sudo rm -rf "$DEST_DIR"
sudo cp -R "$BUNDLE_DIR" "$DEST_DIR"
sudo chown -R root:wheel "$DEST_DIR"
sudo killall -9 coreaudiod || true
echo "Installed and restarted coreaudiod. 'SwiftMic Virtual Mic' is now available in Sound / Zoom / Meet."
