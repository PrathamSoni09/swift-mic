#!/usr/bin/env zsh
set -euo pipefail

DEST_DIR="/Library/Audio/Plug-Ins/HAL/SwiftMicHAL.driver"
if [[ -d "$DEST_DIR" ]]; then
  echo "Removing $DEST_DIR (requires sudo)..."
  sudo rm -rf "$DEST_DIR"
  sudo killall -9 coreaudiod || true
  echo "Uninstalled SwiftMicHAL.driver and restarted coreaudiod."
else
  echo "SwiftMicHAL.driver is not installed at $DEST_DIR."
fi
