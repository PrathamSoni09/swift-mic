#!/usr/bin/env zsh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
VENDOR_DIR="$ROOT_DIR/Vendor"
MODELS_DIR="$ROOT_DIR/assets/models"
MEDIA_DIR="$ROOT_DIR/assets/media"
VENV_DIR="$ROOT_DIR/.venv"

WITH_MEDIA=0
WITH_ONNX_INT8=0

usage() {
  cat <<'EOF'
Usage: ./scripts/bootstrap.sh [options]

Fetches git-ignored Vendor dependencies (mlx-swift, swift-numerics, sherpa-onnx,
onnxruntime), downloads VoxLock weights, creates .venv, and exports
assets/models/voxlock_mlx.safetensors.

Options:
  --with-media      Download public-domain Wikimedia speech video and synthesize
                    assets/media/ test fixtures (requires ffmpeg).
  --with-int8       Also fetch INT8 ONNX VoxLock bundle for swift-mic-proto.
  -h, --help        Show this help message.
EOF
}

for arg in "$@"; do
  case "$arg" in
    --with-media) WITH_MEDIA=1 ;;
    --with-int8) WITH_ONNX_INT8=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $arg" >&2; usage >&2; exit 1 ;;
  esac
done

mkdir -p "$VENDOR_DIR" "$MODELS_DIR" "$MEDIA_DIR" "$ROOT_DIR/outputs"

git_clone_clean() {
  local url="$1"
  local tag="$2"
  local dest="$3"
  shift 3
  GIT_CONFIG_NOSYSTEM=1 GIT_TERMINAL_PROMPT=0 \
    git -c credential.helper= clone --depth 1 --branch "$tag" "$@" "$url" "$dest"
}

echo "==> [1/4] Fetching Swift dependencies into Vendor/ (Keychain-free)..."
if [[ ! -d "$VENDOR_DIR/swift-numerics" ]]; then
  git_clone_clean "https://github.com/apple/swift-numerics.git" "1.0.3" "$VENDOR_DIR/swift-numerics"
fi

if [[ ! -d "$VENDOR_DIR/mlx-swift" ]]; then
  git_clone_clean "https://github.com/ml-explore/mlx-swift.git" "0.33.0" "$VENDOR_DIR/mlx-swift" \
    --recurse-submodules --shallow-submodules
fi

if grep -q 'https://github.com/apple/swift-numerics' "$VENDOR_DIR/mlx-swift/Package.swift"; then
  python3 - "$VENDOR_DIR/mlx-swift/Package.swift" <<'PY'
import sys
from pathlib import Path
p = Path(sys.argv[1])
txt = p.read_text()
old = '.package(url: "https://github.com/apple/swift-numerics", from: "1.0.0")'
new = '.package(path: "../swift-numerics")'
if old not in txt:
    raise SystemExit(f"Expected dependency string not found in {p}")
p.write_text(txt.replace(old, new, 1))
PY
  echo "    Patched Vendor/mlx-swift/Package.swift -> ../swift-numerics"
fi

if [[ ! -d "$VENDOR_DIR/sherpa-onnx.xcframework" ]]; then
  echo "    Downloading sherpa-onnx v2.0.3 static XCFramework..."
  curl -fL --retry 3 \
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/xcframework/sherpa-onnx-v2.0.3-macos-static.xcframework.zip" \
    -o "$VENDOR_DIR/sherpa-onnx-macos-static.xcframework.zip"
  ditto -x -k "$VENDOR_DIR/sherpa-onnx-macos-static.xcframework.zip" "$VENDOR_DIR"
fi

if [[ ! -d "$VENDOR_DIR/onnxruntime.xcframework" ]]; then
  echo "    Downloading onnxruntime v1.28.2 static XCFramework..."
  curl -fL --retry 3 \
    "https://github.com/csukuangfj/onnxruntime-libs/releases/download/v1.28.2/onnxruntime-macos-static-xcframework-1.28.2.xcframework.zip" \
    -o "$VENDOR_DIR/onnxruntime-macos-static.xcframework.zip"
  ditto -x -k "$VENDOR_DIR/onnxruntime-macos-static.xcframework.zip" "$VENDOR_DIR"
fi

echo "==> [2/4] Downloading VoxLock weights..."
if [[ ! -f "$MODELS_DIR/voxlock_hf_model.safetensors" ]]; then
  curl -fL --retry 3 \
    "https://huggingface.co/arbazsiddiqui/voxlock/resolve/main/model.safetensors" \
    -o "$MODELS_DIR/voxlock_hf_model.safetensors"
fi

if [[ ! -d "$MODELS_DIR/sherpa-onnx-voxlock" ]]; then
  curl -fL --retry 3 \
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/sherpa-onnx-voxlock.tar.bz2" \
    -o "$MODELS_DIR/sherpa-onnx-voxlock.tar.bz2"
  tar -xjf "$MODELS_DIR/sherpa-onnx-voxlock.tar.bz2" -C "$MODELS_DIR"
fi

if [[ "$WITH_ONNX_INT8" -eq 1 && ! -d "$MODELS_DIR/sherpa-onnx-voxlock-int8" ]]; then
  curl -fL --retry 3 \
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/sherpa-onnx-voxlock-int8.tar.bz2" \
    -o "$MODELS_DIR/sherpa-onnx-voxlock-int8.tar.bz2"
  tar -xjf "$MODELS_DIR/sherpa-onnx-voxlock-int8.tar.bz2" -C "$MODELS_DIR"
fi

echo "==> [3/4] Setting up Python environment & exporting MLX Safetensors..."
if [[ ! -d "$VENV_DIR" ]]; then
  if command -v uv >/dev/null 2>&1; then
    uv venv "$VENV_DIR"
    uv pip install --python "$VENV_DIR/bin/python" numpy onnx safetensors
  else
    python3 -m venv "$VENV_DIR"
    "$VENV_DIR/bin/pip" install --upgrade pip
    "$VENV_DIR/bin/pip" install numpy onnx safetensors
  fi
fi

if [[ ! -f "$MODELS_DIR/voxlock_mlx.safetensors" ]]; then
  "$VENV_DIR/bin/python" "$ROOT_DIR/scripts/export_voxlock_mlx.py"
fi

if [[ "$WITH_MEDIA" -eq 1 ]]; then
  echo "==> [4/4] Generating synthetic AV test fixtures..."
  if ! command -v ffmpeg >/dev/null 2>&1; then
    echo "ERROR: ffmpeg is required for --with-media (brew install ffmpeg)." >&2
    exit 1
  fi
  if [[ ! -f "$MEDIA_DIR/deb_haaland_speaking.ogv" ]]; then
    curl -fL --retry 3 \
      "https://upload.wikimedia.org/wikipedia/commons/1/1f/Deb_Haaland_speaking_on_National_Voter_Registration_Day_2019.ogv" \
      -o "$MEDIA_DIR/deb_haaland_speaking.ogv"
  fi
  if [[ ! -f "$MEDIA_DIR/target_clean_48k.wav" ]]; then
    ffmpeg -y -loglevel error -i "$MEDIA_DIR/deb_haaland_speaking.ogv" \
      -vn -ar 48000 -ac 1 -c:a pcm_f32le "$MEDIA_DIR/target_clean_48k.wav"
  fi
  if [[ ! -f "$MEDIA_DIR/target_enroll_16k.wav" ]]; then
    ffmpeg -y -loglevel error -ss 2 -t 4 -i "$MEDIA_DIR/target_clean_48k.wav" \
      -ar 16000 -ac 1 -c:a pcm_s16le "$MEDIA_DIR/target_enroll_16k.wav"
  fi
  if [[ ! -f "$MEDIA_DIR/synthetic_mic_48k.wav" ]]; then
    ffmpeg -y -loglevel error \
      -i "$MEDIA_DIR/target_clean_48k.wav" \
      -stream_loop -1 -i "$MODELS_DIR/sherpa-onnx-voxlock/test_wavs/en-combined.wav" \
      -stream_loop -1 -i "$MODELS_DIR/sherpa-onnx-voxlock/test_wavs/zh-combined.wav" \
      -filter_complex "anoisesrc=d=15:c=pink:r=48000:a=0.025[n];[1:a]aresample=48000,volume=0.45[b1];[2:a]aresample=48000,volume=0.45[b2];[0:a][b1][b2][n]amix=inputs=4:duration=first:normalize=0[out]" \
      -map "[out]" -ar 48000 -ac 1 -c:a pcm_f32le "$MEDIA_DIR/synthetic_mic_48k.wav"
  fi
else
  echo "==> [4/4] Skipping synthetic media fixtures (pass --with-media to generate assets/media/)."
fi

echo "Bootstrap complete."
