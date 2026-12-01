# SwiftMic

Low-latency, on-device **Target Speaker Extraction (TSE)** virtual microphone for macOS on Apple Silicon.

SwiftMic runs [VoxLock](https://huggingface.co/arbazsiddiqui/voxlock) natively inside Swift via compiled [**MLX Swift**](https://github.com/ml-explore/mlx-swift) Metal GPU graphs (zero Python IPC) and routes isolated speech through a lock-free C/CoreAudio bridge into a clean-room **`AudioServerPlugIn`** HAL virtual microphone (`SwiftMic Virtual Mic`).

> **Note:** [`ai_virtual_mic_blueprint.md`](ai_virtual_mic_blueprint.md) is preserved as the initial exploratory plan (`DeepFilterNet` / `WeSpeaker` / `AVAudioEngine`). The shipped implementation instead uses **VoxLock** (unified `ECAPA-TDNN` speaker encoder + causal `BSRNN` separator), **`mlx-swift`**, **`AUHAL` + lock-free SPSC ring buffers**, and a custom C++ `AudioServerPlugIn`.

---

## Architecture

```text
Physical Mic (48 kHz)
   │
   ▼  AUHAL Input Callback (CAudioBridge, lock-free SPSC CRingBuffer)
Downsampler (48 kHz -> 16 kHz, AudioConverter/vDSP)
   │
   ├─► Pre-enrolled voice sample (--enroll <wav>)
   │     or AutoEnrollDetector (captures ~3s clean solo intro + compiles MLX warmup)
   ▼
VoxLockMLX (ECAPA-TDNN + 6-layer Causal BSRNN, MLX-Swift Metal GPU, K=2 / 16ms chunks)
   │
   ▼  AUHAL Output Callback (CAudioBridge, lock-free SPSC CRingBuffer)
Upsampler (16 kHz -> 48 kHz)
   │
   ▼
SwiftMicHAL.driver ("SwiftMic Virtual Mic", AudioServerPlugIn loopback)
   │
   ▼
Video Conferencing Apps (Zoom / Meet / OBS)
```

For camera pipelines requiring tight A/V alignment, [`VideoDelaySyncBuffer`](Sources/SwiftMicCore/VideoDelaySyncBuffer.swift) also provides a thread-safe `CVPixelBuffer` timestamp delay ring.

---

## Observed Performance & Latency

Measured offline on Apple Silicon with synthetic mixed babble + pink noise (`K=2`, `16 ms` chunks, Metal GPU compiled graphs):

| Metric | Value |
| --- | --- |
| Paced real-time stalls (`882` chunks) | `0` |
| Inference compute (`avg` / `p95` / `max`) | `8.27 ms` / `8.75 ms` / `9.79 ms` |
| Estimated live audio latency | `58.75 ms` (well below `150 ms` target) |
| Audio-vs-video lip-sync delta | `+42.05 ms` (within ITU-R BT.1359 `125 ms` window) |
| Pre-enrolled extraction (`corr` / `SI-SNR`) | `0.9373` / `8.59 dB` |
| Auto-enrolled extraction (`corr` / `SI-SNR`) | `0.9327` / `8.25 dB` (vs noisy mix `0.8195` / `3.11 dB`) |

---

## Prerequisites

- **macOS 14+** on **Apple Silicon**
- **Xcode** (with Command Line Tools) + **Metal Toolchain** (required for `mlx-swift` Metal kernel compilation):
  ```zsh
  xcodebuild -downloadComponent MetalToolchain
  ```
- **Python 3** (plus optional [`uv`](https://docs.astral.sh/uv/)) for exporting `.safetensors` weights
- **`ffmpeg`** (only required if generating synthetic AV test media with `--with-media`):
  ```zsh
  brew install ffmpeg
  ```

---

## Setup & Bootstrap

Large binary dependencies (`Vendor/`), model weights (`assets/models/`), and test media (`assets/media/`) are excluded from Git. Run [`scripts/bootstrap.sh`](scripts/bootstrap.sh) after cloning:

```zsh
# Fetches Vendor deps (Keychain-free), downloads VoxLock weights, exports MLX weights
./scripts/bootstrap.sh

# Optional: also generate public-domain synthetic babble test audio (requires ffmpeg)
./scripts/bootstrap.sh --with-media
```

> Why local `Vendor/`? Cloning via `scripts/bootstrap.sh` disables `osxkeychain` credential helpers so SwiftPM never triggers a `github.com` macOS Keychain popup during dependency resolution.

---

## Building & Synthetic Verification (No Live Mic/Cam)

All verification scripts and `--synthetic-test` modes strictly operate on in-memory buffers or `assets/media/` fixtures and **never capture raw microphone or camera hardware**.

1. **Test and build the HAL driver bundle:**
   ```zsh
   ./scripts/test-hal.sh
   ```

2. **Run Swift unit tests:**
   ```zsh
   swift test --disable-sandbox
   ```

3. **Build & run offline MLX daemon verification:**
   ```zsh
   swift build -c release --disable-sandbox --product swift-mic-daemon
   .build/release/swift-mic-daemon --synthetic-test
   ```

4. **Run the full MLX-GPU vs ONNX latency benchmark:**
   ```zsh
   swift build -c release --disable-sandbox --product swift-mic-mlx
   .build/release/swift-mic-mlx
   ```

---

## Running Live (HAL Virtual Mic)

1. **Install the HAL plug-in** (installs `SwiftMicHAL.driver` to `/Library/Audio/Plug-Ins/HAL/` and restarts `coreaudiod`):
   ```zsh
   ./scripts/install-hal.sh
   ```
   *(To remove it later: `./scripts/uninstall-hal.sh`)*

2. **Start the daemon** (requires macOS Microphone permission only when launching live capture):
   ```zsh
   # Auto-enroll using the first ~3 seconds of clean speech on startup:
   .build/release/swift-mic-daemon

   # Or enroll immediately from a pre-recorded clean voice sample:
   .build/release/swift-mic-daemon --enroll /path/to/my_voice.wav

   # Optional flags:
   #   --input-uid <coreaudio-device-uid>   Override default physical microphone
   #   --k <2|3|4>                          Chunk multiplier (default: 2 => 16 ms)
   ```

3. Select **`SwiftMic Virtual Mic`** as your microphone inside Zoom, Google Meet, or OBS.

---

## Repository Layout

- [`Drivers/SwiftMicHAL/`](Drivers/SwiftMicHAL/) — Clean-room C++20 `AudioServerPlugIn` driver bundle + standalone loopback verifier
- [`Sources/VoxLockMLX/`](Sources/VoxLockMLX/) — Native `mlx-swift` implementation of VoxLock (`ECAPA-TDNN` + causal `BSRNN` + graph warmup)
- [`Sources/SwiftMicCore/`](Sources/SwiftMicCore/) — CoreAudio `AUHAL` bridge wrapper, `AutoEnrollDetector`, vDSP/AudioConverter resampler, `VideoDelaySyncBuffer`
- [`Sources/CAudioBridge/`](Sources/CAudioBridge/) & [`Sources/CRingBuffer/`](Sources/CRingBuffer/) — Real-time-safe C audio callbacks and lock-free SPSC ring buffer
- [`Sources/SwiftMicDaemon/`](Sources/SwiftMicDaemon/) — CLI daemon connecting physical input, `VoxLockMLX`, and `SwiftMicHAL`
- [`Sources/SwiftMicMLX/`](Sources/SwiftMicMLX/) — Offline MLX compiled vs uncompiled latency/quality benchmark harness
- [`Sources/SwiftMicPrototype/`](Sources/SwiftMicPrototype/) — Baseline static C-API (`sherpa-onnx` INT8) synthetic runner
- [`scripts/`](scripts/) — Bootstrap, weight export/verification, and HAL build/install/test scripts

---

## Third-Party Attributions & Licensing

- **Project License:** Licensed under the [Apache License, Version 2.0](LICENSE) (`Copyright 2026 PrathamSoni09`).
- See [`NOTICE`](NOTICE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for complete upstream citations (`VoxLock`, `REAL-TSE`, `WeSep`, `sherpa-onnx`, `mlx-swift`, `swift-numerics`, `onnxruntime`, Apple SDK references, and synthetic test media).
