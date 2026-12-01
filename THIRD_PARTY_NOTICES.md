# Third-Party Notices & Citations

This repository does **not** redistribute compiled `Vendor/` binaries or downloaded model weights (`assets/`). Running [`scripts/bootstrap.sh`](scripts/bootstrap.sh) fetches those dependencies directly from their upstream releases. Below are all third-party libraries, models, architectural references, and test media cited or used by this project.

---

## 1. AI Models & Model Architectures

### VoxLock
- **Upstream:** https://huggingface.co/arbazsiddiqui/voxlock (and `sherpa-onnx` model releases: `sherpa-onnx-voxlock.tar.bz2`, `sherpa-onnx-voxlock-int8.tar.bz2`)
- **Copyright:** Copyright 2026 Arbaz Siddiqui
- **License:** Apache License, Version 2.0
- **How it is used:**
  - [`Sources/VoxLockMLX/VoxLockMLX.swift`](Sources/VoxLockMLX/VoxLockMLX.swift) is a clean Swift/MLX inference port of VoxLock's speaker enrollment encoder (`ECAPA-TDNN`) and causal streaming target speaker extraction (`TF-Map` / causal `BSRNN`) chunk network.
  - [`scripts/export_voxlock_mlx.py`](scripts/export_voxlock_mlx.py) converts upstream Safetensors weights plus STFT/iSTFT/Kaldi Fbank bases into an MLX-ready `.safetensors` archive locally.
  - [`Sources/SwiftMicPrototype/`](Sources/SwiftMicPrototype/) runs upstream INT8 ONNX VoxLock bundles via `sherpa-onnx`.

### REAL-TSE (`wesep-real-tse`) & WeSep
- **Upstream:** https://github.com/REAL-TSE/wesep-real-tse (`tfmap_context_causal_100`) and https://github.com/wenet-e2e/wesep
- **Copyright:** Ke Zhang and WeSep contributors
- **License:** Apache License, Version 2.0
- **How it is used:** Underlying architecture and recipe cited in upstream VoxLock `NOTICE`.

---

## 2. Runtime Frameworks & Swift Dependencies

### MLX Swift (`v0.33.0`)
- **Upstream:** https://github.com/ml-explore/mlx-swift
- **Copyright:** Copyright (c) 2023 ml-explore (with components Copyright Apple Inc.)
- **License:** MIT License
- **How it is used:** Linked locally from `Vendor/mlx-swift` in [`Package.swift`](Package.swift) for zero-IPC Apple Silicon Metal GPU inference in `VoxLockMLX`, `SwiftMicMLX`, and `SwiftMicDaemon`.

### Swift Numerics (`v1.0.3`)
- **Upstream:** https://github.com/apple/swift-numerics
- **Copyright:** Copyright Apple Inc. and the Swift project authors
- **License:** Apache License, Version 2.0 with Runtime Library Exception
- **How it is used:** Transitive dependency of `mlx-swift`, pinned locally at `Vendor/swift-numerics`.

### Next-gen Kaldi `sherpa-onnx` (`v2.0.3`)
- **Upstream:** https://github.com/k2-fsa/sherpa-onnx
- **Copyright:** Copyright (c) 2023 Xiaomi Corporation (and Next-gen Kaldi contributors)
- **License:** Apache License, Version 2.0
- **How it is used:**
  - [`Sources/SherpaOnnx/SherpaOnnx.swift`](Sources/SherpaOnnx/SherpaOnnx.swift) contains the Swift C-API wrapper interface (`Copyright (c) 2023 Xiaomi Corporation`) scoped for the `SwiftMicPrototype` offline speech-enhancement baseline.
  - Binary XCFramework fetched into `Vendor/sherpa-onnx.xcframework` by `scripts/bootstrap.sh`.

### ONNX Runtime (`v1.28.2`)
- **Upstream:** https://github.com/microsoft/onnxruntime (macOS static XCFramework build: https://github.com/csukuangfj/onnxruntime-libs)
- **Copyright:** Copyright (c) Microsoft Corporation
- **License:** MIT License
- **How it is used:** Required static runtime binary for `SherpaOnnxMacOS` (`Vendor/onnxruntime.xcframework`), used only by the `swift-mic-proto` ONNX baseline executable.

---

## 3. macOS CoreAudio HAL Driver References

### Apple CoreAudio `AudioServerPlugIn` SDK
- **Documentation:** https://developer.apple.com/documentation/coreaudio/audio_server_plug-in_api
- **How it is used:** [`Drivers/SwiftMicHAL/SwiftMicPlugIn.mm`](Drivers/SwiftMicHAL/SwiftMicPlugIn.mm) implements a clean-room user-space `AudioServerPlugInDriverInterface` COM object directly against Apple's `<CoreAudio/AudioServerPlugIn.h>` system headers.

### Architectural Study Notes
- **`marcohefti/mac-virtual-mic-bridge`** (GitHub): Studied high-level `AudioServerPlugIn` property/IO patterns while designing `SwiftMicHAL`. Because that repository did not contain an explicit license file, **no source files or code snippets were copied**; `SwiftMicPlugIn.mm` was written cleanly from scratch against Apple's SDK headers.
- **`ExistentialAudio/BlackHole`** (GPL-3.0): Cited as background ecosystem reference in the initial draft [`ai_virtual_mic_blueprint.md`](ai_virtual_mic_blueprint.md); **no code or build artifacts were copied or derived from BlackHole**.

---

## 4. Synthetic Test Media (Downloaded Locally Only)

Running `./scripts/bootstrap.sh --with-media` downloads a public-domain speech video solely for local offline synthetic pipeline testing (`--synthetic-test`, `swift-mic-mlx`, `swift-mic-proto`) so live microphone and camera hardware are never accessed during verification:

- **Primary Talker Video/Audio:** [`Deb_Haaland_speaking_on_National_Voter_Registration_Day_2019.ogv`](https://upload.wikimedia.org/wikipedia/commons/1/1f/Deb_Haaland_speaking_on_National_Voter_Registration_Day_2019.ogv) (Wikimedia Commons — work of the U.S. Federal Government / Public Domain).
- **Interfering Babble Speakers:** Test audio clips bundled inside upstream `sherpa-onnx-voxlock.tar.bz2` (`test_wavs/en-combined.wav`, `test_wavs/zh-combined.wav`, Apache-2.0), mixed locally with synthetic pink noise via `ffmpeg`.
