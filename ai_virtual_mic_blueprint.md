# Execution Plan: AI-Powered Target Speaker Extraction (TSE) Virtual Microphone for macOS

## Project Overview
Build a user-space macOS virtual audio device (HAL plugin) coupled with a Swift-based processing daemon. The daemon will capture raw microphone input, run a Target Speaker Extraction (TSE) model natively on Apple Silicon using MLX, and route the isolated voice audio to a virtual output device for use in apps like Zoom or OBS.

---

## Phase 1: Virtual Audio Device Construction (macOS HAL Plugin)
**Objective:** Create the system-level virtual audio endpoints without deprecated kernel extensions.

*   **AI Agent Directive:** Implement a user-space `AudioServerPlugIn` (HAL). Do not attempt to use `kext` (Kernel Extensions). The plugin must expose two endpoints: a "Sink" (receives audio from the daemon) and a "Source" (presents the processed audio as a microphone to macOS).
*   **Key Citations & References:**
    *   **Apple Documentation:** [Audio Server Plug-in API](https://developer.apple.com/documentation/coreaudio/audio_server_plug-in_api).
    *   **Reference Architecture:** Analyze the open-source repository `BlackHole` (by ExistentialAudio) or `mac-virtual-mic-bridge` (GitHub) for boilerplate C++ HAL implementation.
*   **Deliverables:**
    1.  A `.driver` bundle installed to `/Library/Audio/Plug-Ins/HAL/`.
    2.  Support for 48kHz, 32-bit Float PCM audio to match standard ML inference requirements.

## Phase 2: AI Model Preparation & MLX Porting
**Objective:** Prepare the Voiceprint (Embedding) and Target Speaker Extraction (TSE) models for Apple Silicon via MLX.

*   **AI Agent Directive:** Do not use PyTorch or CoreML for the live inference loop to avoid high memory overhead and context-switching delays. Port the necessary models to the `mlx` framework.
*   **Key Citations & References:**
    *   **Framework:** [Apple MLX](https://github.com/ml-explore/mlx) and [mlx-audio](https://github.com/ml-explore/mlx-audio).
    *   **Voiceprint (Embedding) Model:** Utilize `WeSpeaker` (ResNet34 architecture). See the [WeSpeaker GitHub repository](https://github.com/wenet-e2e/wespeaker) for the PyTorch weights. Write a Python script using `mlx.core` to translate the PyTorch state dictionary to `.safetensors` format compatible with MLX.
    *   **TSE (Extraction) Model:** Utilize a lightweight streaming architecture like `DeepFilterNet` (for generalized denoising) modified for TSE, or `VoiceFilter-Lite`. See the [DeepFilterNet repository](https://github.com/Rikorose/DeepFilterNet) for stateful streaming implementations.
*   **Deliverables:**
    1.  An MLX-compatible static embedding extractor script (runs once during setup).
    2.  An MLX-compatible stateful streaming TSE model that accepts `(live_audio_chunk, speaker_embedding)`.

## Phase 3: The Swift Processing Daemon (The Inference Bridge)
**Objective:** Connect the physical microphone, the MLX inference engine, and the HAL virtual device with ultra-low latency.

*   **AI Agent Directive:** Create a macOS background app (Swift) using `AVAudioEngine` and `mlx-swift`. It must intercept physical mic input in 32ms buffers, pass them directly to the MLX model via Swift bindings, and write the output to the HAL plugin.
*   **Key Citations & References:**
    *   **Framework:** [mlx-swift](https://github.com/ml-explore/mlx-swift) (Allows running MLX models directly within Swift, avoiding Python IPC latency).
    *   **Audio Routing:** Apple's `AVAudioEngine` and `AVAudioSourceNode` / `AVAudioSinkNode`.
*   **Deliverables:**
    1.  Swift class `AudioTap`: Captures physical mic data.
    2.  Swift class `MLXProcessor`: Loads the `.safetensors` model via `mlx-swift`, maintains the hidden states for streaming inference, and executes the forward pass on the GPU/NPU.
    3.  Swift class `VirtualOut`: Writes the processed float array to the HAL virtual device.

## Phase 4: Latency Optimization and Deployment
**Objective:** Ensure the entire round-trip latency (capture -> inference -> virtual out) remains strictly below 150ms.

*   **AI Agent Directive:** The audio processing loop must run on a high-priority, real-time thread. Ensure the MLX model buffers operations correctly and avoids unnecessary memory allocations during the live streaming loop.
*   **Key Citations & References:**
    *   **Apple Developer:** Real-Time Audio Programming in macOS (avoiding locks, Objective-C messaging, and memory allocation in the audio render thread).
*   **Deliverables:**
    1.  Fixed block-size processing (e.g., 512 or 1024 frames per inference step).
    2.  Integration of a Ring Buffer (e.g., `TPCircularBuffer`) in C/Swift to safely pass audio between the CoreAudio I/O thread and the MLX inference thread without blocking.

## Sequence of Execution for AI Agent:
1. Initialize a new Xcode project for the HAL Plugin (C++).
2. Develop the Python migration script to convert WeSpeaker and TSE model weights to MLX `.safetensors`.
3. Initialize a Swift command-line tool / Menu Bar app for the Daemon.
4. Integrate `mlx-swift` via Swift Package Manager.
5. Write the C-to-Swift bridging header for the Ring Buffer.
6. Connect `AVAudioEngine` physical input -> Ring Buffer -> MLX Inference -> Ring Buffer -> HAL Plugin output.