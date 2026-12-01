import CoreVideo
import Foundation
import MLX
import SwiftMicCore
import VoxLockMLX

@main
struct AppMLX {
    static func main() {
        let cwd = FileManager.default.currentDirectoryPath
        let weightsPath = "\(cwd)/assets/models/voxlock_mlx.safetensors"
        let enrollWavPath = "\(cwd)/assets/media/target_enroll_16k.wav"
        let micWavPath = "\(cwd)/assets/media/synthetic_mic_48k.wav"

        print("=== 1. System Audio/Video API Probe (Read-Only, No Live Capture) ===")
        let probe = DeviceProbe.inspectSystemAPIs()
        print("CoreAudio input devices: \(probe.inputDeviceCount), output devices: \(probe.outputDeviceCount)")
        print("Auth status -> mic=\(probe.micAuthStatus.rawValue), cam=\(probe.camAuthStatus.rawValue)")

        do {
            let (enrollSamples, enrollSR) = try AudioFileIO.loadMonoFloat(path: enrollWavPath)
            guard Int(enrollSR) == 16_000 else {
                fatalError("Expected 16 kHz enrollment WAV, got \(enrollSR)")
            }

            print("\n=== 2. MLX-Swift (Metal GPU) Initialization & Full Shape Warm-up ===")
            let tLoad0 = DispatchTime.now().uptimeNanoseconds
            let model = try VoxLockMLXModel(safetensorsPath: weightsPath, device: .gpu)
            let tEnroll0 = DispatchTime.now().uptimeNanoseconds
            let enrolled = try model.enroll(voiceSample16k: enrollSamples)
            let tEnroll1 = DispatchTime.now().uptimeNanoseconds

            // Warm-up K=1,2,3,4 shapes for both compiled and standard Metal graphs
            let tWarm0 = DispatchTime.now().uptimeNanoseconds
            model.warmup(enrolled: enrolled, frameCounts: [1, 2, 3, 4], useCompile: false)
            model.warmup(enrolled: enrolled, frameCounts: [1, 2, 3, 4], useCompile: true)
            let tWarm1 = DispatchTime.now().uptimeNanoseconds

            print(String(format: "Load: %.1f ms | One-time Enroll: %.1f ms | Metal K=1..4 Warmup: %.1f ms",
                         Double(tEnroll0 - tLoad0) / 1_000_000.0,
                         Double(tEnroll1 - tEnroll0) / 1_000_000.0,
                         Double(tWarm1 - tWarm0) / 1_000_000.0))

            for (modeLabel, useCompile) in [("uncompiled", false), ("compiled", true)] {
                for kMult in [2, 3, 4] {
                    let chunkSamples = kMult * VoxLockMLXModel.hopLength
                    let stream = VoxLockMLXStream(model: model, enrolled: enrolled, useCompile: useCompile)
                    print("\n--- MLX-GPU [\(modeLabel)] Paced Real-Time (K=\(kMult), \(chunkSamples) samples / \(kMult * 8) ms) ---")
                    let report = try runSyntheticMeetingPipeline(
                        micWavPath: micWavPath,
                        outputWavPath: "\(cwd)/outputs/voxlock_mlx_gpu_\(modeLabel)_k\(kMult).wav",
                        chunkSamples16k: chunkSamples,
                        pacedRealtime: true,
                        process16kChunk: { chunk in stream.push(chunk) },
                        flush16k: { stream.flush() }
                    )
                    report.printSummary()

                    // Evaluate whether video sync compensation is required
                    let lipSyncDetectabilityMs = 125.0
                    let needsVideoDelay = report.pacedStallCount > 0 || report.avSyncDeltaMs > lipSyncDetectabilityMs
                    print(String(format: "Video Sync Decision: needsVideoDelay=%@ (stalls=%d, audioLag=%.1f ms < %.0f ms)",
                                 needsVideoDelay ? "YES" : "NO",
                                 report.pacedStallCount,
                                 report.avSyncDeltaMs,
                                 lipSyncDetectabilityMs))
                }
            }
        } catch {
            fputs("ERROR: \(error)\n", stderr)
            exit(1)
        }
    }
}
