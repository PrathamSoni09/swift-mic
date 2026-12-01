import Foundation
import SwiftMicCore

@main
struct App {
    static func main() {
        let cwd = FileManager.default.currentDirectoryPath
        let enrollModel = "\(cwd)/assets/models/sherpa-onnx-voxlock-int8/enroll.onnx"
        let chunkInt8Model = "\(cwd)/assets/models/sherpa-onnx-voxlock-int8/chunk_int8.onnx"

        print("=== 1. System Audio/Video API Probe (Read-Only, No Live Capture) ===")
        let probe = DeviceProbe.inspectSystemAPIs()
        print("CoreAudio input devices: \(probe.inputDeviceCount), output devices: \(probe.outputDeviceCount)")
        print("Default input device: \(probe.defaultInputName ?? "None") (\(probe.defaultInputSampleRate ?? 0) Hz, buf=\(probe.defaultInputBufferFrames ?? 0))")
        print("Cameras discovered: \(probe.cameraCount) -> \(probe.cameraNames)")
        print("Auth status -> mic=\(probe.micAuthStatus.rawValue), cam=\(probe.camAuthStatus.rawValue)")
        if !probe.errors.isEmpty {
            print("Probe API notices/errors: \(probe.errors)")
        }

        let runner = SyntheticAVRunner(enrollModelPath: enrollModel, chunkModelPath: chunkInt8Model, numThreads: 4, provider: "cpu")

        do {
            print("\n=== 2. Static C-API Synthetic Meeting (Paced Real-Time K=3 / 24ms Chunks) ===")
            let pacedK3 = try runner.runSyntheticAVMeeting(
                micWavPath: "\(cwd)/assets/media/synthetic_mic_48k.wav",
                voiceSamplePath: "\(cwd)/assets/media/target_enroll_16k.wav",
                outputWavPath: "\(cwd)/outputs/voxlock_isolated_48k_k3.wav",
                pacedRealtime: true,
                chunkMultiplier: 3
            )
            pacedK3.printSummary()

            print("\n=== 3. Static C-API Synthetic Meeting (Paced Real-Time K=4 / 32ms Chunks) ===")
            let pacedK4 = try runner.runSyntheticAVMeeting(
                micWavPath: "\(cwd)/assets/media/synthetic_mic_48k.wav",
                voiceSamplePath: "\(cwd)/assets/media/target_enroll_16k.wav",
                outputWavPath: "\(cwd)/outputs/voxlock_isolated_48k_k4.wav",
                pacedRealtime: true,
                chunkMultiplier: 4
            )
            pacedK4.printSummary()
        } catch {
            fputs("ERROR: \(error)\n", stderr)
            exit(1)
        }
    }
}
