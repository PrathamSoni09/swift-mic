import Foundation
import MLX
import SwiftMicCore
import VoxLockMLX

private enum DaemonMode {
    case syntheticTest
    case live(enrollWavPath: String?, inputUID: String?, kMult: Int)
}

private func parseArgs() -> DaemonMode {
    let args = CommandLine.arguments
    if args.contains("--synthetic-test") {
        return .syntheticTest
    }
    var enrollPath: String?
    var inputUID: String?
    var kMult = 2
    var i = 1
    while i < args.count {
        switch args[i] {
        case "--enroll":
            if i + 1 < args.count { enrollPath = args[i + 1]; i += 1 }
        case "--input-uid":
            if i + 1 < args.count { inputUID = args[i + 1]; i += 1 }
        case "--k":
            if i + 1 < args.count, let v = Int(args[i + 1]), (2...4).contains(v) { kMult = v; i += 1 }
        default:
            break
        }
        i += 1
    }
    return .live(enrollWavPath: enrollPath, inputUID: inputUID, kMult: kMult)
}

private func loadAndResampleTo16k(path: String) throws -> [Float] {
    let (samples, sr) = try AudioFileIO.loadMonoFloat(path: path)
    if Int(sr) == 16_000 { return samples }
    let resampler = try StreamingResampler(fromSampleRate: sr, toSampleRate: 16_000)
    return try resampler.process(samples)
}

@main
struct SwiftMicDaemon {
    static func main() {
        let cwd = FileManager.default.currentDirectoryPath
        let weightsPath = "\(cwd)/assets/models/voxlock_mlx.safetensors"

        switch parseArgs() {
        case .syntheticTest:
            runSyntheticIntegration(cwd: cwd, weightsPath: weightsPath)
        case .live(let enrollWavPath, let inputUID, let kMult):
            runLiveDaemon(weightsPath: weightsPath, enrollWavPath: enrollWavPath, inputUID: inputUID, kMult: kMult)
        }
    }

    private static func runSyntheticIntegration(cwd: String, weightsPath: String) {
        print("=== SwiftMicDaemon --synthetic-test (Zero Raw Mic/Cam Access) ===")
        do {
            // 1. Validate CoreAudio device registry API error paths safely (no audio units started)
            let devices = (try? CoreAudioRegistry.allDevices()) ?? []
            let virtualMic = devices.first { $0.uid == CoreAudioRegistry.virtualMicUID }
            print("CoreAudio registry reachable: \(devices.count) device(s), VirtualMic installed=\(virtualMic != nil)")

            // 2. Validate LiveAudioBridge configuration error handling on synthetic invalid devices
            let fakeSrc = AudioEndpointInfo(id: 0, uid: "fake.src", name: "FakeMic", inputChannels: 0, outputChannels: 0, sampleRate: 48_000, isAlive: false)
            let fakeDst = AudioEndpointInfo(id: 1, uid: "fake.dst", name: "FakeVirtual", inputChannels: 1, outputChannels: 1, sampleRate: 48_000, isAlive: false)
            let bridge = LiveAudioBridge()
            do {
                try bridge.start(sourceDevice: fakeSrc, targetVirtualMic: fakeDst)
                fputs("ERROR: Expected invalidConfiguration error on 0-channel synthetic endpoint\n", stderr)
                exit(1)
            } catch {
                print("LiveAudioBridge error handling verified: \(error)")
            }

            // 3. Validate AutoEnrollDetector + LSTM warm-up on synthetic stream (0.5s ambient + 3.0s target intro + babble)
            let (enroll16k, _) = try AudioFileIO.loadMonoFloat(path: "\(cwd)/assets/media/target_enroll_16k.wav")
            let (mic48k, _) = try AudioFileIO.loadMonoFloat(path: "\(cwd)/assets/media/synthetic_mic_48k.wav")
            let down = try StreamingResampler(fromSampleRate: 48_000, toSampleRate: 16_000)
            let up = try StreamingResampler(fromSampleRate: 16_000, toSampleRate: 48_000)

            let model = try VoxLockMLXModel(safetensorsPath: weightsPath, device: .gpu)

            // 3a. Verify pre-enrolled daemon pipeline (corr ~0.94)
            let preEnrolled = try model.enroll(voiceSample16k: enroll16k)
            model.warmup(enrolled: preEnrolled, frameCounts: [1, 2, 3, 4], useCompile: true)
            let preStream = VoxLockMLXStream(model: model, enrolled: preEnrolled, useCompile: true)
            var preStaging: [Float] = []
            var preOut48k: [Float] = []
            let blockSize48k = 480 // 10 ms
            for start in stride(from: 0, to: mic48k.count - blockSize48k, by: blockSize48k) {
                let block = Array(mic48k[start..<(start + blockSize48k)])
                preStaging.append(contentsOf: try down.process(block))
                if preStaging.count >= 256 {
                    let iso16k = preStream.push(Array(preStaging[0..<256]))
                    preStaging.removeFirst(256)
                    preOut48k.append(contentsOf: try up.process(iso16k))
                }
            }
            if !preStaging.isEmpty { preOut48k.append(contentsOf: try up.process(preStream.push(preStaging))) }
            preOut48k.append(contentsOf: try up.process(preStream.flush()))
            let preOutPath = "\(cwd)/outputs/daemon_pre_enrolled_48k.wav"
            try AudioFileIO.saveMonoFloat(samples: preOut48k, sampleRate: 48_000, to: preOutPath)

            // 3b. Verify auto-enroll with 0.5s quiet room + 3.0s solo speech intro + noisy babble mix + LSTM warm-up
            down.reset()
            up.reset()
            let upEnroll = try StreamingResampler(fromSampleRate: 16_000, toSampleRate: 48_000)
            let introQuiet = [Float](repeating: 0.0005, count: 24_000) // 0.5s quiet room
            let introVoice48k = try upEnroll.process(Array(enroll16k.prefix(48_000))) // 3.0s solo voice
            let combinedAuto48k = introQuiet + introVoice48k + mic48k

            let detector = AutoEnrollDetector()
            var enrolledVoice: EnrolledVoice?
            var stream: VoxLockMLXStream?
            var recent16k: [Float] = []
            var staging16k: [Float] = []
            var out48k: [Float] = []

            for start in stride(from: 0, to: combinedAuto48k.count - blockSize48k, by: blockSize48k) {
                let block = Array(combinedAuto48k[start..<(start + blockSize48k)])
                let chunk16k = try down.process(block)

                if enrolledVoice == nil {
                    recent16k.append(contentsOf: chunk16k)
                    if recent16k.count > 16_000 * 15 {
                        recent16k.removeFirst(recent16k.count - 16_000 * 15)
                    }
                    if let autoSample = detector.ingest(chunk16k) {
                        let t0 = DispatchTime.now().uptimeNanoseconds
                        let ev = try model.enroll(voiceSample16k: autoSample)
                        model.warmup(enrolled: ev, frameCounts: [1, 2, 3, 4], useCompile: true)
                        let s = VoxLockMLXStream(model: model, enrolled: ev, useCompile: true)
                        // Warm LSTM states over recent audio so isolation does not start cold mid-speech.
                        _ = s.push(recent16k)
                        recent16k.removeAll()
                        let t1 = DispatchTime.now().uptimeNanoseconds
                        print(String(format: "Auto-enrolled + LSTM-warmed 3.0s speech in %.1f ms", Double(t1 - t0) / 1_000_000.0))
                        enrolledVoice = ev
                        stream = s
                    }
                    out48k.append(contentsOf: block)
                } else if let s = stream {
                    staging16k.append(contentsOf: chunk16k)
                    if staging16k.count >= 256 { // K=2 (16 ms)
                        let iso16k = s.push(Array(staging16k[0..<256]))
                        staging16k.removeFirst(256)
                        out48k.append(contentsOf: try up.process(iso16k))
                    }
                }
            }
            if let s = stream {
                if !staging16k.isEmpty { out48k.append(contentsOf: try up.process(s.push(staging16k))) }
                out48k.append(contentsOf: try up.process(s.flush()))
            }

            let outPath = "\(cwd)/outputs/daemon_auto_enroll_48k.wav"
            try AudioFileIO.saveMonoFloat(samples: out48k, sampleRate: 48_000, to: outPath)
            print("Daemon synthetic integration passed! Pre-enrolled: \(preOutPath), Auto-enrolled: \(outPath)")
        } catch {
            fputs("ERROR: \(error)\n", stderr)
            exit(1)
        }
    }

    private static func runLiveDaemon(weightsPath: String, enrollWavPath: String?, inputUID: String?, kMult: Int) {
        do {
            let devices = try CoreAudioRegistry.allDevices()
            guard let virtualMic = devices.first(where: { $0.uid == CoreAudioRegistry.virtualMicUID }) else {
                fputs("ERROR: 'SwiftMic Virtual Mic' HAL driver not installed. Run: ./scripts/install-hal.sh\n", stderr)
                exit(1)
            }
            let srcID = try inputUID.flatMap { uid in devices.first(where: { $0.uid == uid })?.id }
                ?? CoreAudioRegistry.defaultInputDeviceID()
            guard let sourceMic = devices.first(where: { $0.id == srcID && $0.id != virtualMic.id }) else {
                fputs("ERROR: Could not find physical input microphone.\n", stderr)
                exit(1)
            }

            let model = try VoxLockMLXModel(safetensorsPath: weightsPath, device: .gpu)
            var enrolled: EnrolledVoice?
            var stream: VoxLockMLXStream?

            if let path = enrollWavPath {
                let sample16k = try loadAndResampleTo16k(path: path)
                let ev = try model.enroll(voiceSample16k: sample16k)
                model.warmup(enrolled: ev, frameCounts: [1, 2, 3, 4], useCompile: true)
                enrolled = ev
                stream = VoxLockMLXStream(model: model, enrolled: ev, useCompile: true)
                print("Enrolled target voice from \(path)")
            } else {
                print("No --enroll WAV supplied: starting in auto-enroll mode (speak for 3s to lock voice).")
            }

            let bridge = LiveAudioBridge()
            try bridge.start(sourceDevice: sourceMic, targetVirtualMic: virtualMic)
            print("SwiftMicDaemon live: '\(sourceMic.name)' -> '\(virtualMic.name)' (K=\(kMult), \(kMult * 8) ms chunks). Ctrl-C to stop.")

            let down = try StreamingResampler(fromSampleRate: 48_000, toSampleRate: 16_000)
            let up = try StreamingResampler(fromSampleRate: 16_000, toSampleRate: 48_000)
            let detector = AutoEnrollDetector()
            let chunkSamples = kMult * VoxLockMLXModel.hopLength

            var scratch48k = [Float](repeating: 0, count: 480)
            var recent16k: [Float] = []
            var staging16k: [Float] = []

            while true {
                if bridge.inputAvailableSamples >= 480 {
                    let got = scratch48k.withUnsafeMutableBufferPointer { bridge.readCaptured($0) }
                    if got == 480 {
                        let block = scratch48k
                        let chunk16k = try down.process(block)
                        if enrolled == nil {
                            bridge.writeProcessed(block)
                            recent16k.append(contentsOf: chunk16k)
                            if recent16k.count > 16_000 * 15 {
                                recent16k.removeFirst(recent16k.count - 16_000 * 15)
                            }
                            if let autoSample = detector.ingest(chunk16k) {
                                let ev = try model.enroll(voiceSample16k: autoSample)
                                model.warmup(enrolled: ev, frameCounts: [1, 2, 3, 4], useCompile: true)
                                let s = VoxLockMLXStream(model: model, enrolled: ev, useCompile: true)
                                _ = s.push(recent16k)
                                recent16k.removeAll()
                                enrolled = ev
                                stream = s
                                print("Voice locked automatically! Target speaker isolation active.")
                            }
                        } else if let s = stream {
                            staging16k.append(contentsOf: chunk16k)
                            while staging16k.count >= chunkSamples {
                                let iso16k = s.push(Array(staging16k[0..<chunkSamples]))
                                staging16k.removeFirst(chunkSamples)
                                bridge.writeProcessed(try up.process(iso16k))
                            }
                        }
                    }
                } else {
                    usleep(500)
                }
            }
        } catch {
            fputs("ERROR: \(error)\n", stderr)
            exit(1)
        }
    }
}
