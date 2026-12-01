import AVFoundation
import CoreVideo
import Foundation

public struct LatencyStats {
    public let count: Int
    public let minMs: Double
    public let avgMs: Double
    public let p50Ms: Double
    public let p95Ms: Double
    public let p99Ms: Double
    public let maxMs: Double

    public static func compute(from samplesMs: [Double]) -> LatencyStats {
        guard !samplesMs.isEmpty else {
            return LatencyStats(count: 0, minMs: 0, avgMs: 0, p50Ms: 0, p95Ms: 0, p99Ms: 0, maxMs: 0)
        }
        let sorted = samplesMs.sorted()
        let n = sorted.count
        let sum = sorted.reduce(0, +)
        func percentile(_ p: Double) -> Double {
            let idx = min(n - 1, max(0, Int(ceil(p * Double(n))) - 1))
            return sorted[idx]
        }
        return LatencyStats(
            count: n,
            minMs: sorted[0],
            avgMs: sum / Double(n),
            p50Ms: percentile(0.50),
            p95Ms: percentile(0.95),
            p99Ms: percentile(0.99),
            maxMs: sorted[n - 1]
        )
    }

    public func formatted(label: String) -> String {
        let padded = label.padding(toLength: 20, withPad: " ", startingAt: 0)
        return padded + String(
            format: " | n=%4d | min=%.2f ms | avg=%.2f ms | p50=%.2f ms | p95=%.2f ms | p99=%.2f ms | max=%.2f ms",
            count, minMs, avgMs, p50Ms, p95Ms, p99Ms, maxMs
        )
    }
}

public struct PipelineReport {
    public let modelSampleRate: Int
    public let frameShiftSamples: Int
    public let frameShiftMs: Double
    public let audioDurationSec: Double
    public let videoFramesProcessed: Int
    public let totalElapsedSec: Double
    public let rtf: Double
    public let resampleDownStats: LatencyStats
    public let inferenceStats: LatencyStats
    public let resampleUpStats: LatencyStats
    public let endToEndChunkStats: LatencyStats
    public let pacedStallCount: Int
    public let estimatedTotalAudioDelayMs: Double
    public let avSyncDeltaMs: Double
    public let outputWavPath: String

    public func printSummary() {
        print(String(format: "Model SR: %d Hz | Chunk shift: %d samples (%.2f ms)", modelSampleRate, frameShiftSamples, frameShiftMs))
        print(String(format: "Media: %.2fs audio, %d video frames (30 fps)", audioDurationSec, videoFramesProcessed))
        print(String(format: "Wall elapsed: %.3fs | Pipeline RTF: %.3f | Paced deadline stalls: %d", totalElapsedSec, rtf, pacedStallCount))
        print(resampleDownStats.formatted(label: "Resample 48->16"))
        print(inferenceStats.formatted(label: "Inference chunk"))
        print(resampleUpStats.formatted(label: "Resample 16->48"))
        print(endToEndChunkStats.formatted(label: "Chunk E2E compute"))
        print(String(format: "Estimated Live Audio Delay: %.2f ms (%.1fms chunk + 24.0ms algo + %.2fms p95 + 10ms out)",
                     estimatedTotalAudioDelayMs, frameShiftMs, endToEndChunkStats.p95Ms))
        print(String(format: "Audio-vs-Video Sync Delta: +%.2f ms audio lag (ITU-R BT.1359 detectability limit = 125 ms)", avSyncDeltaMs))
        print("Output saved: \(outputWavPath)")
    }
}

public enum MediaPipelineError: Error, CustomStringConvertible {
    case missingAsset(String)
    case ioFailed(String)

    public var description: String {
        switch self {
        case .missingAsset(let p): return "Missing asset at path: \(p)"
        case .ioFailed(let m): return "Audio/Video I/O failed: \(m)"
        }
    }
}

public enum AudioFileIO {
    public static func loadMonoFloat(path: String) throws -> (samples: [Float], sampleRate: Double) {
        guard FileManager.default.fileExists(atPath: path) else {
            throw MediaPipelineError.missingAsset(path)
        }
        let file = try AVAudioFile(forReading: URL(fileURLWithPath: path))
        let format = file.processingFormat
        let frameCount = AVAudioFrameCount(file.length)
        guard let pcm = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frameCount) else {
            throw MediaPipelineError.ioFailed("Failed to allocate PCM buffer for \(path)")
        }
        try file.read(into: pcm)
        guard let ptr = pcm.floatChannelData?[0] else {
            throw MediaPipelineError.ioFailed("Missing float channel data in \(path)")
        }
        return (Array(UnsafeBufferPointer(start: ptr, count: Int(pcm.frameLength))), format.sampleRate)
    }

    public static func saveMonoFloat(samples: [Float], sampleRate: Double, to path: String) throws {
        let dir = URL(fileURLWithPath: path).deletingLastPathComponent()
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        if FileManager.default.fileExists(atPath: path) {
            try FileManager.default.removeItem(atPath: path)
        }
        guard let format = AVAudioFormat(commonFormat: .pcmFormatFloat32,
                                         sampleRate: sampleRate,
                                         channels: 1,
                                         interleaved: false) else {
            throw ResamplerError.invalidFormat("Output format \(sampleRate) Hz")
        }
        let file = try AVAudioFile(forWriting: URL(fileURLWithPath: path),
                                   settings: format.settings,
                                   commonFormat: .pcmFormatFloat32,
                                   interleaved: false)
        let frameCount = AVAudioFrameCount(samples.count)
        guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frameCount) else {
            throw MediaPipelineError.ioFailed("Unable to allocate output PCM buffer")
        }
        buffer.frameLength = frameCount
        if let dst = buffer.floatChannelData?[0] {
            samples.withUnsafeBufferPointer { src in
                guard let base = src.baseAddress else { return }
                dst.update(from: base, count: samples.count)
            }
        }
        try file.write(from: buffer)
    }
}

/// Runs the shared 48 kHz -> 16 kHz -> model chunk -> 48 kHz synthetic A/V meeting benchmark.
public func runSyntheticMeetingPipeline(
    micWavPath: String,
    outputWavPath: String,
    chunkSamples16k: Int,
    pacedRealtime: Bool,
    process16kChunk: ([Float]) -> [Float],
    flush16k: () -> [Float]
) throws -> PipelineReport {
    let (audio48k, sr) = try AudioFileIO.loadMonoFloat(path: micWavPath)
    guard Int(sr) == 48_000 else {
        throw MediaPipelineError.ioFailed("Expected 48 kHz input wav, got \(sr) Hz")
    }
    let durationSec = Double(audio48k.count) / sr
    let videoFrames = Int(floor(durationSec * 30.0))

    var pixelBuffer: CVPixelBuffer?
    let cvStatus = CVPixelBufferCreate(kCFAllocatorDefault, 320, 320, kCVPixelFormatType_32BGRA, nil, &pixelBuffer)
    guard cvStatus == kCVReturnSuccess, pixelBuffer != nil else {
        throw MediaPipelineError.ioFailed("CVPixelBufferCreate failed with status \(cvStatus)")
    }

    let modelSR = 16_000
    let frameShiftMs = Double(chunkSamples16k) / Double(modelSR) * 1000.0
    let downsampler = try StreamingResampler(fromSampleRate: 48_000, toSampleRate: Double(modelSR))
    let upsampler = try StreamingResampler(fromSampleRate: Double(modelSR), toSampleRate: 48_000)

    let inputRB = FloatRingBuffer(minCapacity: 48_000 * 2)
    let outputRB = FloatRingBuffer(minCapacity: 48_000 * 2)
    let micBlock48k = 480 // 10 ms @ 48 kHz
    let totalBlocks = audio48k.count / micBlock48k

    var resampleDownMs: [Double] = []
    var inferenceMs: [Double] = []
    var resampleUpMs: [Double] = []
    var endToEndChunkMs: [Double] = []
    var staging16k: [Float] = []
    staging16k.reserveCapacity(chunkSamples16k * 4)
    var enhanced48k: [Float] = []
    enhanced48k.reserveCapacity(audio48k.count)

    var stallCount = 0
    let queue = DispatchQueue(label: "swiftmic.synthetic.producer", qos: .userInteractive)
    let doneSem = DispatchSemaphore(value: 0)
    var producerFinished = false
    let stateLock = NSLock()

    let tWallStart = DispatchTime.now().uptimeNanoseconds
    queue.async {
        for blockIdx in 0..<totalBlocks {
            let start = blockIdx * micBlock48k
            let end = start + micBlock48k
            audio48k[start..<end].withUnsafeBufferPointer { slice in
                _ = inputRB.write(slice)
            }
            if pacedRealtime {
                let targetNs = tWallStart + UInt64(blockIdx + 1) * 10_000_000
                let now = DispatchTime.now().uptimeNanoseconds
                if targetNs > now {
                    usleep(useconds_t((targetNs - now) / 1000))
                }
            }
        }
        stateLock.lock()
        producerFinished = true
        stateLock.unlock()
        doneSem.signal()
    }

    var scratch48k = [Float](repeating: 0, count: micBlock48k)
    while true {
        if inputRB.availableRead >= micBlock48k {
            let got = scratch48k.withUnsafeMutableBufferPointer { inputRB.read(into: $0) }
            if got == micBlock48k {
                let t0 = DispatchTime.now().uptimeNanoseconds
                let chunk16k = try downsampler.process(scratch48k)
                let t1 = DispatchTime.now().uptimeNanoseconds
                resampleDownMs.append(Double(t1 - t0) / 1_000_000.0)
                staging16k.append(contentsOf: chunk16k)

                while staging16k.count >= chunkSamples16k {
                    let modelIn = Array(staging16k[0..<chunkSamples16k])
                    staging16k.removeFirst(chunkSamples16k)

                    let inf0 = DispatchTime.now().uptimeNanoseconds
                    let denoised16k = process16kChunk(modelIn)
                    let inf1 = DispatchTime.now().uptimeNanoseconds
                    let infElapsedMs = Double(inf1 - inf0) / 1_000_000.0
                    inferenceMs.append(infElapsedMs)

                    let up0 = DispatchTime.now().uptimeNanoseconds
                    let out48k = try upsampler.process(denoised16k)
                    let up1 = DispatchTime.now().uptimeNanoseconds
                    let upElapsedMs = Double(up1 - up0) / 1_000_000.0
                    resampleUpMs.append(upElapsedMs)

                    _ = outputRB.write(out48k)
                    let totalChunkMs = (resampleDownMs.last ?? 0) + infElapsedMs + upElapsedMs
                    endToEndChunkMs.append(totalChunkMs)
                    if pacedRealtime && totalChunkMs > frameShiftMs {
                        stallCount += 1
                    }
                }

                while outputRB.availableRead >= micBlock48k {
                    enhanced48k.append(contentsOf: outputRB.read(count: micBlock48k))
                }
            }
        } else {
            stateLock.lock()
            let isDone = producerFinished
            stateLock.unlock()
            if isDone && inputRB.availableRead < micBlock48k {
                break
            }
            usleep(250)
        }
    }
    doneSem.wait()

    if !staging16k.isEmpty {
        let out48k = try upsampler.process(process16kChunk(staging16k))
        _ = outputRB.write(out48k)
    }
    let flushed16k = flush16k()
    if !flushed16k.isEmpty {
        let out48k = try upsampler.process(flushed16k)
        _ = outputRB.write(out48k)
    }
    if outputRB.availableRead > 0 {
        enhanced48k.append(contentsOf: outputRB.read(count: outputRB.availableRead))
    }

    let tWallEnd = DispatchTime.now().uptimeNanoseconds
    let totalElapsed = Double(tWallEnd - tWallStart) / 1_000_000_000.0
    try AudioFileIO.saveMonoFloat(samples: enhanced48k, sampleRate: 48_000, to: outputWavPath)

    let e2eStats = LatencyStats.compute(from: endToEndChunkMs)
    let estimatedAudioDelayMs = frameShiftMs + 24.0 + e2eStats.p95Ms + 10.0
    let avSyncDeltaMs = estimatedAudioDelayMs - 16.7

    return PipelineReport(
        modelSampleRate: modelSR,
        frameShiftSamples: chunkSamples16k,
        frameShiftMs: frameShiftMs,
        audioDurationSec: durationSec,
        videoFramesProcessed: videoFrames,
        totalElapsedSec: totalElapsed,
        rtf: totalElapsed / max(0.001, durationSec),
        resampleDownStats: LatencyStats.compute(from: resampleDownMs),
        inferenceStats: LatencyStats.compute(from: inferenceMs),
        resampleUpStats: LatencyStats.compute(from: resampleUpMs),
        endToEndChunkStats: e2eStats,
        pacedStallCount: stallCount,
        estimatedTotalAudioDelayMs: estimatedAudioDelayMs,
        avSyncDeltaMs: avSyncDeltaMs,
        outputWavPath: outputWavPath
    )
}
