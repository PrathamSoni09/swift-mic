import AVFoundation
import Foundation

public enum ResamplerError: Error, CustomStringConvertible {
    case invalidFormat(String)
    case converterInitFailed
    case conversionFailed(String)

    public var description: String {
        switch self {
        case .invalidFormat(let msg): return "Invalid audio format: \(msg)"
        case .converterInitFailed: return "Failed to initialize AVAudioConverter"
        case .conversionFailed(let msg): return "Audio conversion failed: \(msg)"
        }
    }
}

/// Stateful streaming mono Float32 resampler backed by Apple's AVAudioConverter.
public final class StreamingResampler {
    public let inputFormat: AVAudioFormat
    public let outputFormat: AVAudioFormat
    private let converter: AVAudioConverter
    private let ratio: Double

    public init(fromSampleRate: Double, toSampleRate: Double) throws {
        guard let inFmt = AVAudioFormat(commonFormat: .pcmFormatFloat32,
                                        sampleRate: fromSampleRate,
                                        channels: 1,
                                        interleaved: false),
              let outFmt = AVAudioFormat(commonFormat: .pcmFormatFloat32,
                                         sampleRate: toSampleRate,
                                         channels: 1,
                                         interleaved: false) else {
            throw ResamplerError.invalidFormat("\(fromSampleRate) -> \(toSampleRate)")
        }
        guard let conv = AVAudioConverter(from: inFmt, to: outFmt) else {
            throw ResamplerError.converterInitFailed
        }
        conv.sampleRateConverterQuality = AVAudioQuality.medium.rawValue
        self.inputFormat = inFmt
        self.outputFormat = outFmt
        self.converter = conv
        self.ratio = toSampleRate / fromSampleRate
    }

    public func process(_ input: [Float]) throws -> [Float] {
        guard !input.isEmpty else { return [] }

        let inFrameCount = AVAudioFrameCount(input.count)
        guard let inBuffer = AVAudioPCMBuffer(pcmFormat: inputFormat, frameCapacity: inFrameCount) else {
            throw ResamplerError.conversionFailed("Failed to allocate input PCM buffer")
        }
        inBuffer.frameLength = inFrameCount
        if let dst = inBuffer.floatChannelData?[0] {
            input.withUnsafeBufferPointer { src in
                guard let base = src.baseAddress else { return }
                dst.update(from: base, count: input.count)
            }
        }

        let estimatedOut = AVAudioFrameCount(ceil(Double(input.count) * ratio)) + 32
        guard let outBuffer = AVAudioPCMBuffer(pcmFormat: outputFormat, frameCapacity: estimatedOut) else {
            throw ResamplerError.conversionFailed("Failed to allocate output PCM buffer")
        }

        var fed = false
        var convError: NSError?
        let status = converter.convert(to: outBuffer, error: &convError) { _, outStatus in
            if fed {
                outStatus.pointee = .noDataNow
                return nil
            }
            fed = true
            outStatus.pointee = .haveData
            return inBuffer
        }

        if let convError {
            throw ResamplerError.conversionFailed(convError.localizedDescription)
        }
        if status == .error {
            throw ResamplerError.conversionFailed("AVAudioConverter returned .error")
        }

        let count = Int(outBuffer.frameLength)
        guard count > 0, let channelPtr = outBuffer.floatChannelData?[0] else {
            return []
        }
        return Array(UnsafeBufferPointer(start: channelPtr, count: count))
    }

    public func reset() {
        converter.reset()
    }
}
