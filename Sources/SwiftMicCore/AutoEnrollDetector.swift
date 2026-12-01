import Foundation

/// Collects voiced 10 ms frames (160 samples @ 16 kHz) above an asymmetric noise floor
/// for zero-setup live auto-enrollment when the user does not supply a voice WAV file.
public final class AutoEnrollDetector {
    public static let sampleRate = 16_000
    public static let frameSamples = 160 // 10 ms
    public static let targetVoicedFrames = 300 // 3.0 seconds
    private static let minSpeechDBAboveNoise: Double = 10.0
    private static let silenceFloorDB: Double = -90.0
    private static let minFramesBeforeTrigger = 10

    private var remainder: [Float] = []
    private var framesSeen = 0
    private var noiseFloorDB: Double?
    private var voicedBuffer: [Float] = []
    public private(set) var isComplete = false

    public init() {}

    public var progressSeconds: Double {
        Double(voicedBuffer.count) / Double(Self.sampleRate)
    }

    /// Feeds 16 kHz samples. Once 3.0s of voiced speech is collected, returns the 48,000-sample enrollment array.
    public func ingest(_ samples16k: [Float]) -> [Float]? {
        guard !isComplete else { return nil }
        remainder.append(contentsOf: samples16k)

        while remainder.count >= Self.frameSamples && !isComplete {
            let frame = Array(remainder[0..<Self.frameSamples])
            remainder.removeFirst(Self.frameSamples)

            var meanSq = 0.0
            for x in frame { meanSq += Double(x) * Double(x) }
            meanSq /= Double(Self.frameSamples)
            let db = 10.0 * log10(max(meanSq, 1e-12))

            if db > Self.silenceFloorDB {
                framesSeen += 1
                if let currentFloor = noiseFloorDB {
                    if db < currentFloor {
                        // Track drops in ambient noise quickly.
                        noiseFloorDB = currentFloor + 0.25 * (db - currentFloor)
                    } else if db < currentFloor + Self.minSpeechDBAboveNoise {
                        // Only adapt upward on non-speech frames so continuous speech never drags the floor up.
                        noiseFloorDB = currentFloor + 0.02 * (db - currentFloor)
                    }
                } else {
                    noiseFloorDB = db
                }
            }

            if framesSeen >= Self.minFramesBeforeTrigger,
               let floor = noiseFloorDB,
               db >= floor + Self.minSpeechDBAboveNoise {
                voicedBuffer.append(contentsOf: frame)
                if voicedBuffer.count >= Self.targetVoicedFrames * Self.frameSamples {
                    isComplete = true
                    return Array(voicedBuffer.prefix(Self.targetVoicedFrames * Self.frameSamples))
                }
            }
        }
        return nil
    }
}
