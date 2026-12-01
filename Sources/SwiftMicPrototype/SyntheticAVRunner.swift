import Foundation
import SherpaOnnx
import SwiftMicCore

final class SyntheticAVRunner {
    private let enrollModelPath: String
    private let chunkModelPath: String
    private let numThreads: Int
    private let provider: String

    init(enrollModelPath: String, chunkModelPath: String, numThreads: Int = 4, provider: String = "cpu") {
        self.enrollModelPath = enrollModelPath
        self.chunkModelPath = chunkModelPath
        self.numThreads = numThreads
        self.provider = provider
    }

    func runSyntheticAVMeeting(
        micWavPath: String,
        voiceSamplePath: String,
        outputWavPath: String,
        pacedRealtime: Bool,
        chunkMultiplier: Int = 3
    ) throws -> PipelineReport {
        var config = sherpaOnnxOnlineSpeechDenoiserConfig(
            model: sherpaOnnxOfflineSpeechDenoiserModelConfig(
                voxlock: sherpaOnnxOfflineSpeechDenoiserVoxLockModelConfig(
                    enrollModel: enrollModelPath,
                    chunkModel: chunkModelPath,
                    voiceSample: voiceSamplePath
                ),
                numThreads: numThreads,
                provider: provider,
                debug: 0
            )
        )
        let denoiser = SherpaOnnxOnlineSpeechDenoiserWrapper(config: &config)
        let modelSR = denoiser.sampleRate
        let chunkSamples = denoiser.frameShiftInSamples * max(1, chunkMultiplier)

        return try runSyntheticMeetingPipeline(
            micWavPath: micWavPath,
            outputWavPath: outputWavPath,
            chunkSamples16k: chunkSamples,
            pacedRealtime: pacedRealtime,
            process16kChunk: { chunk in
                denoiser.run(samples: chunk, sampleRate: modelSR).samples
            },
            flush16k: {
                denoiser.flush().samples
            }
        )
    }
}
