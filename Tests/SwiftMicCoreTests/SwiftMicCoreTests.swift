import CAudioBridge
import CoreVideo
import Foundation
import SwiftMicCore
import XCTest

final class SwiftMicCoreTests: XCTestCase {
    func testRingBufferWraparoundIntegrity() {
        let rb = FloatRingBuffer(minCapacity: 100) // rounds up to 128
        let chunkA = (0..<90).map { Float($0) }
        XCTAssertEqual(rb.write(chunkA), 90)
        XCTAssertEqual(rb.availableRead, 90)

        let readA = rb.read(count: 60)
        XCTAssertEqual(readA, Array(chunkA[0..<60]))
        XCTAssertEqual(rb.availableRead, 30)

        // Force wraparound across 128-element boundary
        let chunkB = (1000..<1090).map { Float($0) }
        XCTAssertEqual(rb.write(chunkB), 90)
        XCTAssertEqual(rb.availableRead, 120)

        let readRest = rb.read(count: 120)
        XCTAssertEqual(readRest, Array(chunkA[60..<90]) + chunkB)
        XCTAssertEqual(rb.availableRead, 0)
    }

    func testStreamingResamplerRoundTripLength() throws {
        let down = try StreamingResampler(fromSampleRate: 48_000, toSampleRate: 16_000)
        let up = try StreamingResampler(fromSampleRate: 16_000, toSampleRate: 48_000)

        var total16k = 0
        var total48k = 0
        for _ in 0..<50 {
            let block48k = [Float](repeating: 0.05, count: 480) // 10 ms
            let chunk16k = try down.process(block48k)
            total16k += chunk16k.count
            let back48k = try up.process(chunk16k)
            total48k += back48k.count
        }
        // Expect ~8000 samples @ 16kHz and ~24000 samples @ 48kHz for 500 ms input
        XCTAssertTrue((7900...8050).contains(total16k), "Unexpected 16k count: \(total16k)")
        XCTAssertTrue((23700...24150).contains(total48k), "Unexpected 48k count: \(total48k)")
    }

    func testDeviceProbeDoesNotCrash() {
        let summary = DeviceProbe.inspectSystemAPIs()
        XCTAssertGreaterThanOrEqual(summary.inputDeviceCount, 0)
        XCTAssertGreaterThanOrEqual(summary.outputDeviceCount, 0)
        XCTAssertGreaterThanOrEqual(summary.cameraCount, 0)
    }

    func testVideoDelaySyncBufferAlignment() throws {
        let syncBuf = VideoDelaySyncBuffer(maxBufferedFrames: 16)
        var pb: CVPixelBuffer?
        let status = CVPixelBufferCreate(kCFAllocatorDefault, 64, 64, kCVPixelFormatType_32BGRA, nil, &pb)
        XCTAssertEqual(status, kCVReturnSuccess)
        let pixelBuffer = try XCTUnwrap(pb)

        // Feed 30 fps frames at 0, 33.3, 66.7, 100.0 ms with a 60 ms sync delay target
        syncBuf.push(TimestampedVideoFrame(captureTimestampMs: 0.0, pixelBuffer: pixelBuffer))
        XCTAssertNil(syncBuf.popReadyFrame(nowMs: 33.3, targetDelayMs: 60.0))

        syncBuf.push(TimestampedVideoFrame(captureTimestampMs: 33.3, pixelBuffer: pixelBuffer))
        let f1 = syncBuf.popReadyFrame(nowMs: 66.7, targetDelayMs: 60.0)
        XCTAssertEqual(f1?.captureTimestampMs, 0.0)

        syncBuf.push(TimestampedVideoFrame(captureTimestampMs: 66.7, pixelBuffer: pixelBuffer))
        let f2 = syncBuf.popReadyFrame(nowMs: 100.0, targetDelayMs: 60.0)
        XCTAssertEqual(f2?.captureTimestampMs, 33.3)
    }

    func testCAudioBridgeLoopbackAndDriftTrim() {
        guard let ctx = sm_bridge_create(2, 0, 512, 8192) else {
            return XCTFail("sm_bridge_create returned nil")
        }
        defer { sm_bridge_destroy(ctx) }

        let tx = (0..<480).map { Float($0) * 0.001 }
        let written = tx.withUnsafeBufferPointer { ptr in
            sm_bridge_write_processed(ctx, ptr.baseAddress!, ptr.count)
        }
        XCTAssertEqual(written, 480)
        XCTAssertEqual(sm_bridge_output_available(ctx), 480)

        var rx = [Float](repeating: 0, count: 480)
        var flags = AudioUnitRenderActionFlags()
        var ts = AudioTimeStamp()
        let status = rx.withUnsafeMutableBytes { rawBuf -> OSStatus in
            var abl = AudioBufferList(
                mNumberBuffers: 1,
                mBuffers: AudioBuffer(mNumberChannels: 1, mDataByteSize: UInt32(480 * 4), mData: rawBuf.baseAddress)
            )
            return sm_bridge_output_callback(UnsafeMutableRawPointer(ctx), &flags, &ts, 0, 480, &abl)
        }
        XCTAssertEqual(status, noErr)
        XCTAssertEqual(rx, tx)
    }

    func testAutoEnrollDetectorCollectsThreeSecondsOfSpeech() {
        let detector = AutoEnrollDetector()
        // Feed 0.5s quiet noise floor (-60 dBFS)
        let quiet = [Float](repeating: 0.001, count: 160)
        for _ in 0..<50 {
            XCTAssertNil(detector.ingest(quiet))
        }
        // Feed 3.0s speech-level signal (-20 dBFS, well above +10 dB noise floor)
        let speech = (0..<160).map { 0.1 * sinf(Float($0) * 0.15) }
        var enrolled: [Float]?
        for _ in 0..<305 {
            if let res = detector.ingest(speech) {
                enrolled = res
                break
            }
        }
        XCTAssertTrue(detector.isComplete)
        XCTAssertEqual(enrolled?.count, 48_000)
    }
}
