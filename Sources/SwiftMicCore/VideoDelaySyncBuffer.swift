import CoreMedia
import CoreVideo
import Foundation

public struct TimestampedVideoFrame {
    public let captureTimestampMs: Double
    public let pixelBuffer: CVPixelBuffer

    public init(captureTimestampMs: Double, pixelBuffer: CVPixelBuffer) {
        self.captureTimestampMs = captureTimestampMs
        self.pixelBuffer = pixelBuffer
    }
}

/// Bounded timestamped video frame buffer for adaptive A/V lip-sync delay compensation.
/// When audio pipeline delay exceeds the ITU-R BT.1359 comfort budget, incoming camera frames
/// are held until `nowMs - captureTimestampMs >= targetDelayMs` before presentation.
public final class VideoDelaySyncBuffer {
    private var queue: [TimestampedVideoFrame] = []
    private let maxBufferedFrames: Int
    private let lock = NSLock()

    public init(maxBufferedFrames: Int = 30) {
        self.maxBufferedFrames = max(1, maxBufferedFrames)
    }

    public func push(_ frame: TimestampedVideoFrame) {
        lock.lock()
        defer { lock.unlock() }
        if queue.count >= maxBufferedFrames {
            // Drop oldest frame to bound memory and prevent unbounded lag growth.
            queue.removeFirst()
        }
        queue.append(frame)
    }

    /// Pops the newest frame whose age is at least `targetDelayMs`, dropping superseded older frames.
    public func popReadyFrame(nowMs: Double, targetDelayMs: Double) -> TimestampedVideoFrame? {
        lock.lock()
        defer { lock.unlock() }
        var readyIndex: Int?
        for (idx, frame) in queue.enumerated() {
            if nowMs - frame.captureTimestampMs >= targetDelayMs {
                readyIndex = idx
            } else {
                break
            }
        }
        guard let idx = readyIndex else { return nil }
        let selected = queue[idx]
        queue.removeFirst(idx + 1)
        return selected
    }

    public var bufferedCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return queue.count
    }

    public func clear() {
        lock.lock()
        defer { lock.unlock() }
        queue.removeAll()
    }
}
