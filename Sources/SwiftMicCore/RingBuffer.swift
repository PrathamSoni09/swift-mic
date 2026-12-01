import CRingBuffer
import Foundation

/// Swift wrapper around the lock-free C11 SPSC ring buffer.
public final class FloatRingBuffer {
    private let raw: OpaquePointer

    public init(minCapacity: Int) {
        guard let ptr = spsc_rb_create(minCapacity) else {
            fatalError("Failed to allocate SPSCRingBuffer with capacity \(minCapacity)")
        }
        self.raw = ptr
    }

    deinit {
        spsc_rb_destroy(raw)
    }

    public func reset() {
        spsc_rb_reset(raw)
    }

    public var availableRead: Int {
        Int(spsc_rb_available_read(raw))
    }

    public var availableWrite: Int {
        Int(spsc_rb_available_write(raw))
    }

    @discardableResult
    public func write(_ samples: UnsafeBufferPointer<Float>) -> Int {
        guard let base = samples.baseAddress, !samples.isEmpty else { return 0 }
        return Int(spsc_rb_write(raw, base, samples.count))
    }

    @discardableResult
    public func write(_ array: [Float]) -> Int {
        array.withUnsafeBufferPointer { write($0) }
    }

    @discardableResult
    public func read(into buffer: UnsafeMutableBufferPointer<Float>) -> Int {
        guard let base = buffer.baseAddress, !buffer.isEmpty else { return 0 }
        return Int(spsc_rb_read(raw, base, buffer.count))
    }

    public func read(count: Int) -> [Float] {
        guard count > 0 else { return [] }
        var out = [Float](repeating: 0, count: count)
        let n = out.withUnsafeMutableBufferPointer { read(into: $0) }
        if n < count {
            out.removeLast(count - n)
        }
        return out
    }
}
