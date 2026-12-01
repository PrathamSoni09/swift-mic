import AudioToolbox
import CAudioBridge
import CoreAudio
import Foundation

public struct AudioEndpointInfo: Sendable {
    public let id: AudioDeviceID
    public let uid: String
    public let name: String
    public let inputChannels: Int
    public let outputChannels: Int
    public let sampleRate: Double
    public let isAlive: Bool

    public init(id: AudioDeviceID, uid: String, name: String, inputChannels: Int, outputChannels: Int, sampleRate: Double, isAlive: Bool) {
        self.id = id
        self.uid = uid
        self.name = name
        self.inputChannels = inputChannels
        self.outputChannels = outputChannels
        self.sampleRate = sampleRate
        self.isAlive = isAlive
    }
}

public enum LiveBridgeError: Error, CustomStringConvertible {
    case osStatus(OSStatus, String)
    case deviceNotFound(String)
    case invalidConfiguration(String)

    public var description: String {
        switch self {
        case .osStatus(let s, let op): return "\(op) failed with OSStatus \(s)"
        case .deviceNotFound(let msg): return "Audio device not found: \(msg)"
        case .invalidConfiguration(let msg): return "Invalid audio configuration: \(msg)"
        }
    }
}

public enum CoreAudioRegistry {
    public static let virtualMicUID = "com.swiftmic.virtualmic.device"

    public static func allDevices() throws -> [AudioEndpointInfo] {
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDevices,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var size: UInt32 = 0
        try check(AudioObjectGetPropertyDataSize(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size), "GetDevicesSize")
        let count = Int(size) / MemoryLayout<AudioDeviceID>.size
        guard count > 0 else { return [] }
        var ids = [AudioDeviceID](repeating: 0, count: count)
        try check(AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size, &ids), "GetDevices")

        return ids.compactMap { id in
            guard let uid = stringProp(id, kAudioDevicePropertyDeviceUID),
                  let name = stringProp(id, kAudioObjectPropertyName) else { return nil }
            let inCh = channelCount(id, scope: kAudioDevicePropertyScopeInput)
            let outCh = channelCount(id, scope: kAudioDevicePropertyScopeOutput)
            let sr = float64Prop(id, kAudioDevicePropertyNominalSampleRate) ?? 0
            let alive = (uint32Prop(id, kAudioDevicePropertyDeviceIsAlive) ?? 1) != 0
            return AudioEndpointInfo(id: id, uid: uid, name: name, inputChannels: inCh, outputChannels: outCh, sampleRate: sr, isAlive: alive)
        }
    }

    public static func defaultInputDeviceID() throws -> AudioDeviceID {
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDefaultInputDevice,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var id = AudioDeviceID(kAudioObjectUnknown)
        var size = UInt32(MemoryLayout<AudioDeviceID>.size)
        try check(AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size, &id), "GetDefaultInput")
        guard id != kAudioObjectUnknown else {
            throw LiveBridgeError.deviceNotFound("No default input device (kAudioObjectUnknown)")
        }
        return id
    }

    public static func setNominalSampleRate(deviceID: AudioDeviceID, sampleRate: Double) throws {
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyNominalSampleRate,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var rate = Float64(sampleRate)
        let size = UInt32(MemoryLayout<Float64>.size)
        try check(AudioObjectSetPropertyData(deviceID, &addr, 0, nil, size, &rate), "SetNominalSampleRate(\(Int(sampleRate)))")
    }

    private static func check(_ status: OSStatus, _ op: String) throws {
        guard status == noErr else { throw LiveBridgeError.osStatus(status, op) }
    }

    private static func stringProp(_ id: AudioDeviceID, _ selector: AudioObjectPropertySelector) -> String? {
        var addr = AudioObjectPropertyAddress(mSelector: selector, mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
        var cfStr: CFString = "" as CFString
        var size = UInt32(MemoryLayout<CFString>.size)
        let status = withUnsafeMutablePointer(to: &cfStr) {
            AudioObjectGetPropertyData(id, &addr, 0, nil, &size, $0)
        }
        return status == noErr ? (cfStr as String) : nil
    }

    private static func uint32Prop(_ id: AudioDeviceID, _ selector: AudioObjectPropertySelector) -> UInt32? {
        var addr = AudioObjectPropertyAddress(mSelector: selector, mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
        var val: UInt32 = 0
        var size = UInt32(MemoryLayout<UInt32>.size)
        return AudioObjectGetPropertyData(id, &addr, 0, nil, &size, &val) == noErr ? val : nil
    }

    private static func float64Prop(_ id: AudioDeviceID, _ selector: AudioObjectPropertySelector) -> Double? {
        var addr = AudioObjectPropertyAddress(mSelector: selector, mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
        var val: Float64 = 0
        var size = UInt32(MemoryLayout<Float64>.size)
        return AudioObjectGetPropertyData(id, &addr, 0, nil, &size, &val) == noErr ? val : nil
    }

    private static func channelCount(_ id: AudioDeviceID, scope: AudioObjectPropertyScope) -> Int {
        var addr = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyStreamConfiguration, mScope: scope, mElement: kAudioObjectPropertyElementMain)
        var size: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(id, &addr, 0, nil, &size) == noErr, size > 0 else { return 0 }
        let raw = UnsafeMutableRawPointer.allocate(byteCount: Int(size), alignment: MemoryLayout<AudioBufferList>.alignment)
        defer { raw.deallocate() }
        guard AudioObjectGetPropertyData(id, &addr, 0, nil, &size, raw) == noErr else { return 0 }
        let abl = raw.assumingMemoryBound(to: AudioBufferList.self)
        let bufPtr = UnsafeMutableAudioBufferListPointer(abl)
        return bufPtr.reduce(0) { $0 + Int($1.mNumberChannels) }
    }
}

/// Dual-clock AUHAL controller bridging physical mic input -> C lock-free bridge -> Swift worker -> Virtual Mic HAL output.
public final class LiveAudioBridge {
    public static let sampleRate: Double = 48_000
    public static let maxFramesPerSlice: UInt32 = 1024

    private var ctx: OpaquePointer?
    private var inputUnit: AudioUnit?
    private var outputUnit: AudioUnit?
    public private(set) var isRunning = false

    public init() {}

    deinit {
        stop()
    }

    public func start(sourceDevice: AudioEndpointInfo, targetVirtualMic: AudioEndpointInfo, channelIndex: UInt32 = 0) throws {
        stop()

        guard sourceDevice.inputChannels >= 1 else {
            throw LiveBridgeError.invalidConfiguration("Source device '\(sourceDevice.name)' has no input channels")
        }
        guard targetVirtualMic.outputChannels >= 1 else {
            throw LiveBridgeError.invalidConfiguration("Virtual mic '\(targetVirtualMic.name)' has no output injection stream")
        }
        guard sourceDevice.id != targetVirtualMic.id else {
            throw LiveBridgeError.invalidConfiguration("Source and target audio devices must differ")
        }

        try CoreAudioRegistry.setNominalSampleRate(deviceID: targetVirtualMic.id, sampleRate: Self.sampleRate)
        if abs(sourceDevice.sampleRate - Self.sampleRate) >= 1.0 {
            try CoreAudioRegistry.setNominalSampleRate(deviceID: sourceDevice.id, sampleRate: Self.sampleRate)
        }

        guard let bridgeCtx = sm_bridge_create(
            UInt32(sourceDevice.inputChannels),
            channelIndex,
            Self.maxFramesPerSlice,
            48_000
        ) else {
            throw LiveBridgeError.invalidConfiguration("Failed to allocate CAudioBridge context")
        }
        self.ctx = bridgeCtx

        do {
            let inUnit = try createHALUnit()
            self.inputUnit = inUnit
            var enableIn: UInt32 = 1
            var disableOut: UInt32 = 0
            var srcID = sourceDevice.id
            try setProp(inUnit, kAudioOutputUnitProperty_EnableIO, kAudioUnitScope_Input, 1, &enableIn)
            try setProp(inUnit, kAudioOutputUnitProperty_EnableIO, kAudioUnitScope_Output, 0, &disableOut)
            try setProp(inUnit, kAudioOutputUnitProperty_CurrentDevice, kAudioUnitScope_Global, 0, &srcID)

            var maxFrames = Self.maxFramesPerSlice
            try setProp(inUnit, kAudioUnitProperty_MaximumFramesPerSlice, kAudioUnitScope_Global, 0, &maxFrames)

            var inStreamFmt = makeFloatASBD(channels: UInt32(sourceDevice.inputChannels))
            try setProp(inUnit, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Output, 1, &inStreamFmt)

            var inCB = AURenderCallbackStruct(inputProc: sm_bridge_input_callback, inputProcRefCon: UnsafeMutableRawPointer(bridgeCtx))
            try setProp(inUnit, kAudioOutputUnitProperty_SetInputCallback, kAudioUnitScope_Global, 0, &inCB)

            sm_bridge_attach_input_unit(bridgeCtx, inUnit)
            try check(AudioUnitInitialize(inUnit), "AudioUnitInitialize(input)")

            let outUnit = try createHALUnit()
            self.outputUnit = outUnit
            var disableIn: UInt32 = 0
            var enableOut: UInt32 = 1
            var dstID = targetVirtualMic.id
            try setProp(outUnit, kAudioOutputUnitProperty_EnableIO, kAudioUnitScope_Input, 1, &disableIn)
            try setProp(outUnit, kAudioOutputUnitProperty_EnableIO, kAudioUnitScope_Output, 0, &enableOut)
            try setProp(outUnit, kAudioOutputUnitProperty_CurrentDevice, kAudioUnitScope_Global, 0, &dstID)
            try setProp(outUnit, kAudioUnitProperty_MaximumFramesPerSlice, kAudioUnitScope_Global, 0, &maxFrames)

            var outStreamFmt = makeFloatASBD(channels: 1)
            try setProp(outUnit, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Input, 0, &outStreamFmt)

            var outCB = AURenderCallbackStruct(inputProc: sm_bridge_output_callback, inputProcRefCon: UnsafeMutableRawPointer(bridgeCtx))
            try setProp(outUnit, kAudioUnitProperty_SetRenderCallback, kAudioUnitScope_Input, 0, &outCB)

            try check(AudioUnitInitialize(outUnit), "AudioUnitInitialize(output)")
            try check(AudioOutputUnitStart(outUnit), "AudioOutputUnitStart(output)")
            try check(AudioOutputUnitStart(inUnit), "AudioOutputUnitStart(input)")
            isRunning = true
        } catch {
            stop()
            throw error
        }
    }

    public func stop() {
        isRunning = false
        if let u = inputUnit {
            AudioOutputUnitStop(u)
            AudioUnitUninitialize(u)
            AudioComponentInstanceDispose(u)
            inputUnit = nil
        }
        if let u = outputUnit {
            AudioOutputUnitStop(u)
            AudioUnitUninitialize(u)
            AudioComponentInstanceDispose(u)
            outputUnit = nil
        }
        if let c = ctx {
            sm_bridge_destroy(c)
            ctx = nil
        }
    }

    public var inputAvailableSamples: Int {
        ctx.map { Int(sm_bridge_input_available($0)) } ?? 0
    }

    public func readCaptured(_ out: UnsafeMutableBufferPointer<Float>) -> Int {
        guard let ctx, let base = out.baseAddress, !out.isEmpty else { return 0 }
        return Int(sm_bridge_read_captured(ctx, base, out.count))
    }

    @discardableResult
    public func writeProcessed(_ samples: [Float]) -> Int {
        guard let ctx, !samples.isEmpty else { return 0 }
        return samples.withUnsafeBufferPointer { ptr in
            guard let base = ptr.baseAddress else { return 0 }
            return Int(sm_bridge_write_processed(ctx, base, ptr.count))
        }
    }

    public func metrics() -> SMBridgeMetrics {
        guard let ctx else { return SMBridgeMetrics() }
        return sm_bridge_get_metrics(ctx)
    }

    private func createHALUnit() throws -> AudioUnit {
        var desc = AudioComponentDescription(
            componentType: kAudioUnitType_Output,
            componentSubType: kAudioUnitSubType_HALOutput,
            componentManufacturer: kAudioUnitManufacturer_Apple,
            componentFlags: 0,
            componentFlagsMask: 0
        )
        guard let comp = AudioComponentFindNext(nil, &desc) else {
            throw LiveBridgeError.invalidConfiguration("Could not find kAudioUnitSubType_HALOutput")
        }
        var unit: AudioUnit?
        try check(AudioComponentInstanceNew(comp, &unit), "AudioComponentInstanceNew")
        guard let u = unit else { throw LiveBridgeError.invalidConfiguration("Nil AudioUnit") }
        return u
    }

    private func makeFloatASBD(channels: UInt32) -> AudioStreamBasicDescription {
        AudioStreamBasicDescription(
            mSampleRate: Self.sampleRate,
            mFormatID: kAudioFormatLinearPCM,
            mFormatFlags: kAudioFormatFlagIsFloat | kAudioFormatFlagsNativeEndian | kAudioFormatFlagIsPacked,
            mBytesPerPacket: UInt32(MemoryLayout<Float>.size) * channels,
            mFramesPerPacket: 1,
            mBytesPerFrame: UInt32(MemoryLayout<Float>.size) * channels,
            mChannelsPerFrame: channels,
            mBitsPerChannel: 32,
            mReserved: 0
        )
    }

    private func setProp<T>(_ unit: AudioUnit, _ id: AudioUnitPropertyID, _ scope: AudioUnitScope, _ elem: AudioUnitElement, _ val: inout T) throws {
        try withUnsafePointer(to: &val) { ptr in
            try check(AudioUnitSetProperty(unit, id, scope, elem, ptr, UInt32(MemoryLayout<T>.size)), "AudioUnitSetProperty(\(id))")
        }
    }

    private func check(_ status: OSStatus, _ op: String) throws {
        guard status == noErr else { throw LiveBridgeError.osStatus(status, op) }
    }
}
