import AVFoundation
import CoreAudio
import Foundation

public struct HardwareProbeSummary {
    public let inputDeviceCount: Int
    public let outputDeviceCount: Int
    public let defaultInputName: String?
    public let defaultInputSampleRate: Double?
    public let defaultInputBufferFrames: UInt32?
    public let cameraCount: Int
    public let cameraNames: [String]
    public let micAuthStatus: AVAuthorizationStatus
    public let camAuthStatus: AVAuthorizationStatus
    public let errors: [String]
}

/// Safely queries macOS CoreAudio and AVFoundation device APIs without opening or recording hardware streams.
public enum DeviceProbe {
    public static func inspectSystemAPIs() -> HardwareProbeSummary {
        var errors: [String] = []
        let devices = fetchAudioDeviceIDs(errors: &errors)

        var inputCount = 0
        var outputCount = 0
        for id in devices {
            if hasStreams(deviceID: id, scope: kAudioDevicePropertyScopeInput) { inputCount += 1 }
            if hasStreams(deviceID: id, scope: kAudioDevicePropertyScopeOutput) { outputCount += 1 }
        }

        let defaultInputID = fetchDefaultDeviceID(selector: kAudioHardwarePropertyDefaultInputDevice, errors: &errors)
        let defaultName = defaultInputID.flatMap { fetchDeviceName(deviceID: $0, errors: &errors) }
        let defaultSR = defaultInputID.flatMap { fetchNominalSampleRate(deviceID: $0, errors: &errors) }
        let defaultBuf = defaultInputID.flatMap { fetchBufferFrameSize(deviceID: $0, errors: &errors) }

        let discovery = AVCaptureDevice.DiscoverySession(
            deviceTypes: [.builtInWideAngleCamera, .external],
            mediaType: .video,
            position: .unspecified
        )
        let camNames = discovery.devices.map { $0.localizedName }

        let micAuth = AVCaptureDevice.authorizationStatus(for: .audio)
        let camAuth = AVCaptureDevice.authorizationStatus(for: .video)

        return HardwareProbeSummary(
            inputDeviceCount: inputCount,
            outputDeviceCount: outputCount,
            defaultInputName: defaultName,
            defaultInputSampleRate: defaultSR,
            defaultInputBufferFrames: defaultBuf,
            cameraCount: camNames.count,
            cameraNames: camNames,
            micAuthStatus: micAuth,
            camAuthStatus: camAuth,
            errors: errors
        )
    }

    private static func fetchAudioDeviceIDs(errors: inout [String]) -> [AudioDeviceID] {
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDevices,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var dataSize: UInt32 = 0
        let sizeStatus = AudioObjectGetPropertyDataSize(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &dataSize)
        guard sizeStatus == noErr else {
            errors.append("AudioObjectGetPropertyDataSize(devices) failed: OSStatus \(sizeStatus)")
            return []
        }
        let count = Int(dataSize) / MemoryLayout<AudioDeviceID>.size
        guard count > 0 else { return [] }
        var ids = [AudioDeviceID](repeating: 0, count: count)
        let status = AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &dataSize, &ids)
        guard status == noErr else {
            errors.append("AudioObjectGetPropertyData(devices) failed: OSStatus \(status)")
            return []
        }
        return ids
    }

    private static func fetchDefaultDeviceID(selector: AudioObjectPropertySelector, errors: inout [String]) -> AudioDeviceID? {
        var addr = AudioObjectPropertyAddress(
            mSelector: selector,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var deviceID = AudioDeviceID(0)
        var dataSize = UInt32(MemoryLayout<AudioDeviceID>.size)
        let status = AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &dataSize, &deviceID)
        if status != noErr {
            errors.append("Default device lookup failed (selector \(selector)): OSStatus \(status)")
            return nil
        }
        if deviceID == kAudioObjectUnknown {
            errors.append("No default audio device available (kAudioObjectUnknown)")
            return nil
        }
        return deviceID
    }

    private static func hasStreams(deviceID: AudioDeviceID, scope: AudioObjectPropertyScope) -> Bool {
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyStreams,
            mScope: scope,
            mElement: kAudioObjectPropertyElementMain
        )
        var dataSize: UInt32 = 0
        let status = AudioObjectGetPropertyDataSize(deviceID, &addr, 0, nil, &dataSize)
        return status == noErr && dataSize > 0
    }

    private static func fetchDeviceName(deviceID: AudioDeviceID, errors: inout [String]) -> String? {
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioObjectPropertyName,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var name: CFString = "" as CFString
        var dataSize = UInt32(MemoryLayout<CFString>.size)
        let status = withUnsafeMutablePointer(to: &name) { ptr in
            AudioObjectGetPropertyData(deviceID, &addr, 0, nil, &dataSize, ptr)
        }
        guard status == noErr else {
            errors.append("Device name lookup failed for \(deviceID): OSStatus \(status)")
            return nil
        }
        return name as String
    }

    private static func fetchNominalSampleRate(deviceID: AudioDeviceID, errors: inout [String]) -> Double? {
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyNominalSampleRate,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var sampleRate: Float64 = 0
        var dataSize = UInt32(MemoryLayout<Float64>.size)
        let status = AudioObjectGetPropertyData(deviceID, &addr, 0, nil, &dataSize, &sampleRate)
        guard status == noErr else {
            errors.append("Sample rate lookup failed for \(deviceID): OSStatus \(status)")
            return nil
        }
        return sampleRate
    }

    private static func fetchBufferFrameSize(deviceID: AudioDeviceID, errors: inout [String]) -> UInt32? {
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyBufferFrameSize,
            mScope: kAudioDevicePropertyScopeInput,
            mElement: kAudioObjectPropertyElementMain
        )
        var frames: UInt32 = 0
        var dataSize = UInt32(MemoryLayout<UInt32>.size)
        let status = AudioObjectGetPropertyData(deviceID, &addr, 0, nil, &dataSize, &frames)
        guard status == noErr else {
            errors.append("Buffer frame size lookup failed for \(deviceID): OSStatus \(status)")
            return nil
        }
        return frames
    }
}
