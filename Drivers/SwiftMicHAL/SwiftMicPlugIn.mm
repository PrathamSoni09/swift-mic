#include <CoreAudio/AudioHardware.h>
#include <CoreAudio/AudioServerPlugIn.h>
#include <CoreAudio/HostTime.h>
#include <CoreFoundation/CoreFoundation.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>

namespace {

#ifndef SWIFTMIC_DEVICE_NAME
#define SWIFTMIC_DEVICE_NAME "SwiftMic Virtual Mic"
#endif

constexpr AudioObjectID kObjectID_Device = 2;
constexpr AudioObjectID kObjectID_Stream_Input = 3;
constexpr AudioObjectID kObjectID_Stream_Output = 4;

constexpr UInt32 kChannelCount = 1;
constexpr Float64 kSampleRate = 48000.0;
constexpr UInt32 kDefaultBufferFrameSize = 256;
constexpr UInt32 kMinBufferFrameSize = 64;
constexpr UInt32 kMaxBufferFrameSize = 1024;
constexpr UInt32 kInputSafetyOffsetFrames = 512; // ~10.67 ms so reader never races writer
constexpr UInt32 kZeroTimestampPeriodFrames = 16384;
constexpr UInt32 kRingCapacityFrames = 96000;

const CFStringRef kPlugInName = CFSTR("SwiftMic HAL Driver");
const CFStringRef kPlugInManufacturer = CFSTR("SwiftMic");
const CFStringRef kDeviceName = CFSTR(SWIFTMIC_DEVICE_NAME);
const CFStringRef kDeviceManufacturer = CFSTR("SwiftMic");
const CFStringRef kDeviceUID = CFSTR("com.swiftmic.virtualmic.device");
const CFStringRef kDeviceModelUID = CFSTR("com.swiftmic.virtualmic.model");
const CFStringRef kInputStreamName = CFSTR("SwiftMic Input Stream");
const CFStringRef kOutputStreamName = CFSTR("SwiftMic Output Stream");

constexpr SInt64 kUnwrittenFrame = std::numeric_limits<SInt64>::min();
static_assert(std::atomic<SInt64>::is_always_lock_free);
static_assert(std::atomic<Float32>::is_always_lock_free);

struct TimedSample {
    std::atomic<SInt64> frame{kUnwrittenFrame};
    std::atomic<Float32> value{0.0f};
};

struct DriverState {
    std::atomic<UInt32> refCount{1};
    std::mutex configMutex;
    AudioServerPlugInHostRef host = nullptr;
    UInt32 bufferFrameSize = kDefaultBufferFrameSize;
    std::atomic<UInt32> ioClients{0};
    std::atomic<UInt64> zeroTimestampSeed{1};
    std::atomic<UInt64> anchorHostTime{0};
    std::array<TimedSample, kRingCapacityFrames> ring{};
    std::atomic<UInt64> ringUnderruns{0};
};

DriverState gState;

inline bool IsPlugIn(AudioObjectID id) { return id == kAudioObjectPlugInObject; }
inline bool IsDevice(AudioObjectID id) { return id == kObjectID_Device; }
inline bool IsInputStream(AudioObjectID id) { return id == kObjectID_Stream_Input; }
inline bool IsOutputStream(AudioObjectID id) { return id == kObjectID_Stream_Output; }
inline bool IsStream(AudioObjectID id) { return IsInputStream(id) || IsOutputStream(id); }

inline bool IsGlobalScope(AudioObjectPropertyScope s) {
    return s == kAudioObjectPropertyScopeGlobal || s == kAudioObjectPropertyScopeWildcard;
}

AudioClassID ClassIDFor(AudioObjectID id) {
    if (IsPlugIn(id)) return kAudioPlugInClassID;
    if (IsDevice(id)) return kAudioDeviceClassID;
    if (IsStream(id)) return kAudioStreamClassID;
    return kAudioObjectClassID;
}

bool MatchesQualifier(AudioObjectID id, UInt32 qSize, const void* qData) {
    if (qSize == 0 || qData == nullptr) return true;
    if (qSize % sizeof(AudioClassID) != 0) return false;
    const auto* classes = reinterpret_cast<const AudioClassID*>(qData);
    const UInt32 count = qSize / sizeof(AudioClassID);
    const AudioClassID objClass = ClassIDFor(id);
    for (UInt32 i = 0; i < count; ++i) {
        if (classes[i] == kAudioObjectClassID || classes[i] == objClass) {
            return true;
        }
    }
    return false;
}

OSStatus CopyCFString(CFStringRef val, UInt32 inSize, UInt32* outSize, void* outData) {
    if (inSize < sizeof(CFStringRef) || !outData || !outSize) return kAudioHardwareBadPropertySizeError;
    *reinterpret_cast<CFStringRef*>(outData) = val;
    if (val) CFRetain(val);
    *outSize = sizeof(CFStringRef);
    return noErr;
}

OSStatus CopyUInt32(UInt32 val, UInt32 inSize, UInt32* outSize, void* outData) {
    if (inSize < sizeof(UInt32) || !outData || !outSize) return kAudioHardwareBadPropertySizeError;
    *reinterpret_cast<UInt32*>(outData) = val;
    *outSize = sizeof(UInt32);
    return noErr;
}

OSStatus CopyFloat64(Float64 val, UInt32 inSize, UInt32* outSize, void* outData) {
    if (inSize < sizeof(Float64) || !outData || !outSize) return kAudioHardwareBadPropertySizeError;
    *reinterpret_cast<Float64*>(outData) = val;
    *outSize = sizeof(Float64);
    return noErr;
}

AudioStreamBasicDescription MakeCanonicalASBD() {
    AudioStreamBasicDescription asbd{};
    asbd.mSampleRate = kSampleRate;
    asbd.mFormatID = kAudioFormatLinearPCM;
    asbd.mFormatFlags = static_cast<AudioFormatFlags>(kAudioFormatFlagIsFloat)
        | static_cast<AudioFormatFlags>(kAudioFormatFlagsNativeEndian)
        | static_cast<AudioFormatFlags>(kAudioFormatFlagIsPacked);
    asbd.mBytesPerPacket = sizeof(Float32) * kChannelCount;
    asbd.mFramesPerPacket = 1;
    asbd.mBytesPerFrame = sizeof(Float32) * kChannelCount;
    asbd.mChannelsPerFrame = kChannelCount;
    asbd.mBitsPerChannel = 32;
    return asbd;
}

void WriteRing(const Float32* src, UInt32 frameCount, SInt64 startFrame) {
    for (UInt32 i = 0; i < frameCount; ++i) {
        const SInt64 frame = startFrame + i;
        if (frame < 0) continue;
        auto& slot = gState.ring[static_cast<UInt64>(frame) % kRingCapacityFrames];
        slot.frame.store(kUnwrittenFrame, std::memory_order_release);
        slot.value.store(src[i], std::memory_order_release);
        slot.frame.store(frame, std::memory_order_release);
    }
}

void ReadRing(Float32* dst, UInt32 frameCount, SInt64 startFrame) {
    UInt64 missing = 0;
    for (UInt32 i = 0; i < frameCount; ++i) {
        const SInt64 frame = startFrame + i;
        Float32 val = 0.0f;
        bool valid = false;
        if (frame >= 0) {
            const auto& slot = gState.ring[static_cast<UInt64>(frame) % kRingCapacityFrames];
            if (slot.frame.load(std::memory_order_acquire) == frame) {
                val = slot.value.load(std::memory_order_acquire);
                valid = (slot.frame.load(std::memory_order_acquire) == frame);
            }
        }
        dst[i] = valid ? val : 0.0f;
        missing += !valid;
    }
    if (missing) gState.ringUnderruns.fetch_add(missing, std::memory_order_relaxed);
}

// Forward declarations
HRESULT SM_QueryInterface(void* inDriver, REFIID inUUID, LPVOID* outInterface);
ULONG SM_AddRef(void* inDriver);
ULONG SM_Release(void* inDriver);
OSStatus SM_Initialize(AudioServerPlugInDriverRef inDriver, AudioServerPlugInHostRef inHost);
OSStatus SM_CreateDevice(AudioServerPlugInDriverRef inDriver, CFDictionaryRef inDescription, const AudioServerPlugInClientInfo* inClientInfo, AudioObjectID* outDeviceObjectID);
OSStatus SM_DestroyDevice(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID);
OSStatus SM_AddDeviceClient(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, const AudioServerPlugInClientInfo* inClientInfo);
OSStatus SM_RemoveDeviceClient(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, const AudioServerPlugInClientInfo* inClientInfo);
OSStatus SM_PerformDeviceConfigurationChange(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, UInt64 inChangeAction, void* inChangeInfo);
OSStatus SM_AbortDeviceConfigurationChange(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, UInt64 inChangeAction, void* inChangeInfo);
Boolean SM_HasProperty(AudioServerPlugInDriverRef inDriver, AudioObjectID inObjectID, pid_t inClientProcessID, const AudioObjectPropertyAddress* inAddress);
OSStatus SM_IsPropertySettable(AudioServerPlugInDriverRef inDriver, AudioObjectID inObjectID, pid_t inClientProcessID, const AudioObjectPropertyAddress* inAddress, Boolean* outIsSettable);
OSStatus SM_GetPropertyDataSize(AudioServerPlugInDriverRef inDriver, AudioObjectID inObjectID, pid_t inClientProcessID, const AudioObjectPropertyAddress* inAddress, UInt32 inQualifierDataSize, const void* inQualifierData, UInt32* outDataSize);
OSStatus SM_GetPropertyData(AudioServerPlugInDriverRef inDriver, AudioObjectID inObjectID, pid_t inClientProcessID, const AudioObjectPropertyAddress* inAddress, UInt32 inQualifierDataSize, const void* inQualifierData, UInt32 inDataSize, UInt32* outDataSize, void* outData);
OSStatus SM_SetPropertyData(AudioServerPlugInDriverRef inDriver, AudioObjectID inObjectID, pid_t inClientProcessID, const AudioObjectPropertyAddress* inAddress, UInt32 inQualifierDataSize, const void* inQualifierData, UInt32 inDataSize, const void* inData);
OSStatus SM_StartIO(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, UInt32 inClientID);
OSStatus SM_StopIO(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, UInt32 inClientID);
OSStatus SM_GetZeroTimeStamp(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, UInt32 inClientID, Float64* outSampleTime, UInt64* outHostTime, UInt64* outSeed);
OSStatus SM_WillDoIOOperation(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, UInt32 inClientID, UInt32 inOperationID, Boolean* outWillDo, Boolean* outWillDoInPlace);
OSStatus SM_BeginIOOperation(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, UInt32 inClientID, UInt32 inOperationID, UInt32 inIOBufferFrameSize, const AudioServerPlugInIOCycleInfo* inIOCycleInfo);
OSStatus SM_DoIOOperation(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, AudioObjectID inStreamObjectID, UInt32 inClientID, UInt32 inOperationID, UInt32 inIOBufferFrameSize, const AudioServerPlugInIOCycleInfo* inIOCycleInfo, void* ioMainBuffer, void* ioSecondaryBuffer);
OSStatus SM_EndIOOperation(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, UInt32 inClientID, UInt32 inOperationID, UInt32 inIOBufferFrameSize, const AudioServerPlugInIOCycleInfo* inIOCycleInfo);

AudioServerPlugInDriverInterface gDriverInterface = {
    nullptr,
    SM_QueryInterface,
    SM_AddRef,
    SM_Release,
    SM_Initialize,
    SM_CreateDevice,
    SM_DestroyDevice,
    SM_AddDeviceClient,
    SM_RemoveDeviceClient,
    SM_PerformDeviceConfigurationChange,
    SM_AbortDeviceConfigurationChange,
    SM_HasProperty,
    SM_IsPropertySettable,
    SM_GetPropertyDataSize,
    SM_GetPropertyData,
    SM_SetPropertyData,
    SM_StartIO,
    SM_StopIO,
    SM_GetZeroTimeStamp,
    SM_WillDoIOOperation,
    SM_BeginIOOperation,
    SM_DoIOOperation,
    SM_EndIOOperation
};
AudioServerPlugInDriverInterface* gDriverInterfacePtr = &gDriverInterface;

HRESULT SM_QueryInterface(void* /*inDriver*/, REFIID inUUID, LPVOID* outInterface) {
    if (!outInterface) return E_POINTER;
    *outInterface = nullptr;

    CFUUIDRef requested = CFUUIDCreateFromUUIDBytes(nullptr, inUUID);
    if (!requested) return E_NOINTERFACE;

    CFUUIDRef iUnknown = IUnknownUUID;
    CFUUIDRef aspIface = kAudioServerPlugInDriverInterfaceUUID;
    bool matches = CFEqual(requested, iUnknown) || CFEqual(requested, aspIface);
    CFRelease(requested);

    if (matches) {
        SM_AddRef(&gDriverInterfacePtr);
        *outInterface = &gDriverInterfacePtr;
        return S_OK;
    }
    return E_NOINTERFACE;
}

ULONG SM_AddRef(void* /*inDriver*/) {
    return gState.refCount.fetch_add(1) + 1;
}

ULONG SM_Release(void* /*inDriver*/) {
    UInt32 prev = gState.refCount.load();
    while (prev > 1 && !gState.refCount.compare_exchange_weak(prev, prev - 1)) {}
    return prev > 1 ? prev - 1 : 1;
}

OSStatus SM_Initialize(AudioServerPlugInDriverRef /*inDriver*/, AudioServerPlugInHostRef inHost) {
    gState.host = inHost;
    gState.anchorHostTime.store(AudioGetCurrentHostTime());
    return noErr;
}

OSStatus SM_CreateDevice(AudioServerPlugInDriverRef, CFDictionaryRef, const AudioServerPlugInClientInfo*, AudioObjectID*) {
    return kAudioHardwareUnsupportedOperationError;
}
OSStatus SM_DestroyDevice(AudioServerPlugInDriverRef, AudioObjectID) {
    return kAudioHardwareUnsupportedOperationError;
}
OSStatus SM_AddDeviceClient(AudioServerPlugInDriverRef, AudioObjectID inDev, const AudioServerPlugInClientInfo*) {
    return IsDevice(inDev) ? static_cast<OSStatus>(noErr) : static_cast<OSStatus>(kAudioHardwareBadObjectError);
}
OSStatus SM_RemoveDeviceClient(AudioServerPlugInDriverRef, AudioObjectID inDev, const AudioServerPlugInClientInfo*) {
    return IsDevice(inDev) ? static_cast<OSStatus>(noErr) : static_cast<OSStatus>(kAudioHardwareBadObjectError);
}
OSStatus SM_PerformDeviceConfigurationChange(AudioServerPlugInDriverRef, AudioObjectID inDev, UInt64, void*) {
    return IsDevice(inDev) ? static_cast<OSStatus>(noErr) : static_cast<OSStatus>(kAudioHardwareBadObjectError);
}
OSStatus SM_AbortDeviceConfigurationChange(AudioServerPlugInDriverRef, AudioObjectID inDev, UInt64, void*) {
    return IsDevice(inDev) ? static_cast<OSStatus>(noErr) : static_cast<OSStatus>(kAudioHardwareBadObjectError);
}

Boolean SM_HasProperty(AudioServerPlugInDriverRef, AudioObjectID inObjectID, pid_t, const AudioObjectPropertyAddress* inAddress) {
    if (!inAddress) return false;

    if (IsPlugIn(inObjectID)) {
        switch (inAddress->mSelector) {
            case kAudioObjectPropertyBaseClass:
            case kAudioObjectPropertyClass:
            case kAudioObjectPropertyOwner:
            case kAudioObjectPropertyName:
            case kAudioObjectPropertyManufacturer:
            case kAudioObjectPropertyOwnedObjects:
            case kAudioPlugInPropertyDeviceList:
            case kAudioPlugInPropertyTranslateUIDToDevice:
            case kAudioPlugInPropertyResourceBundle:
                return IsGlobalScope(inAddress->mScope);
            default:
                return false;
        }
    }

    if (IsDevice(inObjectID)) {
        switch (inAddress->mSelector) {
            case kAudioObjectPropertyBaseClass:
            case kAudioObjectPropertyClass:
            case kAudioObjectPropertyOwner:
            case kAudioObjectPropertyName:
            case kAudioObjectPropertyManufacturer:
            case kAudioObjectPropertyOwnedObjects:
            case kAudioObjectPropertyControlList:
            case kAudioDevicePropertyDeviceUID:
            case kAudioDevicePropertyModelUID:
            case kAudioDevicePropertyTransportType:
            case kAudioDevicePropertyRelatedDevices:
            case kAudioDevicePropertyClockDomain:
            case kAudioDevicePropertyClockAlgorithm:
            case kAudioDevicePropertyClockIsStable:
            case kAudioDevicePropertyDeviceIsAlive:
            case kAudioDevicePropertyDeviceIsRunning:
            case kAudioDevicePropertyDeviceIsRunningSomewhere:
            case kAudioDevicePropertyDeviceCanBeDefaultDevice:
            case kAudioDevicePropertyDeviceCanBeDefaultSystemDevice:
            case kAudioDevicePropertyLatency:
            case kAudioDevicePropertySafetyOffset:
            case kAudioDevicePropertyNominalSampleRate:
            case kAudioDevicePropertyAvailableNominalSampleRates:
            case kAudioDevicePropertyZeroTimeStampPeriod:
            case kAudioDevicePropertyIsHidden:
            case kAudioDevicePropertyPreferredChannelsForStereo:
            case kAudioDevicePropertyStreams:
            case kAudioDevicePropertyStreamConfiguration:
            case kAudioDevicePropertyBufferFrameSize:
            case kAudioDevicePropertyBufferFrameSizeRange:
            case kAudioDevicePropertyUsesVariableBufferFrameSizes:
                return true;
            default:
                return false;
        }
    }

    if (IsStream(inObjectID)) {
        switch (inAddress->mSelector) {
            case kAudioObjectPropertyBaseClass:
            case kAudioObjectPropertyClass:
            case kAudioObjectPropertyOwner:
            case kAudioObjectPropertyName:
            case kAudioStreamPropertyDirection:
            case kAudioStreamPropertyTerminalType:
            case kAudioStreamPropertyStartingChannel:
            case kAudioStreamPropertyLatency:
            case kAudioStreamPropertyVirtualFormat:
            case kAudioStreamPropertyPhysicalFormat:
            case kAudioStreamPropertyAvailableVirtualFormats:
            case kAudioStreamPropertyAvailablePhysicalFormats:
                return true;
            default:
                return false;
        }
    }
    return false;
}

OSStatus SM_IsPropertySettable(AudioServerPlugInDriverRef, AudioObjectID inObjectID, pid_t, const AudioObjectPropertyAddress* inAddress, Boolean* outIsSettable) {
    if (!inAddress || !outIsSettable) return kAudioHardwareIllegalOperationError;
    *outIsSettable = false;
    if (IsDevice(inObjectID) && inAddress->mSelector == kAudioDevicePropertyBufferFrameSize) {
        *outIsSettable = true;
    } else if (IsDevice(inObjectID) && inAddress->mSelector == kAudioDevicePropertyNominalSampleRate) {
        *outIsSettable = true;
    }
    return noErr;
}

OSStatus SM_GetPropertyDataSize(AudioServerPlugInDriverRef, AudioObjectID inObjectID, pid_t, const AudioObjectPropertyAddress* inAddress, UInt32 inQualifierDataSize, const void* inQualifierData, UInt32* outDataSize) {
    if (!inAddress || !outDataSize) return kAudioHardwareIllegalOperationError;

    if (IsPlugIn(inObjectID)) {
        switch (inAddress->mSelector) {
            case kAudioObjectPropertyBaseClass:
            case kAudioObjectPropertyClass:
            case kAudioObjectPropertyOwner:
                *outDataSize = sizeof(UInt32);
                return noErr;
            case kAudioObjectPropertyName:
            case kAudioObjectPropertyManufacturer:
            case kAudioPlugInPropertyResourceBundle:
                *outDataSize = sizeof(CFStringRef);
                return noErr;
            case kAudioObjectPropertyOwnedObjects:
                *outDataSize = MatchesQualifier(kObjectID_Device, inQualifierDataSize, inQualifierData) ? sizeof(AudioObjectID) : 0;
                return noErr;
            case kAudioPlugInPropertyDeviceList:
            case kAudioPlugInPropertyTranslateUIDToDevice:
                *outDataSize = sizeof(AudioObjectID);
                return noErr;
            default:
                return kAudioHardwareUnknownPropertyError;
        }
    }

    if (IsDevice(inObjectID)) {
        switch (inAddress->mSelector) {
            case kAudioObjectPropertyBaseClass:
            case kAudioObjectPropertyClass:
            case kAudioObjectPropertyOwner:
            case kAudioDevicePropertyTransportType:
            case kAudioDevicePropertyClockDomain:
            case kAudioDevicePropertyClockAlgorithm:
            case kAudioDevicePropertyClockIsStable:
            case kAudioDevicePropertyDeviceIsAlive:
            case kAudioDevicePropertyDeviceIsRunning:
            case kAudioDevicePropertyDeviceIsRunningSomewhere:
            case kAudioDevicePropertyDeviceCanBeDefaultDevice:
            case kAudioDevicePropertyDeviceCanBeDefaultSystemDevice:
            case kAudioDevicePropertyLatency:
            case kAudioDevicePropertySafetyOffset:
            case kAudioDevicePropertyZeroTimeStampPeriod:
            case kAudioDevicePropertyIsHidden:
            case kAudioDevicePropertyBufferFrameSize:
            case kAudioDevicePropertyUsesVariableBufferFrameSizes:
                *outDataSize = sizeof(UInt32);
                return noErr;
            case kAudioObjectPropertyName:
            case kAudioObjectPropertyManufacturer:
            case kAudioDevicePropertyDeviceUID:
            case kAudioDevicePropertyModelUID:
                *outDataSize = sizeof(CFStringRef);
                return noErr;
            case kAudioDevicePropertyNominalSampleRate:
                *outDataSize = sizeof(Float64);
                return noErr;
            case kAudioDevicePropertyAvailableNominalSampleRates:
            case kAudioDevicePropertyBufferFrameSizeRange:
                *outDataSize = sizeof(AudioValueRange);
                return noErr;
            case kAudioDevicePropertyPreferredChannelsForStereo:
                *outDataSize = sizeof(UInt32) * 2;
                return noErr;
            case kAudioDevicePropertyRelatedDevices:
                *outDataSize = sizeof(AudioObjectID);
                return noErr;
            case kAudioObjectPropertyControlList:
                *outDataSize = 0;
                return noErr;
            case kAudioObjectPropertyOwnedObjects: {
                UInt32 count = 0;
                if (inAddress->mScope == kAudioObjectPropertyScopeInput) {
                    if (MatchesQualifier(kObjectID_Stream_Input, inQualifierDataSize, inQualifierData)) count = 1;
                } else if (inAddress->mScope == kAudioObjectPropertyScopeOutput) {
                    if (MatchesQualifier(kObjectID_Stream_Output, inQualifierDataSize, inQualifierData)) count = 1;
                } else {
                    if (MatchesQualifier(kObjectID_Stream_Input, inQualifierDataSize, inQualifierData)) ++count;
                    if (MatchesQualifier(kObjectID_Stream_Output, inQualifierDataSize, inQualifierData)) ++count;
                }
                *outDataSize = count * sizeof(AudioObjectID);
                return noErr;
            }
            case kAudioDevicePropertyStreams:
                *outDataSize = IsGlobalScope(inAddress->mScope) ? sizeof(AudioObjectID) * 2 : sizeof(AudioObjectID);
                return noErr;
            case kAudioDevicePropertyStreamConfiguration: {
                if (inAddress->mScope == kAudioObjectPropertyScopeInput || inAddress->mScope == kAudioObjectPropertyScopeOutput) {
                    *outDataSize = offsetof(AudioBufferList, mBuffers) + sizeof(AudioBuffer);
                } else {
                    *outDataSize = offsetof(AudioBufferList, mBuffers);
                }
                return noErr;
            }
            default:
                return kAudioHardwareUnknownPropertyError;
        }
    }

    if (IsStream(inObjectID)) {
        switch (inAddress->mSelector) {
            case kAudioObjectPropertyBaseClass:
            case kAudioObjectPropertyClass:
            case kAudioObjectPropertyOwner:
            case kAudioStreamPropertyDirection:
            case kAudioStreamPropertyTerminalType:
            case kAudioStreamPropertyStartingChannel:
            case kAudioStreamPropertyLatency:
                *outDataSize = sizeof(UInt32);
                return noErr;
            case kAudioObjectPropertyName:
                *outDataSize = sizeof(CFStringRef);
                return noErr;
            case kAudioStreamPropertyVirtualFormat:
            case kAudioStreamPropertyPhysicalFormat:
                *outDataSize = sizeof(AudioStreamBasicDescription);
                return noErr;
            case kAudioStreamPropertyAvailableVirtualFormats:
            case kAudioStreamPropertyAvailablePhysicalFormats:
                *outDataSize = sizeof(AudioStreamRangedDescription);
                return noErr;
            default:
                return kAudioHardwareUnknownPropertyError;
        }
    }

    return kAudioHardwareBadObjectError;
}

OSStatus SM_GetPropertyData(AudioServerPlugInDriverRef, AudioObjectID inObjectID, pid_t, const AudioObjectPropertyAddress* inAddress, UInt32 inQualifierDataSize, const void* inQualifierData, UInt32 inDataSize, UInt32* outDataSize, void* outData) {
    if (!inAddress || !outDataSize || !outData) return kAudioHardwareIllegalOperationError;

    if (IsPlugIn(inObjectID)) {
        switch (inAddress->mSelector) {
            case kAudioObjectPropertyBaseClass:
                return CopyUInt32(kAudioObjectClassID, inDataSize, outDataSize, outData);
            case kAudioObjectPropertyClass:
                return CopyUInt32(kAudioPlugInClassID, inDataSize, outDataSize, outData);
            case kAudioObjectPropertyOwner:
                return CopyUInt32(kAudioObjectUnknown, inDataSize, outDataSize, outData);
            case kAudioObjectPropertyName:
                return CopyCFString(kPlugInName, inDataSize, outDataSize, outData);
            case kAudioObjectPropertyManufacturer:
                return CopyCFString(kPlugInManufacturer, inDataSize, outDataSize, outData);
            case kAudioPlugInPropertyResourceBundle:
                return CopyCFString(CFSTR(""), inDataSize, outDataSize, outData);
            case kAudioObjectPropertyOwnedObjects:
                if (!MatchesQualifier(kObjectID_Device, inQualifierDataSize, inQualifierData)) {
                    *outDataSize = 0;
                    return noErr;
                }
                [[fallthrough]];
            case kAudioPlugInPropertyDeviceList:
                if (inDataSize < sizeof(AudioObjectID)) return kAudioHardwareBadPropertySizeError;
                *reinterpret_cast<AudioObjectID*>(outData) = kObjectID_Device;
                *outDataSize = sizeof(AudioObjectID);
                return noErr;
            case kAudioPlugInPropertyTranslateUIDToDevice: {
                if (inDataSize < sizeof(AudioObjectID) || inQualifierDataSize < sizeof(CFStringRef) || !inQualifierData) {
                    return kAudioHardwareBadPropertySizeError;
                }
                CFStringRef uid = *reinterpret_cast<const CFStringRef*>(inQualifierData);
                *reinterpret_cast<AudioObjectID*>(outData) = (uid && CFEqual(uid, kDeviceUID)) ? kObjectID_Device : kAudioObjectUnknown;
                *outDataSize = sizeof(AudioObjectID);
                return noErr;
            }
            default:
                return kAudioHardwareUnknownPropertyError;
        }
    }

    if (IsDevice(inObjectID)) {
        std::lock_guard<std::mutex> lock(gState.configMutex);
        switch (inAddress->mSelector) {
            case kAudioObjectPropertyBaseClass:
                return CopyUInt32(kAudioObjectClassID, inDataSize, outDataSize, outData);
            case kAudioObjectPropertyClass:
                return CopyUInt32(kAudioDeviceClassID, inDataSize, outDataSize, outData);
            case kAudioObjectPropertyOwner:
                return CopyUInt32(kAudioObjectPlugInObject, inDataSize, outDataSize, outData);
            case kAudioObjectPropertyName:
                return CopyCFString(kDeviceName, inDataSize, outDataSize, outData);
            case kAudioObjectPropertyManufacturer:
                return CopyCFString(kDeviceManufacturer, inDataSize, outDataSize, outData);
            case kAudioDevicePropertyDeviceUID:
                return CopyCFString(kDeviceUID, inDataSize, outDataSize, outData);
            case kAudioDevicePropertyModelUID:
                return CopyCFString(kDeviceModelUID, inDataSize, outDataSize, outData);
            case kAudioDevicePropertyTransportType:
                return CopyUInt32(kAudioDeviceTransportTypeVirtual, inDataSize, outDataSize, outData);
            case kAudioDevicePropertyRelatedDevices:
                if (inDataSize < sizeof(AudioObjectID)) return kAudioHardwareBadPropertySizeError;
                *reinterpret_cast<AudioObjectID*>(outData) = kObjectID_Device;
                *outDataSize = sizeof(AudioObjectID);
                return noErr;
            case kAudioDevicePropertyClockDomain:
                return CopyUInt32(0, inDataSize, outDataSize, outData);
            case kAudioDevicePropertyClockAlgorithm:
                return CopyUInt32(kAudioDeviceClockAlgorithmSimpleIIR, inDataSize, outDataSize, outData);
            case kAudioDevicePropertyClockIsStable:
            case kAudioDevicePropertyDeviceIsAlive:
                return CopyUInt32(1, inDataSize, outDataSize, outData);
            case kAudioDevicePropertyDeviceIsRunning:
            case kAudioDevicePropertyDeviceIsRunningSomewhere:
                return CopyUInt32(gState.ioClients.load() > 0 ? 1 : 0, inDataSize, outDataSize, outData);
            case kAudioDevicePropertyDeviceCanBeDefaultDevice:
                // Allow as default Microphone (Input), never auto-route as system Output speakers.
                return CopyUInt32(inAddress->mScope == kAudioObjectPropertyScopeInput ? 1 : 0, inDataSize, outDataSize, outData);
            case kAudioDevicePropertyDeviceCanBeDefaultSystemDevice:
                return CopyUInt32(0, inDataSize, outDataSize, outData);
            case kAudioDevicePropertyLatency:
                return CopyUInt32(0, inDataSize, outDataSize, outData);
            case kAudioDevicePropertySafetyOffset:
                return CopyUInt32(inAddress->mScope == kAudioObjectPropertyScopeInput ? kInputSafetyOffsetFrames : 0, inDataSize, outDataSize, outData);
            case kAudioDevicePropertyNominalSampleRate:
                return CopyFloat64(kSampleRate, inDataSize, outDataSize, outData);
            case kAudioDevicePropertyZeroTimeStampPeriod:
                return CopyUInt32(kZeroTimestampPeriodFrames, inDataSize, outDataSize, outData);
            case kAudioDevicePropertyAvailableNominalSampleRates: {
                if (inDataSize < sizeof(AudioValueRange)) return kAudioHardwareBadPropertySizeError;
                auto* r = reinterpret_cast<AudioValueRange*>(outData);
                r->mMinimum = kSampleRate;
                r->mMaximum = kSampleRate;
                *outDataSize = sizeof(AudioValueRange);
                return noErr;
            }
            case kAudioDevicePropertyBufferFrameSize:
                return CopyUInt32(gState.bufferFrameSize, inDataSize, outDataSize, outData);
            case kAudioDevicePropertyBufferFrameSizeRange: {
                if (inDataSize < sizeof(AudioValueRange)) return kAudioHardwareBadPropertySizeError;
                auto* r = reinterpret_cast<AudioValueRange*>(outData);
                r->mMinimum = kMinBufferFrameSize;
                r->mMaximum = kMaxBufferFrameSize;
                *outDataSize = sizeof(AudioValueRange);
                return noErr;
            }
            case kAudioDevicePropertyUsesVariableBufferFrameSizes:
            case kAudioDevicePropertyIsHidden:
                return CopyUInt32(0, inDataSize, outDataSize, outData);
            case kAudioObjectPropertyControlList:
                *outDataSize = 0;
                return noErr;
            case kAudioDevicePropertyPreferredChannelsForStereo: {
                if (inDataSize < sizeof(UInt32) * 2) return kAudioHardwareBadPropertySizeError;
                auto* ch = reinterpret_cast<UInt32*>(outData);
                ch[0] = 1;
                ch[1] = 1;
                *outDataSize = sizeof(UInt32) * 2;
                return noErr;
            }
            case kAudioObjectPropertyOwnedObjects:
            case kAudioDevicePropertyStreams: {
                AudioObjectID list[2] = {};
                UInt32 count = 0;
                if (inAddress->mScope == kAudioObjectPropertyScopeInput) {
                    if (inAddress->mSelector == kAudioDevicePropertyStreams || MatchesQualifier(kObjectID_Stream_Input, inQualifierDataSize, inQualifierData)) {
                        list[count++] = kObjectID_Stream_Input;
                    }
                } else if (inAddress->mScope == kAudioObjectPropertyScopeOutput) {
                    if (inAddress->mSelector == kAudioDevicePropertyStreams || MatchesQualifier(kObjectID_Stream_Output, inQualifierDataSize, inQualifierData)) {
                        list[count++] = kObjectID_Stream_Output;
                    }
                } else {
                    if (inAddress->mSelector == kAudioDevicePropertyStreams || MatchesQualifier(kObjectID_Stream_Input, inQualifierDataSize, inQualifierData)) {
                        list[count++] = kObjectID_Stream_Input;
                    }
                    if (inAddress->mSelector == kAudioDevicePropertyStreams || MatchesQualifier(kObjectID_Stream_Output, inQualifierDataSize, inQualifierData)) {
                        list[count++] = kObjectID_Stream_Output;
                    }
                }
                const UInt32 bytes = count * sizeof(AudioObjectID);
                if (inDataSize < bytes) return kAudioHardwareBadPropertySizeError;
                if (bytes > 0) std::memcpy(outData, list, bytes);
                *outDataSize = bytes;
                return noErr;
            }
            case kAudioDevicePropertyStreamConfiguration: {
                if (inAddress->mScope == kAudioObjectPropertyScopeInput || inAddress->mScope == kAudioObjectPropertyScopeOutput) {
                    const UInt32 needed = offsetof(AudioBufferList, mBuffers) + sizeof(AudioBuffer);
                    if (inDataSize < needed) return kAudioHardwareBadPropertySizeError;
                    auto* abl = reinterpret_cast<AudioBufferList*>(outData);
                    abl->mNumberBuffers = 1;
                    abl->mBuffers[0].mNumberChannels = kChannelCount;
                    abl->mBuffers[0].mDataByteSize = gState.bufferFrameSize * sizeof(Float32) * kChannelCount;
                    abl->mBuffers[0].mData = nullptr;
                    *outDataSize = needed;
                } else {
                    const UInt32 needed = offsetof(AudioBufferList, mBuffers);
                    if (inDataSize < needed) return kAudioHardwareBadPropertySizeError;
                    auto* abl = reinterpret_cast<AudioBufferList*>(outData);
                    abl->mNumberBuffers = 0;
                    *outDataSize = needed;
                }
                return noErr;
            }
            default:
                return kAudioHardwareUnknownPropertyError;
        }
    }

    if (IsStream(inObjectID)) {
        const bool isIn = IsInputStream(inObjectID);
        switch (inAddress->mSelector) {
            case kAudioObjectPropertyBaseClass:
                return CopyUInt32(kAudioObjectClassID, inDataSize, outDataSize, outData);
            case kAudioObjectPropertyClass:
                return CopyUInt32(kAudioStreamClassID, inDataSize, outDataSize, outData);
            case kAudioObjectPropertyOwner:
                return CopyUInt32(kObjectID_Device, inDataSize, outDataSize, outData);
            case kAudioObjectPropertyName:
                return CopyCFString(isIn ? kInputStreamName : kOutputStreamName, inDataSize, outDataSize, outData);
            case kAudioStreamPropertyDirection:
                return CopyUInt32(isIn ? 1 : 0, inDataSize, outDataSize, outData);
            case kAudioStreamPropertyTerminalType:
                return CopyUInt32(isIn ? kAudioStreamTerminalTypeMicrophone : kAudioStreamTerminalTypeLine, inDataSize, outDataSize, outData);
            case kAudioStreamPropertyStartingChannel:
                return CopyUInt32(1, inDataSize, outDataSize, outData);
            case kAudioStreamPropertyLatency:
                return CopyUInt32(0, inDataSize, outDataSize, outData);
            case kAudioStreamPropertyVirtualFormat:
            case kAudioStreamPropertyPhysicalFormat: {
                if (inDataSize < sizeof(AudioStreamBasicDescription)) return kAudioHardwareBadPropertySizeError;
                *reinterpret_cast<AudioStreamBasicDescription*>(outData) = MakeCanonicalASBD();
                *outDataSize = sizeof(AudioStreamBasicDescription);
                return noErr;
            }
            case kAudioStreamPropertyAvailableVirtualFormats:
            case kAudioStreamPropertyAvailablePhysicalFormats: {
                if (inDataSize < sizeof(AudioStreamRangedDescription)) return kAudioHardwareBadPropertySizeError;
                auto* desc = reinterpret_cast<AudioStreamRangedDescription*>(outData);
                desc->mFormat = MakeCanonicalASBD();
                desc->mSampleRateRange.mMinimum = kSampleRate;
                desc->mSampleRateRange.mMaximum = kSampleRate;
                *outDataSize = sizeof(AudioStreamRangedDescription);
                return noErr;
            }
            default:
                return kAudioHardwareUnknownPropertyError;
        }
    }

    return kAudioHardwareBadObjectError;
}

OSStatus SM_SetPropertyData(AudioServerPlugInDriverRef, AudioObjectID inObjectID, pid_t, const AudioObjectPropertyAddress* inAddress, UInt32, const void*, UInt32 inDataSize, const void* inData) {
    if (!inAddress || !inData) return kAudioHardwareIllegalOperationError;
    if (!IsDevice(inObjectID)) return kAudioHardwareBadObjectError;

    if (inAddress->mSelector == kAudioDevicePropertyNominalSampleRate) {
        if (inDataSize < sizeof(Float64)) return kAudioHardwareBadPropertySizeError;
        Float64 req = *reinterpret_cast<const Float64*>(inData);
        return (req == kSampleRate) ? static_cast<OSStatus>(noErr) : static_cast<OSStatus>(kAudioHardwareIllegalOperationError);
    }

    if (inAddress->mSelector == kAudioDevicePropertyBufferFrameSize) {
        if (inDataSize < sizeof(UInt32)) return kAudioHardwareBadPropertySizeError;
        UInt32 req = *reinterpret_cast<const UInt32*>(inData);
        if (req < kMinBufferFrameSize || req > kMaxBufferFrameSize) return kAudioHardwareIllegalOperationError;
        {
            std::lock_guard<std::mutex> lock(gState.configMutex);
            if (gState.bufferFrameSize == req) return noErr;
            gState.bufferFrameSize = req;
        }
        if (gState.host && gState.host->PropertiesChanged) {
            AudioObjectPropertyAddress changed{kAudioDevicePropertyBufferFrameSize, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain};
            gState.host->PropertiesChanged(gState.host, kObjectID_Device, 1, &changed);
        }
        return noErr;
    }

    return kAudioHardwareUnknownPropertyError;
}

OSStatus SM_StartIO(AudioServerPlugInDriverRef, AudioObjectID inDev, UInt32) {
    if (!IsDevice(inDev)) return kAudioHardwareBadObjectError;
    gState.ioClients.fetch_add(1);
    return noErr;
}

OSStatus SM_StopIO(AudioServerPlugInDriverRef, AudioObjectID inDev, UInt32) {
    if (!IsDevice(inDev)) return kAudioHardwareBadObjectError;
    UInt32 c = gState.ioClients.load();
    while (c > 0 && !gState.ioClients.compare_exchange_weak(c, c - 1)) {}
    return noErr;
}

OSStatus SM_GetZeroTimeStamp(AudioServerPlugInDriverRef, AudioObjectID inDev, UInt32, Float64* outSampleTime, UInt64* outHostTime, UInt64* outSeed) {
    if (!IsDevice(inDev) || !outSampleTime || !outHostTime || !outSeed) return kAudioHardwareIllegalOperationError;

    const UInt64 now = AudioGetCurrentHostTime();
    const UInt64 anchor = gState.anchorHostTime.load();
    const Float64 freq = AudioGetHostClockFrequency();
    const Float64 elapsedSec = static_cast<Float64>(now - anchor) / freq;
    const UInt64 elapsedFrames = static_cast<UInt64>(std::max<Float64>(0.0, std::floor(elapsedSec * kSampleRate)));
    const UInt64 periods = elapsedFrames / static_cast<UInt64>(kZeroTimestampPeriodFrames);
    const UInt64 quantized = periods * static_cast<UInt64>(kZeroTimestampPeriodFrames);

    *outSampleTime = static_cast<Float64>(quantized);
    *outHostTime = anchor + static_cast<UInt64>((static_cast<Float64>(quantized) / kSampleRate) * freq);
    *outSeed = gState.zeroTimestampSeed.load();
    return noErr;
}

OSStatus SM_WillDoIOOperation(AudioServerPlugInDriverRef, AudioObjectID inDev, UInt32, UInt32 inOp, Boolean* outWillDo, Boolean* outInPlace) {
    if (!IsDevice(inDev) || !outWillDo || !outInPlace) return kAudioHardwareIllegalOperationError;
    *outWillDo = (inOp == kAudioServerPlugInIOOperationReadInput || inOp == kAudioServerPlugInIOOperationWriteMix);
    *outInPlace = true;
    return noErr;
}

OSStatus SM_BeginIOOperation(AudioServerPlugInDriverRef, AudioObjectID inDev, UInt32, UInt32, UInt32, const AudioServerPlugInIOCycleInfo*) {
    return IsDevice(inDev) ? static_cast<OSStatus>(noErr) : static_cast<OSStatus>(kAudioHardwareBadObjectError);
}

OSStatus SM_DoIOOperation(AudioServerPlugInDriverRef, AudioObjectID inDev, AudioObjectID inStream, UInt32, UInt32 inOp, UInt32 inFrames, const AudioServerPlugInIOCycleInfo* inCycle, void* ioMainBuffer, void*) {
    if (!IsDevice(inDev)) return kAudioHardwareBadObjectError;
    if (!ioMainBuffer || inFrames == 0) return noErr;
    if (!inCycle || inFrames > kRingCapacityFrames) return kAudioHardwareIllegalOperationError;

    auto* buf = reinterpret_cast<Float32*>(ioMainBuffer);
    const Float64 sampleTime = (inOp == kAudioServerPlugInIOOperationWriteMix)
        ? inCycle->mOutputTime.mSampleTime
        : inCycle->mInputTime.mSampleTime;
    if (!std::isfinite(sampleTime) || std::abs(sampleTime) > 9.0e15) {
        return kAudioHardwareIllegalOperationError;
    }
    const SInt64 startFrame = static_cast<SInt64>(std::llround(sampleTime));

    if (inOp == kAudioServerPlugInIOOperationWriteMix && IsOutputStream(inStream)) {
        WriteRing(buf, inFrames, startFrame);
    } else if (inOp == kAudioServerPlugInIOOperationReadInput && IsInputStream(inStream)) {
        ReadRing(buf, inFrames, startFrame);
    }
    return noErr;
}

OSStatus SM_EndIOOperation(AudioServerPlugInDriverRef, AudioObjectID inDev, UInt32, UInt32, UInt32, const AudioServerPlugInIOCycleInfo*) {
    return IsDevice(inDev) ? static_cast<OSStatus>(noErr) : static_cast<OSStatus>(kAudioHardwareBadObjectError);
}

}  // namespace

extern "C" void* SwiftMicPlugInFactory(CFAllocatorRef /*inAllocator*/, CFUUIDRef inRequestedTypeUUID) {
    if (!inRequestedTypeUUID || !CFEqual(inRequestedTypeUUID, kAudioServerPlugInTypeUUID)) {
        return nullptr;
    }
    SM_AddRef(&gDriverInterfacePtr);
    return &gDriverInterfacePtr;
}
