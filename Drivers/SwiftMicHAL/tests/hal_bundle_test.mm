#include <CoreAudio/AudioServerPlugIn.h>
#include <CoreAudio/HostTime.h>
#include <CoreFoundation/CoreFoundation.h>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <dlfcn.h>
#include <vector>

using FactoryFn = void* (*)(CFAllocatorRef, CFUUIDRef);

static OSStatus DummySetStorage(AudioServerPlugInHostRef, CFStringRef, CFPropertyListRef) { return noErr; }
static OSStatus DummyCopyStorage(AudioServerPlugInHostRef, CFStringRef, CFPropertyListRef*) { return noErr; }
static OSStatus DummyDeleteStorage(AudioServerPlugInHostRef, CFStringRef) { return noErr; }
static OSStatus DummyPropsChanged(AudioServerPlugInHostRef, AudioObjectID, UInt32, const AudioObjectPropertyAddress*) { return noErr; }
static OSStatus DummyReqConfig(AudioServerPlugInHostRef, AudioObjectID, UInt64, void*) { return noErr; }

int main(int argc, char** argv) {
    const char* binPath = argc > 1 ? argv[1] : "build/SwiftMicHAL.driver/Contents/MacOS/SwiftMicHAL";
    void* handle = dlopen(binPath, RTLD_NOW);
    assert(handle != nullptr && "dlopen failed on SwiftMicHAL binary");

    auto factory = reinterpret_cast<FactoryFn>(dlsym(handle, "SwiftMicPlugInFactory"));
    assert(factory != nullptr && "SwiftMicPlugInFactory symbol not exported");

    void* raw = factory(nullptr, kAudioServerPlugInTypeUUID);
    assert(raw != nullptr && "Factory returned null for kAudioServerPlugInTypeUUID");

    auto driver = reinterpret_cast<AudioServerPlugInDriverRef>(raw);
    AudioServerPlugInDriverRef queried = nullptr;
    HRESULT hr = (*driver)->QueryInterface(driver, CFUUIDGetUUIDBytes(kAudioServerPlugInDriverInterfaceUUID), reinterpret_cast<LPVOID*>(&queried));
    assert(hr == S_OK && queried != nullptr);

    AudioServerPlugInHostInterface host = {
        DummyPropsChanged,
        DummyCopyStorage,
        DummySetStorage,
        DummyDeleteStorage,
        DummyReqConfig
    };
    assert((*queried)->Initialize(queried, &host) == noErr);

    // Verify plugin device list -> Device ID 2
    AudioObjectPropertyAddress devListAddr{kAudioPlugInPropertyDeviceList, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain};
    AudioObjectID devID = 0;
    UInt32 outSize = 0;
    assert((*queried)->GetPropertyData(queried, kAudioObjectPlugInObject, 0, &devListAddr, 0, nullptr, sizeof(devID), &outSize, &devID) == noErr);
    assert(devID == 2);

    // Verify sample rate = 48000 Hz
    AudioObjectPropertyAddress srAddr{kAudioDevicePropertyNominalSampleRate, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain};
    Float64 sr = 0;
    assert((*queried)->GetPropertyData(queried, devID, 0, &srAddr, 0, nullptr, sizeof(sr), &outSize, &sr) == noErr);
    assert(std::abs(sr - 48000.0) < 0.1);

    // Verify default-device safety: Input=1, Output=0
    AudioObjectPropertyAddress dfltIn{kAudioDevicePropertyDeviceCanBeDefaultDevice, kAudioObjectPropertyScopeInput, kAudioObjectPropertyElementMain};
    AudioObjectPropertyAddress dfltOut{kAudioDevicePropertyDeviceCanBeDefaultDevice, kAudioObjectPropertyScopeOutput, kAudioObjectPropertyElementMain};
    UInt32 canIn = 0, canOut = 1;
    assert((*queried)->GetPropertyData(queried, devID, 0, &dfltIn, 0, nullptr, sizeof(canIn), &outSize, &canIn) == noErr);
    assert((*queried)->GetPropertyData(queried, devID, 0, &dfltOut, 0, nullptr, sizeof(canOut), &outSize, &canOut) == noErr);
    assert(canIn == 1 && canOut == 0);

    // Start IO and verify timestamped loopback WriteMix -> ReadInput
    assert((*queried)->StartIO(queried, devID, 1) == noErr);
    Float64 sampleTime = 0;
    UInt64 hostTime = 0, seed = 0;
    assert((*queried)->GetZeroTimeStamp(queried, devID, 1, &sampleTime, &hostTime, &seed) == noErr);
    assert(seed == 1);

    const UInt32 frames = 256;
    std::vector<Float32> tx(frames), rx(frames, 0.0f);
    for (UInt32 i = 0; i < frames; ++i) {
        tx[i] = std::sinf(2.0f * 3.1415926f * 440.0f * static_cast<Float32>(i) / 48000.0f);
    }

    AudioServerPlugInIOCycleInfo cycle{};
    cycle.mIOCycleCounter = 1;
    cycle.mNominalIOBufferFrameSize = frames;
    cycle.mOutputTime.mSampleTime = 1024.0;
    cycle.mInputTime.mSampleTime = 1024.0;

    assert((*queried)->DoIOOperation(queried, devID, 4 /* Output stream */, 1, kAudioServerPlugInIOOperationWriteMix, frames, &cycle, tx.data(), nullptr) == noErr);
    assert((*queried)->DoIOOperation(queried, devID, 3 /* Input stream */, 1, kAudioServerPlugInIOOperationReadInput, frames, &cycle, rx.data(), nullptr) == noErr);

    float maxErr = 0.0f;
    for (UInt32 i = 0; i < frames; ++i) {
        maxErr = std::max(maxErr, std::fabs(tx[i] - rx[i]));
    }
    assert(maxErr < 1e-7f);

    assert((*queried)->StopIO(queried, devID, 1) == noErr);
    (*queried)->Release(queried);
    dlclose(handle);
    std::printf("HAL bundle verification PASSED: devID=%u, sr=%.0f Hz, canDefaultIn=%u, canDefaultOut=%u, loopbackMaxErr=%.2e\n",
                devID, sr, canIn, canOut, maxErr);
    return 0;
}
