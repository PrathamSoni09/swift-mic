#ifndef AUDIO_BRIDGE_H
#define AUDIO_BRIDGE_H

#include <AudioToolbox/AudioToolbox.h>
#include <CoreAudio/CoreAudio.h>
#include <CoreFoundation/CoreFoundation.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

CF_ASSUME_NONNULL_BEGIN

typedef struct SMBridgeContext SMBridgeContext;

typedef struct SMBridgeMetrics {
    uint64_t inputCalls;
    uint64_t outputCalls;
    uint64_t inputFrames;
    uint64_t outputFrames;
    uint64_t underruns;
    uint64_t overruns;
    uint64_t inputErrors;
    float inputPeak;
    float outputPeak;
    int32_t lastError;
} SMBridgeMetrics;

SMBridgeContext * _Nullable sm_bridge_create(uint32_t capture_channels,
                                             uint32_t capture_channel_index,
                                             uint32_t max_frames_per_slice,
                                             size_t ring_capacity_frames);

void sm_bridge_destroy(SMBridgeContext * _Nullable ctx);
void sm_bridge_attach_input_unit(SMBridgeContext *ctx, AudioUnit input_unit);

/// Drains captured 48 kHz mono Float32 samples from the input ring buffer.
size_t sm_bridge_read_captured(SMBridgeContext *ctx, float *out, size_t max_samples);

/// Pushes processed 48 kHz mono Float32 samples into the output ring buffer.
size_t sm_bridge_write_processed(SMBridgeContext *ctx, const float *samples, size_t count);

size_t sm_bridge_input_available(const SMBridgeContext *ctx);
size_t sm_bridge_output_available(const SMBridgeContext *ctx);
SMBridgeMetrics sm_bridge_get_metrics(const SMBridgeContext *ctx);

/// CoreAudio AURenderCallback for capturing from the physical microphone AUHAL.
OSStatus sm_bridge_input_callback(void *inRefCon,
                                  AudioUnitRenderActionFlags *ioActionFlags,
                                  const AudioTimeStamp *inTimeStamp,
                                  UInt32 inBusNumber,
                                  UInt32 inNumberFrames,
                                  AudioBufferList * _Nullable ioData);

/// CoreAudio AURenderCallback for rendering to the virtual microphone AUHAL.
OSStatus sm_bridge_output_callback(void *inRefCon,
                                   AudioUnitRenderActionFlags *ioActionFlags,
                                   const AudioTimeStamp *inTimeStamp,
                                   UInt32 inBusNumber,
                                   UInt32 inNumberFrames,
                                   AudioBufferList * _Nullable ioData);

CF_ASSUME_NONNULL_END

#ifdef __cplusplus
}
#endif

#endif // AUDIO_BRIDGE_H
