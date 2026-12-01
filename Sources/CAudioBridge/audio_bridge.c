#include "audio_bridge.h"
#include "ring_buffer.h"
#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

struct SMBridgeContext {
    AudioUnit inputUnit;
    uint32_t captureChannels;
    uint32_t channelIndex;
    uint32_t maxFrames;
    float *captureScratch;
    AudioBufferList *captureABL;
    SPSCRingBuffer *inRing;
    SPSCRingBuffer *outRing;

    _Atomic uint64_t inputCalls;
    _Atomic uint64_t outputCalls;
    _Atomic uint64_t inputFrames;
    _Atomic uint64_t outputFrames;
    _Atomic uint64_t underruns;
    _Atomic uint64_t overruns;
    _Atomic uint64_t inputErrors;
    _Atomic float inputPeak;
    _Atomic float outputPeak;
    _Atomic int32_t lastError;
};

SMBridgeContext *sm_bridge_create(uint32_t capture_channels,
                                  uint32_t capture_channel_index,
                                  uint32_t max_frames_per_slice,
                                  size_t ring_capacity_frames) {
    if (capture_channels == 0 || max_frames_per_slice == 0 || ring_capacity_frames < 512) {
        return NULL;
    }
    SMBridgeContext *ctx = (SMBridgeContext *)calloc(1, sizeof(SMBridgeContext));
    if (!ctx) return NULL;

    ctx->captureChannels = capture_channels;
    ctx->channelIndex = capture_channel_index < capture_channels ? capture_channel_index : 0;
    ctx->maxFrames = max_frames_per_slice;
    ctx->captureScratch = (float *)calloc((size_t)max_frames_per_slice * capture_channels, sizeof(float));
    ctx->captureABL = (AudioBufferList *)calloc(1, sizeof(AudioBufferList));
    ctx->inRing = spsc_rb_create(ring_capacity_frames);
    ctx->outRing = spsc_rb_create(ring_capacity_frames);

    if (!ctx->captureScratch || !ctx->captureABL || !ctx->inRing || !ctx->outRing) {
        sm_bridge_destroy(ctx);
        return NULL;
    }

    ctx->captureABL->mNumberBuffers = 1;
    ctx->captureABL->mBuffers[0].mNumberChannels = capture_channels;
    ctx->captureABL->mBuffers[0].mDataByteSize = max_frames_per_slice * capture_channels * sizeof(float);
    ctx->captureABL->mBuffers[0].mData = ctx->captureScratch;
    return ctx;
}

void sm_bridge_destroy(SMBridgeContext *ctx) {
    if (!ctx) return;
    spsc_rb_destroy(ctx->inRing);
    spsc_rb_destroy(ctx->outRing);
    free(ctx->captureABL);
    free(ctx->captureScratch);
    free(ctx);
}

void sm_bridge_attach_input_unit(SMBridgeContext *ctx, AudioUnit input_unit) {
    if (ctx) ctx->inputUnit = input_unit;
}

size_t sm_bridge_read_captured(SMBridgeContext *ctx, float *out, size_t max_samples) {
    if (!ctx || !ctx->inRing) return 0;
    return spsc_rb_read(ctx->inRing, out, max_samples);
}

size_t sm_bridge_write_processed(SMBridgeContext *ctx, const float *samples, size_t count) {
    if (!ctx || !ctx->outRing || !samples || count == 0) return 0;
    size_t written = spsc_rb_write(ctx->outRing, samples, count);
    if (written < count) {
        atomic_fetch_add_explicit(&ctx->overruns, count - written, memory_order_relaxed);
    }
    return written;
}

size_t sm_bridge_input_available(const SMBridgeContext *ctx) {
    return (ctx && ctx->inRing) ? spsc_rb_available_read(ctx->inRing) : 0;
}

size_t sm_bridge_output_available(const SMBridgeContext *ctx) {
    return (ctx && ctx->outRing) ? spsc_rb_available_read(ctx->outRing) : 0;
}

SMBridgeMetrics sm_bridge_get_metrics(const SMBridgeContext *ctx) {
    SMBridgeMetrics m;
    memset(&m, 0, sizeof(m));
    if (!ctx) return m;
    m.inputCalls = atomic_load_explicit(&ctx->inputCalls, memory_order_relaxed);
    m.outputCalls = atomic_load_explicit(&ctx->outputCalls, memory_order_relaxed);
    m.inputFrames = atomic_load_explicit(&ctx->inputFrames, memory_order_relaxed);
    m.outputFrames = atomic_load_explicit(&ctx->outputFrames, memory_order_relaxed);
    m.underruns = atomic_load_explicit(&ctx->underruns, memory_order_relaxed);
    m.overruns = atomic_load_explicit(&ctx->overruns, memory_order_relaxed);
    m.inputErrors = atomic_load_explicit(&ctx->inputErrors, memory_order_relaxed);
    m.inputPeak = atomic_load_explicit(&ctx->inputPeak, memory_order_relaxed);
    m.outputPeak = atomic_load_explicit(&ctx->outputPeak, memory_order_relaxed);
    m.lastError = atomic_load_explicit(&ctx->lastError, memory_order_relaxed);
    return m;
}

OSStatus sm_bridge_input_callback(void * _Nonnull inRefCon,
                                  AudioUnitRenderActionFlags * _Nonnull ioActionFlags,
                                  const AudioTimeStamp * _Nonnull inTimeStamp,
                                  UInt32 inBusNumber,
                                  UInt32 inNumberFrames,
                                  AudioBufferList * _Nullable ioData) {
    (void)ioData;
    SMBridgeContext *ctx = (SMBridgeContext *)inRefCon;
    if (!ctx || !ctx->inputUnit || inNumberFrames == 0 || inNumberFrames > ctx->maxFrames) {
        return kAudioUnitErr_InvalidParameter;
    }

    ctx->captureABL->mNumberBuffers = 1;
    ctx->captureABL->mBuffers[0].mNumberChannels = ctx->captureChannels;
    ctx->captureABL->mBuffers[0].mDataByteSize = inNumberFrames * ctx->captureChannels * sizeof(float);
    ctx->captureABL->mBuffers[0].mData = ctx->captureScratch;

    OSStatus status = AudioUnitRender(ctx->inputUnit, ioActionFlags, inTimeStamp, inBusNumber, inNumberFrames, ctx->captureABL);
    if (status != noErr) {
        atomic_store_explicit(&ctx->lastError, (int32_t)status, memory_order_relaxed);
        atomic_fetch_add_explicit(&ctx->inputErrors, 1, memory_order_relaxed);
        return status;
    }

    // Extract target mono channel in-place into start of scratch buffer (zero allocation).
    float peak = 0.0f;
    if (ctx->captureChannels > 1) {
        const uint32_t stride = ctx->captureChannels;
        const uint32_t ch = ctx->channelIndex;
        for (UInt32 i = 0; i < inNumberFrames; ++i) {
            float s = ctx->captureScratch[i * stride + ch];
            ctx->captureScratch[i] = s;
            float a = fabsf(s);
            if (a > peak) peak = a;
        }
    } else {
        for (UInt32 i = 0; i < inNumberFrames; ++i) {
            float a = fabsf(ctx->captureScratch[i]);
            if (a > peak) peak = a;
        }
    }

    size_t written = spsc_rb_write(ctx->inRing, ctx->captureScratch, inNumberFrames);
    if (written < inNumberFrames) {
        atomic_fetch_add_explicit(&ctx->overruns, inNumberFrames - written, memory_order_relaxed);
    }
    atomic_store_explicit(&ctx->inputPeak, peak, memory_order_relaxed);
    atomic_fetch_add_explicit(&ctx->inputCalls, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&ctx->inputFrames, inNumberFrames, memory_order_relaxed);
    return noErr;
}

OSStatus sm_bridge_output_callback(void * _Nonnull inRefCon,
                                   AudioUnitRenderActionFlags * _Nonnull ioActionFlags,
                                   const AudioTimeStamp * _Nonnull inTimeStamp,
                                   UInt32 inBusNumber,
                                   UInt32 inNumberFrames,
                                   AudioBufferList * _Nullable ioData) {
    (void)ioActionFlags;
    (void)inTimeStamp;
    (void)inBusNumber;
    SMBridgeContext *ctx = (SMBridgeContext *)inRefCon;
    if (!ctx || !ioData || ioData->mNumberBuffers == 0) {
        return kAudioUnitErr_InvalidParameter;
    }

    float *out = (float *)ioData->mBuffers[0].mData;
    if (!out || inNumberFrames == 0) return noErr;

    // Gentle drift trim: if output queue grows beyond ~120 ms (5760 frames @ 48k), drop excess down to ~40 ms.
    size_t avail = spsc_rb_available_read(ctx->outRing);
    if (avail > 5760) {
        size_t drop = avail - 1920;
        float discard[256];
        while (drop > 0) {
            size_t step = drop < 256 ? drop : 256;
            size_t r = spsc_rb_read(ctx->outRing, discard, step);
            if (r == 0) break;
            drop -= r;
            atomic_fetch_add_explicit(&ctx->overruns, r, memory_order_relaxed);
        }
    }

    size_t got = spsc_rb_read(ctx->outRing, out, inNumberFrames);
    if (got < inNumberFrames) {
        memset(out + got, 0, (inNumberFrames - got) * sizeof(float));
        atomic_fetch_add_explicit(&ctx->underruns, inNumberFrames - got, memory_order_relaxed);
    }

    float peak = 0.0f;
    for (UInt32 i = 0; i < (UInt32)got; ++i) {
        float a = fabsf(out[i]);
        if (a > peak) peak = a;
    }

    atomic_store_explicit(&ctx->outputPeak, peak, memory_order_relaxed);
    atomic_fetch_add_explicit(&ctx->outputCalls, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&ctx->outputFrames, inNumberFrames, memory_order_relaxed);
    return noErr;
}
