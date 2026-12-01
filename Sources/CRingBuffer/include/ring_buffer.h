#ifndef RING_BUFFER_H
#define RING_BUFFER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SPSCRingBuffer SPSCRingBuffer;

/// Creates a lock-free single-producer single-consumer float ring buffer.
/// Capacity is rounded up to the next power of two.
SPSCRingBuffer *spsc_rb_create(size_t min_capacity);

/// Destroys the ring buffer and frees its backing memory.
void spsc_rb_destroy(SPSCRingBuffer *rb);

/// Resets read and write cursors to zero (call only when producer & consumer are idle).
void spsc_rb_reset(SPSCRingBuffer *rb);

/// Returns number of float samples available to read.
size_t spsc_rb_available_read(const SPSCRingBuffer *rb);

/// Returns number of float samples available to write.
size_t spsc_rb_available_write(const SPSCRingBuffer *rb);

/// Writes up to `count` float samples into the ring buffer. Returns samples written.
size_t spsc_rb_write(SPSCRingBuffer *rb, const float *data, size_t count);

/// Reads up to `count` float samples from the ring buffer. Returns samples read.
size_t spsc_rb_read(SPSCRingBuffer *rb, float *out, size_t count);

#ifdef __cplusplus
}
#endif

#endif // RING_BUFFER_H
