#include "ring_buffer.h"
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

struct SPSCRingBuffer {
    float *buffer;
    size_t capacity;
    size_t mask;
    _Atomic size_t write_idx;
    _Atomic size_t read_idx;
};

static size_t next_pow2(size_t n) {
    if (n < 2) return 2;
    size_t p = 1;
    while (p < n) p <<= 1;
    return p;
}

SPSCRingBuffer *spsc_rb_create(size_t min_capacity) {
    SPSCRingBuffer *rb = (SPSCRingBuffer *)calloc(1, sizeof(SPSCRingBuffer));
    if (!rb) return NULL;
    rb->capacity = next_pow2(min_capacity);
    rb->mask = rb->capacity - 1;
    rb->buffer = (float *)calloc(rb->capacity, sizeof(float));
    if (!rb->buffer) {
        free(rb);
        return NULL;
    }
    atomic_init(&rb->write_idx, 0);
    atomic_init(&rb->read_idx, 0);
    return rb;
}

void spsc_rb_destroy(SPSCRingBuffer *rb) {
    if (!rb) return;
    free(rb->buffer);
    free(rb);
}

void spsc_rb_reset(SPSCRingBuffer *rb) {
    if (!rb) return;
    atomic_store_explicit(&rb->write_idx, 0, memory_order_relaxed);
    atomic_store_explicit(&rb->read_idx, 0, memory_order_relaxed);
}

size_t spsc_rb_available_read(const SPSCRingBuffer *rb) {
    if (!rb) return 0;
    size_t w = atomic_load_explicit(&rb->write_idx, memory_order_acquire);
    size_t r = atomic_load_explicit(&rb->read_idx, memory_order_relaxed);
    return w - r;
}

size_t spsc_rb_available_write(const SPSCRingBuffer *rb) {
    if (!rb) return 0;
    size_t w = atomic_load_explicit(&rb->write_idx, memory_order_relaxed);
    size_t r = atomic_load_explicit(&rb->read_idx, memory_order_acquire);
    return rb->capacity - (w - r);
}

size_t spsc_rb_write(SPSCRingBuffer *rb, const float *data, size_t count) {
    if (!rb || !data || count == 0) return 0;
    size_t w = atomic_load_explicit(&rb->write_idx, memory_order_relaxed);
    size_t r = atomic_load_explicit(&rb->read_idx, memory_order_acquire);
    size_t avail = rb->capacity - (w - r);
    size_t to_write = count < avail ? count : avail;
    if (to_write == 0) return 0;

    size_t idx = w & rb->mask;
    size_t first = rb->capacity - idx;
    if (first > to_write) first = to_write;
    memcpy(rb->buffer + idx, data, first * sizeof(float));
    if (to_write > first) {
        memcpy(rb->buffer, data + first, (to_write - first) * sizeof(float));
    }

    atomic_store_explicit(&rb->write_idx, w + to_write, memory_order_release);
    return to_write;
}

size_t spsc_rb_read(SPSCRingBuffer *rb, float *out, size_t count) {
    if (!rb || !out || count == 0) return 0;
    size_t r = atomic_load_explicit(&rb->read_idx, memory_order_relaxed);
    size_t w = atomic_load_explicit(&rb->write_idx, memory_order_acquire);
    size_t avail = w - r;
    size_t to_read = count < avail ? count : avail;
    if (to_read == 0) return 0;

    size_t idx = r & rb->mask;
    size_t first = rb->capacity - idx;
    if (first > to_read) first = to_read;
    memcpy(out, rb->buffer + idx, first * sizeof(float));
    if (to_read > first) {
        memcpy(out + first, rb->buffer, (to_read - first) * sizeof(float));
    }

    atomic_store_explicit(&rb->read_idx, r + to_read, memory_order_release);
    return to_read;
}
