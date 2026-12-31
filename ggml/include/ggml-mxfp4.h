#pragma once

#include "ggml-backend.h"

// Internal contract for host MXFP4 expert weights. The device always sees ordinary MXFP4.
// A tile of 32 rows starts with 32 exponents per block, followed by one cache line per four columns.
// Byte 4*r+j holds column j for rows r and r+16 in the low and high nibbles.
struct ggml_mxfp4_32x4 {
    ggml_backend_buffer_type_t buft;
    // Pack a writable weight in place. The returned buffer borrows its original allocation.
    ggml_backend_buffer_t (*pack)(struct ggml_tensor * weight);
};

#ifdef __cplusplus
static inline const ggml_mxfp4_32x4 * ggml_mxfp4_32x4_get(ggml_backend_dev_t cpu) {
    using get_t = const ggml_mxfp4_32x4 * (*)();
    const auto get = (get_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(cpu), "ggml_backend_cpu_mxfp4_32x4");
    return get ? get() : nullptr;
}

static inline bool ggml_is_mxfp4_32x4(const ggml_tensor * w) {
    if (w->type != GGML_TYPE_MXFP4 || !w->buffer || ggml_backend_buffer_is_host(w->buffer)) {
        return false;
    }
    const auto buft = ggml_backend_buffer_get_type(w->buffer);
    const auto dev = ggml_backend_buft_get_device(buft);
    if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
        return false;
    }
    const auto * layout = ggml_mxfp4_32x4_get(dev);
    return layout && layout->buft == buft;
}

// Offsets and size are in bytes. A prefill copy can include padding after the last expert.
using ggml_mxfp4_upload_t = void (*)(ggml_backend_t, const ggml_tensor *, size_t, ggml_tensor *, size_t, size_t);

static inline ggml_mxfp4_upload_t ggml_mxfp4_upload(ggml_backend_dev_t dev) {
    return (ggml_mxfp4_upload_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_upload_mxfp4_32x4");
}
#endif
