#pragma once

#if defined(GGML_USE_CPU_REPACK) && defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__) && defined(__F16C__) && (defined(__clang__) || __GNUC__ >= 9)
#define GGML_CPU_SPARSE_MXFP4

#include "ggml-mxfp4.h"

#ifdef __cplusplus
extern "C" {
#endif

// The prepared rows are local to this worker and valid until its next preparation.
#define GGML_MXFP4_BATCH 3
struct ggml_mxfp4_input;
const struct ggml_mxfp4_input * ggml_cpu_mxfp4_prepare(const void * input, int64_t k, int64_t n, size_t stride);
void ggml_cpu_mul_mat_mxfp4_broadcast(const void * weights, const struct ggml_mxfp4_input * input,
                                     const int32_t * tokens, void * const * output, int n,
                                     enum ggml_type type, int64_t rows, size_t stride, int ith, int nth);

const struct ggml_mxfp4_32x4 * ggml_cpu_mxfp4_32x4(void);
void ggml_cpu_mul_mat_mxfp4_32x4(const void * weights, const void * const * input, void * const * output, int n,
                                enum ggml_type type, int k, int rows, int ith, int nth, bool use_ref);

#ifdef __cplusplus
}
#endif
#endif
