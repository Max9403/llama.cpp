#include "sparse-mxfp4.h"

#ifdef GGML_CPU_SPARSE_MXFP4
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "ggml-mxfp4.h"
#include "simd-mappings.h"

#include <algorithm>
#include <climits>
#include <cstring>
#include <immintrin.h>
#include <vector>

struct ggml_mxfp4_input {
    struct alignas(64) pair {
        __m512i qs;
        __m512i bias;
        __m512  scale;
    };
    std::vector<pair> pairs;
    size_t per_token;
};

namespace {
constexpr int tile_rows = 32;
static_assert(QK_MXFP4 == 32 && QK8_0 == 32, "unexpected block size");

// Exchange the high nibble of each byte in a with the low nibble of the matching byte in b.
// This permutation is its own inverse. The GGUF layout pairs columns 16 apart; the tile pairs rows 16 apart.
static inline void exchange(const uint8_t * a, const uint8_t * b, uint8_t * lo, uint8_t * hi) {
    uint32_t x, y;
    memcpy(&x, a, sizeof(x));
    memcpy(&y, b, sizeof(y));
    const uint32_t l = (x & 0x0f0f0f0fu) | ((y & 0x0f0f0f0fu) << 4);
    const uint32_t h = (y & 0xf0f0f0f0u) | ((x & 0xf0f0f0f0u) >> 4);
    memcpy(lo, &l, sizeof(l));
    memcpy(hi, &h, sizeof(h));
}

template<bool pack>
static void transpose_tile(const uint8_t * src, uint8_t * dst, int blocks) {
    for (int b = 0; b < blocks; ++b) {
        for (int r = 0; r < 16; ++r) {
            const size_t i = (size_t(r)*blocks + b)*sizeof(block_mxfp4);
            const size_t j = i + size_t(16)*blocks*sizeof(block_mxfp4);
            const size_t e = size_t(b)*32 + r;
            const size_t q = size_t(blocks)*32 + size_t(b)*512 + r*4;
            if constexpr (pack) {
                dst[e]      = src[i];
                dst[e + 16] = src[j];
            } else {
                dst[i] = src[e];
                dst[j] = src[e + 16];
            }
            for (int g = 0; g < 4; ++g) {
                const int col = 1 + 4*g;
                const size_t group = q + 64*g;
                if constexpr (pack) {
                    exchange(src + i + col, src + j + col, dst + group, dst + group + 256);
                } else {
                    exchange(src + group, src + group + 256, dst + i + col, dst + j + col);
                }
            }
        }
    }
}

// The buffer is deliberately not a plain host buffer. Generic copies, including partial reads, see GGUF order.
template<bool write>
static void transfer(const ggml_tensor * t, void * data, size_t offset, size_t size) {
    const ggml_tensor * w = t->view_src ? t->view_src : t;
    offset += t->view_offs;
    const int blocks = w->ne[0]/QK_MXFP4;
    const size_t tile = tile_rows*w->nb[1];
    auto * p = (uint8_t *) w->data + offset/tile*tile;
    auto * bytes = (uint8_t *) data;
    std::vector<uint8_t> tmp;
    offset %= tile;
    while (size > 0) {
        const size_t n = std::min(tile - offset, size);
        if (n == tile) {
            if constexpr (write) {
                transpose_tile<true>(bytes, p, blocks);
            } else {
                transpose_tile<false>(p, bytes, blocks);
            }
        } else {
            tmp.resize(tile);
            transpose_tile<false>(p, tmp.data(), blocks);
            if constexpr (write) {
                memcpy(tmp.data() + offset, bytes, n);
                transpose_tile<true>(tmp.data(), p, blocks);
            } else {
                memcpy(bytes, tmp.data() + offset, n);
            }
        }
        offset = 0;
        p += tile;
        bytes += n;
        size -= n;
    }
}

static ggml_backend_buffer_t pack_weight(ggml_tensor * w) {
    if (w->type != GGML_TYPE_MXFP4 || !w->data || !w->buffer || !ggml_backend_buffer_is_host(w->buffer) ||
            w->view_src || !ggml_is_contiguous(w) || ggml_n_dims(w) != 3 || w->ne[0]%256 || w->ne[1]%tile_rows ||
            w->ne[0] > INT_MAX/16 || w->ne[1] > INT_MAX || w->ne[2] > INT_MAX || ggml_is_empty(w) ||
            (uintptr_t) w->data % ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type())) {
        return nullptr;
    }
    const int blocks = w->ne[0]/QK_MXFP4;
    const size_t tile = tile_rows*w->nb[1];
    const size_t n = ggml_nbytes(w)/tile;
    ggml_backend_buffer_t buf = ggml_backend_cpu_buffer_from_ptr(w->data, ggml_nbytes(w));
    buf->buft = ggml_cpu_mxfp4_32x4()->buft;
    buf->usage = GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
    buf->iface.cpy_tensor = nullptr;
    buf->iface.get_tensor = [](ggml_backend_buffer_t, const ggml_tensor * t, void * dst, size_t off, size_t len) {
        transfer<false>(t, dst, off, len);
    };
    buf->iface.set_tensor = [](ggml_backend_buffer_t, ggml_tensor * t, const void * src, size_t off, size_t len) {
        transfer<true>(t, const_cast<void *>(src), off, len);
    };
    buf->iface.memset_tensor = nullptr;

#ifdef GGML_USE_OPENMP
    #pragma omp parallel num_threads(std::min<size_t>(n, 8))
#endif
    {
        std::vector<uint8_t> tmp(tile);
#ifdef GGML_USE_OPENMP
        #pragma omp for schedule(static)
#endif
        for (size_t i = 0; i < n; ++i) {
            auto * p = (uint8_t *) w->data + i*tile;
            transpose_tile<true>(p, tmp.data(), blocks);
            memcpy(p, tmp.data(), tile);
        }
    }
    w->buffer = buf;
    return buf;
}

struct quartet {
    int offset;
    int lane;
    int32_t qs;
    int bias;
};

struct active_block {
    int index;
    int end;
    float scale;
};

struct sparse_row {
    std::vector<quartet> groups;
    std::vector<active_block> blocks;

    bool prepare(const block_q8_0 * y, int nb) {
        blocks.clear();
        groups.clear();
        blocks.reserve(nb);
        groups.reserve(8*nb);
        for (int b = 0; b < nb; ++b) {
            const int scale = y[b].d & 0x7fff;
            if (scale == 0) {
                continue;
            }
            const __m256i q = _mm256_loadu_si256((const __m256i *) y[b].qs);
            // Preserve the signed-byte behavior of the original dot and its handling of non-finite scales.
            if (scale >= 0x7c00 || _mm256_movemask_epi8(_mm256_cmpeq_epi8(q, _mm256_set1_epi8(-128)))) {
                return false;
            }
            const int first = (int) groups.size();
            // For |d| >= 2 an extreme E8M0 scale can overflow, so 0 * (dx * dy) may be NaN.
            const __m256i zeros = _mm256_cmpeq_epi32(q, _mm256_setzero_si256());
            const unsigned active = scale < 0x4000 ? 0xffu ^ _mm256_movemask_ps(_mm256_castsi256_ps(zeros)) : 0xffu;
            for (unsigned bits = active; bits; bits &= bits - 1) {
                const int g = __builtin_ctz(bits);
                const int8_t * v = y[b].qs + 4*g;
                int32_t qs;
                memcpy(&qs, v, sizeof(qs));
                const int bias = -12*(v[0] + v[1] + v[2] + v[3]);
                groups.push_back({512*b + 64*g, 8*(b & 1) + g, qs, bias});
            }
            if ((int) groups.size() != first) {
                blocks.push_back({b, (int) groups.size(), _cvtsh_ss(y[b].d)});
            }
        }
        return true;
    }
};

#define MXFP4_VNNI __attribute__((target("avx512f,avx512bw,avx512vnni")))

static bool has_vnni() {
    return __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512bw");
}

MXFP4_VNNI static inline __m512 pair_scales(float a, float b) {
    return _mm512_mask_blend_ps(0xff00, _mm512_set1_ps(a), _mm512_set1_ps(b));
}

MXFP4_VNNI static const ggml_mxfp4_input * prepare_pairs(const void * data, size_t count, int64_t n, size_t stride) {
    thread_local ggml_mxfp4_input input;
    input.per_token = count;
    input.pairs.resize(count*n);
    for (int64_t t = 0; t < n; ++t) {
        const auto * y = (const block_q8_0 *) ((const uint8_t *) data + t*stride);
        for (size_t i = 0; i < count; ++i, y += 2) {
            auto & p = input.pairs[t*count + i];
            const __m256i a = _mm256_loadu_si256((const __m256i *) y[0].qs);
            const __m256i b = _mm256_loadu_si256((const __m256i *) y[1].qs);
            p.qs = _mm512_inserti64x4(_mm512_castsi256_si512(a), b, 1);
            // The AVX2 dot negates signed bytes and cannot negate -128.
            if (_mm512_cmpeq_epi8_mask(p.qs, _mm512_set1_epi8(-128))) {
                return nullptr;
            }
            const __m512i zero = _mm512_setzero_si512();
            p.bias  = _mm512_sub_epi32(zero, _mm512_dpbusd_epi32(zero, _mm512_set1_epi8(12), p.qs));
            p.scale = pair_scales(_cvtsh_ss(y[0].d), _cvtsh_ss(y[1].d));
        }
    }
    return &input;
}

// Keep even and odd blocks in separate halves until the final sum, as in ggml_vec_dot_mxfp4_q8_0.
MXFP4_VNNI static inline float reduce_pair(__m512 acc) {
    const __m256 hi = _mm256_castsi256_ps(_mm512_extracti64x4_epi64(_mm512_castps_si512(acc), 1));
    const __m256 sum = _mm256_add_ps(hi, _mm512_castps512_ps256(acc));
    __m128 s = _mm_add_ps(_mm256_extractf128_ps(sum, 1), _mm256_castps256_ps128(sum));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}

// Vector equivalent of ggml_e8m0_to_fp32_half, including the two subnormal encodings.
MXFP4_VNNI static inline __m512 scales(const uint8_t * src) {
    const __m512i e = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *) src));
    const __m512i bits = _mm512_slli_epi32(_mm512_sub_epi32(e, _mm512_set1_epi32(1)), 23);
    const __mmask16 tiny = _mm512_cmplt_epi32_mask(e, _mm512_set1_epi32(2));
    return _mm512_castsi512_ps(_mm512_mask_sllv_epi32(bits, tiny, _mm512_set1_epi32(0x00200000), e));
}

constexpr size_t prefetch_groups = 64;

MXFP4_VNNI static void mul_tile(const uint8_t * x, float * dst, int k, const sparse_row & row, size_t next_tile) {
    // VNNI multiplies unsigned by signed bytes. Add 12 to the FP4 table and subtract 12 * sum(qs) in each dot.
    const __m128i values = _mm_add_epi8(_mm_loadu_si128((const __m128i *) kvalues_fp4), _mm_set1_epi8(12));
    const __m512i lut = _mm512_broadcast_i32x4(values);
    const __m512i mask = _mm512_set1_epi8(15);
    const uint8_t * q = x + k;
    const size_t count = row.groups.size();
    const size_t ahead = std::min(prefetch_groups, count);
    __m512 acc[16][2] = {};
    int i = 0;
    for (const active_block & b : row.blocks) {
        const uint8_t * e = x + b.index*32;
        const __m512 d = _mm512_set1_ps(b.scale);
        const __m512 lo = _mm512_mul_ps(scales(e), d);
        const __m512 hi = _mm512_mul_ps(scales(e + 16), d);
        for (; i < b.end; ++i) {
            const size_t j = i + ahead;
            if (j < count) {
                _mm_prefetch((const char *) q + row.groups[j].offset, _MM_HINT_T0);
            } else if (next_tile) {
                _mm_prefetch((const char *) q + next_tile + row.groups[j - count].offset, _MM_HINT_T0);
            }
            const quartet & g = row.groups[i];
            const __m512i xy = _mm512_loadu_si512(q + g.offset);
            const __m512i a = _mm512_set1_epi32(g.qs);
            const __m512i bias = _mm512_set1_epi32(g.bias);
            const __m512i l = _mm512_shuffle_epi8(lut, _mm512_and_si512(xy, mask));
            const __m512i h = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(xy, 4), mask));
            acc[g.lane][0] = _mm512_fmadd_ps(lo, _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bias, l, a)), acc[g.lane][0]);
            acc[g.lane][1] = _mm512_fmadd_ps(hi, _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bias, h, a)), acc[g.lane][1]);
        }
    }
    // Match the even/odd accumulators and the horizontal sum of ggml_vec_dot_mxfp4_q8_0.
    for (int h = 0; h < 2; ++h) {
        __m512 v[4];
        for (int j = 0; j < 4; ++j) {
            v[j] = _mm512_add_ps(_mm512_add_ps(acc[j][h], acc[j + 8][h]), _mm512_add_ps(acc[j + 4][h], acc[j + 12][h]));
        }
        _mm512_storeu_ps(dst + 16*h, _mm512_add_ps(_mm512_add_ps(v[0], v[2]), _mm512_add_ps(v[1], v[3])));
    }
}
} // namespace

const ggml_mxfp4_32x4 * ggml_cpu_mxfp4_32x4() {
    if (!has_vnni()) {
        return nullptr;
    }
    static ggml_backend_buffer_type buft = [] {
        ggml_backend_buffer_type type = {};
        type.device = ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0);
        type.iface.get_name = [](ggml_backend_buffer_type_t) { return "CPU_MXFP4_32x4"; };
        type.iface.get_alignment = ggml_backend_cpu_buffer_type()->iface.get_alignment;
        // Only a borrowed view of a loaded host tensor can have this layout.
        type.iface.alloc_buffer = [](ggml_backend_buffer_type_t, size_t) -> ggml_backend_buffer_t { return nullptr; };
        return type;
    }();
    static const ggml_mxfp4_32x4 layout = { &buft, pack_weight };
    return &layout;
}

const ggml_mxfp4_input * ggml_cpu_mxfp4_prepare(const void * input, int64_t k, int64_t n, size_t stride) {
    if (k % (2*QK_MXFP4) != 0 || n > 8 || !has_vnni()) {
        return nullptr;
    }
    return prepare_pairs(input, k/(2*QK_MXFP4), n, stride);
}

template<int N>
MXFP4_VNNI static void mul_broadcast(const void * weights, const ggml_mxfp4_input * input,
                                     const int32_t * tokens, void * const * output, ggml_type type,
                                     int64_t rows, size_t stride, int ith, int nth) {
    const auto * base = input->pairs.data();
    const ggml_mxfp4_input::pair * first_pair[N];
    for (int j = 0; j < N; ++j) {
        first_pair[j] = base + tokens[j]*input->per_token;
    }
    const __m128i values = _mm_add_epi8(_mm_loadu_si128((const __m128i *) kvalues_fp4), _mm_set1_epi8(12));
    const __m512i lut = _mm512_broadcast_i32x4(values);
    const int64_t first = rows*ith/nth;
    const int64_t last  = rows*(ith + 1)/nth;
    const auto * end = first_pair[0] + input->per_token;
    for (int64_t r = first; r < last; ++r) {
        const auto * x = (const block_mxfp4 *) ((const uint8_t *) weights + r*stride);
        __m512 acc[N] = {};
        const ggml_mxfp4_input::pair * pairs[N];
        std::copy_n(first_pair, N, pairs);
        while (pairs[0] != end) {
            const __m256i raw = _mm256_loadu2_m128i((const __m128i *) x[1].qs, (const __m128i *) x[0].qs);
            const __m512i q = _mm512_castsi256_si512(raw);
            const __m512i dup = _mm512_shuffle_i64x2(q, q, _MM_SHUFFLE(1, 1, 0, 0));
            const __m512i codes = _mm512_mask_srli_epi16(dup, 0xff00ff00, dup, 4);
            const __m512i w = _mm512_shuffle_epi8(lut, _mm512_and_si512(codes, _mm512_set1_epi8(15)));
            const __m512 d = pair_scales(GGML_CPU_E8M0_TO_FP32_HALF(x[0].e), GGML_CPU_E8M0_TO_FP32_HALF(x[1].e));
            for (int j = 0; j < N; ++j) {
                const auto & p = *pairs[j]++;
                const __m512 dot = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(p.bias, w, p.qs));
                acc[j] = _mm512_fmadd_ps(_mm512_mul_ps(d, p.scale), dot, acc[j]);
            }
            x += 2;
        }
        for (int j = 0; j < N; ++j) {
            const float value = reduce_pair(acc[j]);
            if (type == GGML_TYPE_BF16) {
                ((ggml_bf16_t *) output[j])[r] = GGML_FP32_TO_BF16(value);
            } else {
                ((float *) output[j])[r] = value;
            }
        }
    }
}

void ggml_cpu_mul_mat_mxfp4_broadcast(const void * weights, const ggml_mxfp4_input * input,
                                     const int32_t * tokens, void * const * output, int n,
                                     ggml_type type, int64_t rows, size_t stride, int ith, int nth) {
    switch (n) {
        case 1: return mul_broadcast<1>(weights, input, tokens, output, type, rows, stride, ith, nth);
        case 2: return mul_broadcast<2>(weights, input, tokens, output, type, rows, stride, ith, nth);
        case 3: return mul_broadcast<3>(weights, input, tokens, output, type, rows, stride, ith, nth);
        default: GGML_ABORT("invalid MXFP4 batch");
    }
}

void ggml_cpu_mul_mat_mxfp4_32x4(const void * weights, const void * const * input, void * const * output, int n,
                                ggml_type type, int k, int rows, int ith, int nth, bool use_ref) {
    const int tiles = rows/tile_rows;
    const int first = int(int64_t(tiles)*ith/nth);
    const int last = int(int64_t(tiles)*(ith + 1)/nth);
    if (first == last) {
        return;
    }
    const int nb = k/QK_MXFP4;
    const size_t stride = nb*sizeof(block_mxfp4);
    thread_local sparse_row row[GGML_MXFP4_BATCH];
    bool sparse = !use_ref;
    for (int j = 0; j < n && sparse; ++j) {
        sparse = row[j].prepare((const block_q8_0 *) input[j], nb);
        if (sparse) {
            // Prime the first tile. Each tile prefetches the start of the next one owned by this worker.
            const auto * q = (const char *) weights + first*tile_rows*stride + k;
            for (size_t g = 0; g < std::min(prefetch_groups, row[j].groups.size()); ++g) {
                _mm_prefetch(q + row[j].groups[g].offset, _MM_HINT_T0);
            }
        }
    }
    std::vector<uint8_t> tmp;
    if (!sparse) {
        tmp.resize(tile_rows*stride);
    }
    for (int i = first; i < last; ++i) {
        const int r = i*tile_rows;
        const uint8_t * x = (const uint8_t *) weights + r*stride;
        if (!sparse) {
            transpose_tile<false>(x, tmp.data(), nb);
        }
        // Consume this tile for every activation before advancing to the next weight tile.
        for (int j = 0; j < n; ++j) {
            float buf[tile_rows];
            float * dst = type == GGML_TYPE_F32 ? (float *) output[j] + r : buf;
            if (sparse) {
                mul_tile(x, dst, k, row[j], i + 1 < last ? tile_rows*stride : 0);
            } else {
                const auto dot = ggml_get_type_traits_cpu(GGML_TYPE_MXFP4)->vec_dot;
                for (int l = 0; l < tile_rows; ++l) {
                    dot(k, dst + l, 0, tmp.data() + l*stride, 0, input[j], 0, 1);
                }
            }
            if (type == GGML_TYPE_BF16) {
                ggml_fp32_to_bf16_row(buf, (ggml_bf16_t *) output[j] + r, tile_rows);
            }
        }
    }
}
#endif
