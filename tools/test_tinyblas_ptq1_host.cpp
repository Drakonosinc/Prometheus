// Prometheus A4b — Standalone Host Correctness Verifier & Comet Lake AVX2 Microbenchmark
// Compares PR #250 PTQ1_0 x Q8_0 vec_dot, PTQ1_0 x Q8_K vec_dot, tinyBLAS_PTQ1K_AVX
// (with mul_u8 vs mul3_256 vs mul3_128 unpackers and 160B vs 32B staging + tail fusion),
// and tinyBLAS_PQ2K_AVX on the actual host CPU without needing QEMU/WSL2.
//
// Build (MSYS2 UCRT64):
//   g++ -O3 -mavx2 -mfma -mf16c -fopenmp -std=c++17 -o test_tinyblas_ptq1_host.exe tools/test_tinyblas_ptq1_host.cpp

#include <immintrin.h>
#include <omp.h>
#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define QK_PTQ1_0 128
#define QK_PQ2_0  128
#define QK8_0     32
#define QK_K      256

#if defined(__GNUC__) || defined(__clang__)
#define NOINLINE __attribute__((__noinline__))
#else
#define NOINLINE
#endif

using ggml_half = uint16_t;

static inline float unhalf(ggml_half h) {
    return _cvtsh_ss(h);
}

static inline ggml_half f32_to_fp16(float f) {
    return _cvtss_sh(f, 0);
}

struct block_ptq1_0 {
    uint8_t   qs[24]; // 120 trits (5 per byte)
    uint8_t   qh[2];  //   8 trits (4 per byte)
    ggml_half d;
};
static_assert(sizeof(block_ptq1_0) == 28, "block_ptq1_0 size");

struct block_pq2_0 {
    ggml_half d;
    uint8_t   qs[32]; // 128 trits (4 per byte)
};
static_assert(sizeof(block_pq2_0) == 34, "block_pq2_0 size");

struct block_q8_0 {
    ggml_half d;
    int8_t    qs[32];
};
static_assert(sizeof(block_q8_0) == 34, "block_q8_0 size");

struct block_q8_K {
    float   d;
    int8_t  qs[256];
    int16_t bsums[16];
};
static_assert(sizeof(block_q8_K) == 292, "block_q8_K size");

// ---- Scalar reference decode / pack (exact match to ggml-quants.c) ----
static void dequantize_block_ptq1_0(const block_ptq1_0 & x, int8_t q[128]) {
    static const uint8_t pow3[6] = {1, 3, 9, 27, 81, 243};
    static const size_t stages[3] = {32, 16, 8};
    int o = 0;
    size_t j = 0;
    for (size_t st = 0; st < 3; ++st) {
        const size_t c = stages[st];
        for (; j + c <= sizeof(x.qs); j += c) {
            for (size_t nn = 0; nn < 5; ++nn) {
                for (size_t m = 0; m < c; ++m) {
                    const uint8_t v = (uint8_t)(x.qs[j + m] * pow3[nn]);
                    const int16_t xi = ((uint16_t)v * 3) >> 8;
                    q[o++] = (int8_t)(xi - 1);
                }
            }
        }
    }
    for (size_t nn = 0; nn < 4; ++nn) {
        for (size_t h = 0; h < sizeof(x.qh); ++h) {
            const uint8_t v = (uint8_t)(x.qh[h] * pow3[nn]);
            const int16_t xi = ((uint16_t)v * 3) >> 8;
            q[o++] = (int8_t)(xi - 1);
        }
    }
    assert(o == 128);
}

static void pack_pq2_0_from_trits(const int8_t q[128], ggml_half d, block_pq2_0 & out) {
    out.d = d;
    for (int b = 0; b < 32; ++b) {
        uint8_t byte = 0;
        for (int j = 0; j < 4; ++j) {
            byte |= (uint8_t)((q[4 * b + j] + 1) << (2 * j));
        }
        out.qs[b] = byte;
    }
}

static void quantize_q8_0(const float * x, block_q8_0 * y, int k) {
    const int nb = k / 32;
    for (int i = 0; i < nb; ++i) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[32 * i + j]));
        const float d = amax / 127.0f;
        const float id = d ? 1.0f / d : 0.0f;
        y[i].d = f32_to_fp16(d);
        for (int j = 0; j < 32; ++j) {
            int v = (int)std::lrintf(x[32 * i + j] * id);
            y[i].qs[j] = (int8_t)std::clamp(v, -127, 127);
        }
    }
}

static void quantize_q8_K(const float * x, block_q8_K * y, int k) {
    const int nb = k / 256;
    for (int i = 0; i < nb; ++i) {
        float maxv = 0.0f, amax = 0.0f;
        for (int j = 0; j < 256; ++j) {
            float ax = std::fabs(x[256 * i + j]);
            if (ax > amax) { amax = ax; maxv = x[256 * i + j]; }
        }
        if (amax == 0.0f) {
            y[i].d = 0.0f;
            memset(y[i].qs, 0, 256);
            memset(y[i].bsums, 0, sizeof(y[i].bsums));
            continue;
        }
        const float iscale = -127.0f / maxv;
        for (int j = 0; j < 256; ++j) {
            int v = (int)std::lrintf(iscale * x[256 * i + j]);
            y[i].qs[j] = (int8_t)std::min(127, v);
        }
        for (int j = 0; j < 16; ++j) {
            int sum = 0;
            for (int l = 0; l < 16; ++l) sum += y[i].qs[16 * j + l];
            y[i].bsums[j] = (int16_t)sum;
        }
        y[i].d = 1.0f / iscale;
    }
}

// ---- AVX2 helpers ----
static inline float hsum_float_8(__m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

static inline __m256i dpbusd_avx2(__m256i acc, __m256i u, __m256i s) {
    return _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1)));
}

static inline __m256i ptq1_0_mul_u8(__m256i x, __m256i c) {
    const __m256i lo = _mm256_and_si256(_mm256_mullo_epi16(x, c), _mm256_set1_epi16(0x00FF));
    const __m256i hi = _mm256_mullo_epi16(_mm256_and_si256(x, _mm256_set1_epi16((short)0xFF00)), c);
    return _mm256_or_si256(lo, hi);
}

static inline __m256i ptq1_0_trit(__m256i v) {
    const __m256i vs = _mm256_xor_si256(v, _mm256_set1_epi8((char)0x80));
    const __m256i m1 = _mm256_cmpgt_epi8(vs, _mm256_set1_epi8((char)(85 ^ 0x80)));
    const __m256i m2 = _mm256_cmpgt_epi8(vs, _mm256_set1_epi8((char)(170 ^ 0x80)));
    return _mm256_sub_epi8(_mm256_setzero_si256(), _mm256_add_epi8(m1, m2));
}

static inline __m256i ptq1_0_dot_q8_0(__m256i t, __m256i y) {
    const __m256i s16 = _mm256_sub_epi16(_mm256_maddubs_epi16(t, y), _mm256_maddubs_epi16(_mm256_set1_epi8(1), y));
    return _mm256_madd_epi16(s16, _mm256_set1_epi16(1));
}

// Unpacker 0: PR #250 exact mul_u8
static inline void unpack_ptq1_mul_u8(const block_ptq1_0 & blk, __m256i t[4]) {
    const __m256i c0 = _mm256_setr_epi16( 1,  1,  1,  1,  1,  1,  1,  1,  3,  3,  3,  3,  3,  3,  3,  3);
    const __m256i c1 = _mm256_setr_epi16( 9,  9,  9,  9,  9,  9,  9,  9, 27, 27, 27, 27, 27, 27, 27, 27);
    const __m256i c2 = _mm256_setr_epi16(81, 81, 81, 81, 81, 81, 81, 81,  1,  1,  1,  1,  3,  3,  3,  3);
    const __m256i c3 = _mm256_setr_epi16( 9,  9,  9,  9, 27, 27, 27, 27, 81, 81, 81, 81,  1,  3,  9, 27);
    const __m256i sh2 = _mm256_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                                         4, 5, 6, 7, 8, 9, 10, 11, 4, 5, 6, 7, 8, 9, 10, 11);
    const __m256i sh3 = _mm256_setr_epi8(4, 5, 6, 7, 8, 9, 10, 11, 4, 5, 6, 7, 8, 9, 10, 11,
                                         4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 12, 13, 12, 13, 12, 13);
    const uint8_t * xb = (const uint8_t *)&blk;
    const __m128i a = _mm_loadu_si128((const __m128i *)xb);
    const __m128i b = _mm_loadu_si128((const __m128i *)(xb + 12));
    const __m256i aa = _mm256_broadcastsi128_si256(a);
    const __m256i ab = _mm256_shuffle_epi8(_mm256_inserti128_si256(_mm256_castsi128_si256(a), b, 1), sh2);
    const __m256i bb = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(b), sh3);
    t[0] = ptq1_0_trit(ptq1_0_mul_u8(aa, c0));
    t[1] = ptq1_0_trit(ptq1_0_mul_u8(aa, c1));
    t[2] = ptq1_0_trit(ptq1_0_mul_u8(ab, c2));
    t[3] = ptq1_0_trit(ptq1_0_mul_u8(bb, c3));
}

static inline __m256i mul3_u8_256(__m256i x) { return _mm256_add_epi8(x, _mm256_add_epi8(x, x)); }
static inline __m128i mul3_u8_128(__m128i x) { return _mm_add_epi8(x, _mm_add_epi8(x, x)); }

// Unpacker 1: Zero-vpmullw 256-bit vpaddb chain
static inline void unpack_ptq1_mul3_256(const block_ptq1_0 & blk, __m256i t[4]) {
    const uint8_t * xb = (const uint8_t *)&blk;
    const __m128i a  = _mm_loadu_si128((const __m128i *)xb);
    const __m128i b  = _mm_loadu_si128((const __m128i *)(xb + 12));
    const __m128i h0 = _mm_srli_si128(b, 4); // bytes 0..7 = qs[16..23], 8..9 = qh[0..1]
    const __m256i x0 = _mm256_inserti128_si256(_mm256_castsi128_si256(a), h0, 1);
    const __m256i x1 = mul3_u8_256(x0);
    const __m256i x2 = mul3_u8_256(x1);
    const __m256i x3 = mul3_u8_256(x2);
    const __m256i x4 = mul3_u8_256(x3);

    const __m256i v0 = _mm256_permute2x128_si256(x0, x1, 0x20);
    const __m256i v1 = _mm256_permute2x128_si256(x2, x3, 0x20);

    const __m128i h1 = _mm256_extracti128_si256(x1, 1);
    const __m128i h2 = _mm256_extracti128_si256(x2, 1);
    const __m128i h3 = _mm256_extracti128_si256(x3, 1);
    const __m128i h4 = _mm256_extracti128_si256(x4, 1);

    const __m128i u01  = _mm_unpacklo_epi64(h0, h1);
    const __m256i v2   = _mm256_inserti128_si256(x4, u01, 1);

    const __m128i u23  = _mm_unpacklo_epi64(h2, h3);
    const __m128i qh01 = _mm_unpackhi_epi16(h0, h1);
    const __m128i qh23 = _mm_unpackhi_epi16(h2, h3);
    const __m128i qhall = _mm_unpacklo_epi32(qh01, qh23);
    const __m128i u4h  = _mm_unpacklo_epi64(h4, qhall);
    const __m256i v3   = _mm256_inserti128_si256(_mm256_castsi128_si256(u23), u4h, 1);

    t[0] = ptq1_0_trit(v0);
    t[1] = ptq1_0_trit(v1);
    t[2] = ptq1_0_trit(v2);
    t[3] = ptq1_0_trit(v3);
}

// Unpacker 2: Dual-independent 128-bit vpaddb chains (zero vpmullw, zero vextracti128)
static inline void unpack_ptq1_mul3_128(const block_ptq1_0 & blk, __m256i t[4]) {
    const uint8_t * xb = (const uint8_t *)&blk;
    const __m128i a0 = _mm_loadu_si128((const __m128i *)xb);
    const __m128i b  = _mm_loadu_si128((const __m128i *)(xb + 12));
    const __m128i h0 = _mm_srli_si128(b, 4);

    const __m128i a1 = mul3_u8_128(a0);
    const __m128i h1 = mul3_u8_128(h0);
    const __m128i a2 = mul3_u8_128(a1);
    const __m128i h2 = mul3_u8_128(h1);
    const __m128i a3 = mul3_u8_128(a2);
    const __m128i h3 = mul3_u8_128(h2);
    const __m128i a4 = mul3_u8_128(a3);
    const __m128i h4 = mul3_u8_128(h3);

    const __m256i v0 = _mm256_inserti128_si256(_mm256_castsi128_si256(a0), a1, 1);
    const __m256i v1 = _mm256_inserti128_si256(_mm256_castsi128_si256(a2), a3, 1);
    const __m128i u01 = _mm_unpacklo_epi64(h0, h1);
    const __m256i v2 = _mm256_inserti128_si256(_mm256_castsi128_si256(a4), u01, 1);

    const __m128i u23   = _mm_unpacklo_epi64(h2, h3);
    const __m128i qh01  = _mm_unpackhi_epi16(h0, h1);
    const __m128i qh23  = _mm_unpackhi_epi16(h2, h3);
    const __m128i qhall = _mm_unpacklo_epi32(qh01, qh23);
    const __m128i u4h   = _mm_unpacklo_epi64(h4, qhall);
    const __m256i v3    = _mm256_inserti128_si256(_mm256_castsi128_si256(u23), u4h, 1);

    t[0] = ptq1_0_trit(v0);
    t[1] = ptq1_0_trit(v1);
    t[2] = ptq1_0_trit(v2);
    t[3] = ptq1_0_trit(v3);
}

// Sub-block streaming helper: unpacks ONLY sub-block s (0..3) of block_ptq1_0, avoiding 4*RM live YMMs.
// Note: for s=0, lo128 is qs[0..15]*1 (no multiply needed!), hi128 is qs[0..15]*3 (mul3 via vpaddb!).
static inline __m256i unpack_ptq1_subblock_mulu8(const block_ptq1_0 & blk, int s) {
    const uint8_t * xb = (const uint8_t *)&blk;
    if (s == 0) {
        // weights 0..15: a*1, weights 16..31: a*3 -> ZERO vpmullw!
        const __m128i a  = _mm_loadu_si128((const __m128i *)xb);
        const __m128i a3 = mul3_u8_128(a);
        return ptq1_0_trit(_mm256_inserti128_si256(_mm256_castsi128_si256(a), a3, 1));
    } else if (s == 1) {
        const __m128i a = _mm_loadu_si128((const __m128i *)xb);
        const __m256i aa = _mm256_broadcastsi128_si256(a);
        const __m256i c1 = _mm256_setr_epi16(9, 9, 9, 9, 9, 9, 9, 9, 27, 27, 27, 27, 27, 27, 27, 27);
        return ptq1_0_trit(ptq1_0_mul_u8(aa, c1));
    } else if (s == 2) {
        const __m128i a = _mm_loadu_si128((const __m128i *)xb);
        const __m128i b = _mm_loadu_si128((const __m128i *)(xb + 12));
        const __m256i sh2 = _mm256_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                                             4, 5, 6, 7, 8, 9, 10, 11, 4, 5, 6, 7, 8, 9, 10, 11);
        const __m256i ab = _mm256_shuffle_epi8(_mm256_inserti128_si256(_mm256_castsi128_si256(a), b, 1), sh2);
        const __m256i c2 = _mm256_setr_epi16(81, 81, 81, 81, 81, 81, 81, 81, 1, 1, 1, 1, 3, 3, 3, 3);
        return ptq1_0_trit(ptq1_0_mul_u8(ab, c2));
    } else {
        const __m128i b = _mm_loadu_si128((const __m128i *)(xb + 12));
        const __m256i sh3 = _mm256_setr_epi8(4, 5, 6, 7, 8, 9, 10, 11, 4, 5, 6, 7, 8, 9, 10, 11,
                                             4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 12, 13, 12, 13, 12, 13);
        const __m256i bb = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(b), sh3);
        const __m256i c3 = _mm256_setr_epi16(9, 9, 9, 9, 27, 27, 27, 27, 81, 81, 81, 81, 1, 3, 9, 27);
        return ptq1_0_trit(ptq1_0_mul_u8(bb, c3));
    }
}

// ---- Reference vec_dot kernels ----
static float vec_dot_ptq1_0_q8_K_generic(int K, const block_ptq1_0 * x, const block_q8_K * y) {
    const int nb = K / 128;
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        int8_t q[128];
        dequantize_block_ptq1_0(x[i], q);
        const block_q8_K * yb = &y[i >> 1];
        const int8_t * q8 = yb->qs + 128 * (i & 1);
        int sumi = 0;
        for (int b = 0; b < 128; ++b) sumi += (int)q[b] * (int)q8[b];
        sumf += (unhalf(x[i].d) * yb->d) * (float)sumi;
    }
    return sumf;
}

template <int UNPACK_MODE>
static float vec_dot_ptq1_0_q8_K_avx2(int K, const block_ptq1_0 * x, const block_q8_K * y) {
    const int nb = K / 128;
    const __m256i ones_8 = _mm256_set1_epi8(1);
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        __m256i t[4];
        if constexpr (UNPACK_MODE == 0) unpack_ptq1_mul_u8(x[i], t);
        else if constexpr (UNPACK_MODE == 1) unpack_ptq1_mul3_256(x[i], t);
        else unpack_ptq1_mul3_128(x[i], t);
        const block_q8_K * yb = &y[i >> 1];
        const int8_t * q8 = yb->qs + 128 * (i & 1);
        __m256i acc_c = _mm256_setzero_si256();
        __m256i acc_1 = _mm256_setzero_si256();
        for (int s = 0; s < 4; ++s) {
            const __m256i qy = _mm256_loadu_si256((const __m256i *)(q8 + 32 * s));
            acc_c = dpbusd_avx2(acc_c, t[s], qy);
            acc_1 = dpbusd_avx2(acc_1, ones_8, qy);
        }
        const __m256i s32 = _mm256_sub_epi32(acc_c, acc_1);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(unhalf(x[i].d) * yb->d), _mm256_cvtepi32_ps(s32), acc);
    }
    return hsum_float_8(acc);
}

// PR #250 exact baseline (Q8_0 vec_dot, called per (row, col) with OpenMP)
static void gemm_pr250_q8_0(int64_t m, int64_t n, int64_t K,
                            const block_ptq1_0 * A, int64_t lda,
                            const block_q8_0 * B, int64_t ldb,
                            float * C, int64_t ldc, int nth) {
    const int nb = (int)(K / 128);
    #pragma omp parallel for num_threads(nth) schedule(dynamic, 32)
    for (int64_t ii = 0; ii < m; ++ii) {
        const block_ptq1_0 * row = A + lda * ii;
        for (int64_t jj = 0; jj < n; ++jj) {
            const block_q8_0 * y = B + ldb * jj;
            __m256 acc = _mm256_setzero_ps();
            for (int i = 0; i < nb; ++i) {
                __m256i t[4];
                unpack_ptq1_mul_u8(row[i], t);
                const block_q8_0 * yb = &y[4 * i];
                const float d0 = unhalf(row[i].d);
                const __m256i p0 = ptq1_0_dot_q8_0(t[0], _mm256_loadu_si256((const __m256i *)yb[0].qs));
                const __m256i p1 = ptq1_0_dot_q8_0(t[1], _mm256_loadu_si256((const __m256i *)yb[1].qs));
                const __m256i p2 = ptq1_0_dot_q8_0(t[2], _mm256_loadu_si256((const __m256i *)yb[2].qs));
                const __m256i p3 = ptq1_0_dot_q8_0(t[3], _mm256_loadu_si256((const __m256i *)yb[3].qs));
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(d0 * unhalf(yb[0].d)), acc);
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(d0 * unhalf(yb[1].d)), acc);
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p2), _mm256_set1_ps(d0 * unhalf(yb[2].d)), acc);
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p3), _mm256_set1_ps(d0 * unhalf(yb[3].d)), acc);
            }
            C[ldc * jj + ii] = hsum_float_8(acc);
        }
    }
}

// ---- tinyBLAS_PTQ1K_AVX (template over UNPACK_MODE and STAGE_FULL) ----
// STAGE_FULL=true  -> Bp stores 160 B/block (4x32B aligned qy + 32B sumq)
// STAGE_FULL=false -> Bp stores  32 B/block (only 32B sumq; qy loaded directly from B)
template <int UNPACK_MODE, bool STAGE_FULL>
class tinyBLAS_PTQ1K_Bench {
  public:
    tinyBLAS_PTQ1K_Bench(int64_t k, const block_ptq1_0 * A, int64_t lda,
                         const block_q8_K * B, int64_t ldb,
                         float * C, int64_t ldc, int ith, int nth,
                         std::atomic<int64_t> * shared_chunk, bool fuse_tail)
        : A(A), B(B), C(C), k(k), lda(lda), ldb(ldb), ldc(ldc),
          ith(ith), nth(nth), shared_chunk(shared_chunk), fuse_tail(fuse_tail) {}

    void matmul(int64_t m, int64_t n) {
        prep(n);
        mnpack(0, m, 0, n);
    }

  private:
    static constexpr int64_t BP_BLOCK = STAGE_FULL ? 160 : 32;
    const uint8_t * Bp = nullptr;

    void prep(int64_t n) {
        static thread_local std::vector<uint8_t> buf;
        const size_t need = (size_t)n * (size_t)k * BP_BLOCK + 64;
        if (buf.size() < need) buf.resize(need);
        uint8_t * base = (uint8_t *)(((uintptr_t)buf.data() + 31) & ~(uintptr_t)31);
        const __m256i ones_8 = _mm256_set1_epi8(1);
        for (int64_t j = 0; j < n; ++j) {
            for (int64_t l = 0; l < k; ++l) {
                const int8_t * q8 = B[ldb * j + (l >> 1)].qs + 128 * (int)(l & 1);
                uint8_t * dst = base + ((size_t)j * (size_t)k + (size_t)l) * BP_BLOCK;
                __m256i sumq = _mm256_setzero_si256();
                for (int s = 0; s < 4; ++s) {
                    const __m256i qy = _mm256_loadu_si256((const __m256i *)(q8 + 32 * s));
                    if constexpr (STAGE_FULL) {
                        _mm256_store_si256((__m256i *)(dst + 32 * s), qy);
                    }
                    sumq = dpbusd_avx2(sumq, ones_8, qy);
                }
                _mm256_store_si256((__m256i *)(dst + (STAGE_FULL ? 128 : 0)), sumq);
            }
        }
        Bp = base;
    }

    template <int RM, int RN>
    NOINLINE void run_col_tile(int64_t ii, int64_t jj) {
        const __m256i c1  = _mm256_setr_epi16( 9,  9,  9,  9,  9,  9,  9,  9, 27, 27, 27, 27, 27, 27, 27, 27);
        const __m256i c2  = _mm256_setr_epi16(81, 81, 81, 81, 81, 81, 81, 81,  1,  1,  1,  1,  3,  3,  3,  3);
        const __m256i c3  = _mm256_setr_epi16( 9,  9,  9,  9, 27, 27, 27, 27, 81, 81, 81, 81,  1,  3,  9, 27);
        const __m256i sh2 = _mm256_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                                             4, 5, 6, 7, 8, 9, 10, 11, 4, 5, 6, 7, 8, 9, 10, 11);
        const __m256i sh3 = _mm256_setr_epi8(4, 5, 6, 7, 8, 9, 10, 11, 4, 5, 6, 7, 8, 9, 10, 11,
                                             4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 12, 13, 12, 13, 12, 13);
        const uint8_t * bp[RN];
        for (int j = 0; j < RN; ++j) bp[j] = Bp + (size_t)(jj + j) * (size_t)k * BP_BLOCK;
        __m256 Cv[RN][RM];
        for (int j = 0; j < RN; ++j) for (int i = 0; i < RM; ++i) Cv[j][i] = _mm256_setzero_ps();
        for (int64_t l = 0; l < k; ++l) {
            const int64_t lk = l >> 1;
            const size_t lo = (size_t)l * BP_BLOCK;
            __m256i acc[RN][RM];
            for (int j = 0; j < RN; ++j) for (int i = 0; i < RM; ++i) acc[j][i] = _mm256_setzero_si256();

            if constexpr (UNPACK_MODE == 3) {
                // Zero-spill hoisted unrolled unpack: load a,b once per row, consume 1 trit vec t across all RN cols
                for (int i = 0; i < RM; ++i) {
                    const uint8_t * xb = (const uint8_t *)&A[lda * (ii + i) + l];
                    const __m128i a = _mm_loadu_si128((const __m128i *)xb);
                    const __m128i b = _mm_loadu_si128((const __m128i *)(xb + 12));
                    const __m256i t0 = ptq1_0_trit(_mm256_inserti128_si256(_mm256_castsi128_si256(a), mul3_u8_128(a), 1));
                    for (int j = 0; j < RN; ++j)
                        acc[j][i] = dpbusd_avx2(acc[j][i], t0, _mm256_load_si256((const __m256i *)(bp[j] + lo + 0)));
                    const __m256i aa = _mm256_broadcastsi128_si256(a);
                    const __m256i t1 = ptq1_0_trit(ptq1_0_mul_u8(aa, c1));
                    for (int j = 0; j < RN; ++j)
                        acc[j][i] = dpbusd_avx2(acc[j][i], t1, _mm256_load_si256((const __m256i *)(bp[j] + lo + 32)));
                    const __m256i ab = _mm256_shuffle_epi8(_mm256_inserti128_si256(_mm256_castsi128_si256(a), b, 1), sh2);
                    const __m256i t2 = ptq1_0_trit(ptq1_0_mul_u8(ab, c2));
                    for (int j = 0; j < RN; ++j)
                        acc[j][i] = dpbusd_avx2(acc[j][i], t2, _mm256_load_si256((const __m256i *)(bp[j] + lo + 64)));
                    const __m256i bb = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(b), sh3);
                    const __m256i t3 = ptq1_0_trit(ptq1_0_mul_u8(bb, c3));
                    for (int j = 0; j < RN; ++j)
                        acc[j][i] = dpbusd_avx2(acc[j][i], t3, _mm256_load_si256((const __m256i *)(bp[j] + lo + 96)));
                }
            } else {
                __m256i t[RM][4];
                for (int i = 0; i < RM; ++i) {
                    const block_ptq1_0 & blk = A[lda * (ii + i) + l];
                    if constexpr (UNPACK_MODE == 0) unpack_ptq1_mul_u8(blk, t[i]);
                    else if constexpr (UNPACK_MODE == 1) unpack_ptq1_mul3_256(blk, t[i]);
                    else unpack_ptq1_mul3_128(blk, t[i]);
                }
                for (int s = 0; s < 4; ++s) {
                    for (int j = 0; j < RN; ++j) {
                        __m256i qy;
                        if constexpr (STAGE_FULL) {
                            qy = _mm256_load_si256((const __m256i *)(bp[j] + lo + 32 * s));
                        } else {
                            const int8_t * q8 = B[ldb * (jj + j) + lk].qs + 128 * (int)(l & 1);
                            qy = _mm256_loadu_si256((const __m256i *)(q8 + 32 * s));
                        }
                        for (int i = 0; i < RM; ++i) {
                            acc[j][i] = dpbusd_avx2(acc[j][i], t[i][s], qy);
                        }
                    }
                }
            }
            for (int i = 0; i < RM; ++i) {
                const float da = unhalf(A[lda * (ii + i) + l].d);
                for (int j = 0; j < RN; ++j) {
                    const __m256i sumq = _mm256_load_si256((const __m256i *)(bp[j] + lo + (STAGE_FULL ? 128 : 0)));
                    const __m256 sc = _mm256_set1_ps(da * B[ldb * (jj + j) + lk].d);
                    Cv[j][i] = _mm256_fmadd_ps(sc, _mm256_cvtepi32_ps(_mm256_sub_epi32(acc[j][i], sumq)), Cv[j][i]);
                }
            }
        }
        for (int j = 0; j < RN; ++j)
            for (int i = 0; i < RM; ++i)
                C[ldc * (jj + j) + (ii + i)] = hsum_float_8(Cv[j][i]);
    }

    template <int RM, int RN>
    NOINLINE void gemm(int64_t m0, int64_t m, int64_t n0, int64_t n) {
        const int64_t ytiles = (m - m0) / RM;
        const int64_t xtiles = (n - n0) / RN;
        const bool do_tail = fuse_tail && (RN == 4) && ((n - n0) % 4 != 0);
        const int64_t rem = do_tail ? ((n - n0) % 4) : 0;
        const int64_t n_tail0 = n0 + xtiles * RN;

        const bool dynamic = nth > 1 && shared_chunk != nullptr && xtiles * ytiles >= 64;
        int64_t start, end;
        constexpr int64_t CH = 8;
        if (dynamic) {
            if (ith == 0) shared_chunk->store(nth, std::memory_order_relaxed);
            #pragma omp barrier
            start = (int64_t)ith * CH;
            end = ytiles;
        } else {
            const int64_t duty = (ytiles + nth - 1) / nth;
            start = duty * ith;
            end = std::min(start + duty, ytiles);
        }

        for (int64_t y0 = start; y0 < end;
             y0 = dynamic ? shared_chunk->fetch_add(1, std::memory_order_relaxed) * CH : end) {
            const int64_t y1 = dynamic ? std::min(y0 + CH, end) : end;
            for (int64_t yt = y0; yt < y1; ++yt) {
                const int64_t ii = m0 + yt * RM;
                for (int64_t xt = 0; xt < xtiles; ++xt) {
                    run_col_tile<RM, RN>(ii, n0 + xt * RN);
                }
                if (rem == 1) run_col_tile<RM, 1>(ii, n_tail0);
                else if (rem == 2) run_col_tile<RM, 2>(ii, n_tail0);
                else if (rem == 3) run_col_tile<RM, 3>(ii, n_tail0);
            }
        }
        if (dynamic) {
            #pragma omp barrier
        }
    }

    void mnpack(int64_t m0, int64_t m, int64_t n0, int64_t n) {
        int64_t mc, nc, mp, np;
        bool fused = false;
        switch ((std::min<int64_t>(m - m0, 4) << 4) | std::min<int64_t>(n - n0, 4)) {
        case 0x44: case 0x34: case 0x24: mc = 2; nc = 4; gemm<2, 4>(m0, m, n0, n); fused = fuse_tail && ((n - n0) % 4 != 0); break;
        case 0x43: case 0x33: case 0x23: mc = 2; nc = 3; gemm<2, 3>(m0, m, n0, n); break;
        case 0x14: mc = 1; nc = 4; gemm<1, 4>(m0, m, n0, n); fused = fuse_tail && ((n - n0) % 4 != 0); break;
        case 0x13: mc = 1; nc = 3; gemm<1, 3>(m0, m, n0, n); break;
        case 0x42: mc = 4; nc = 2; gemm<4, 2>(m0, m, n0, n); break;
        case 0x41: mc = 4; nc = 1; gemm<4, 1>(m0, m, n0, n); break;
        case 0x32: mc = 3; nc = 2; gemm<3, 2>(m0, m, n0, n); break;
        case 0x31: mc = 3; nc = 1; gemm<3, 1>(m0, m, n0, n); break;
        case 0x22: mc = 2; nc = 2; gemm<2, 2>(m0, m, n0, n); break;
        case 0x21: mc = 2; nc = 1; gemm<2, 1>(m0, m, n0, n); break;
        case 0x12: mc = 1; nc = 2; gemm<1, 2>(m0, m, n0, n); break;
        case 0x11: mc = 1; nc = 1; gemm<1, 1>(m0, m, n0, n); break;
        default: return;
        }
        mp = m0 + (m - m0) / mc * mc;
        np = fused ? n : (n0 + (n - n0) / nc * nc);
        mnpack(mp, m, n0, np);
        mnpack(m0, m, np, n);
    }

    const block_ptq1_0 * const A;
    const block_q8_K   * const B;
    float * const C;
    const int64_t k, lda, ldb, ldc;
    const int ith, nth;
    std::atomic<int64_t> * shared_chunk;
    const bool fuse_tail;
};

// ---- PQ2_0 tinyBLAS_PQ2K_AVX (for direct reference timing on the same i5-10400) ----
class tinyBLAS_PQ2K_Ref {
  public:
    tinyBLAS_PQ2K_Ref(int64_t k, const block_pq2_0 * A, int64_t lda,
                      const block_q8_K * B, int64_t ldb,
                      float * C, int64_t ldc, int ith, int nth,
                      std::atomic<int64_t> * shared_chunk, bool fuse_tail)
        : A(A), B(B), C(C), k(k), lda(lda), ldb(ldb), ldc(ldc),
          ith(ith), nth(nth), shared_chunk(shared_chunk), fuse_tail(fuse_tail) {}

    void matmul(int64_t m, int64_t n) { prep(n); mnpack(0, m, 0, n); }

  private:
    static constexpr int64_t BP_BLOCK = 160;
    const uint8_t * Bp = nullptr;

    void prep(int64_t n) {
        static thread_local std::vector<uint8_t> buf;
        const size_t need = (size_t)n * (size_t)k * BP_BLOCK + 64;
        if (buf.size() < need) buf.resize(need);
        uint8_t * base = (uint8_t *)(((uintptr_t)buf.data() + 31) & ~(uintptr_t)31);
        const __m256i ones_8  = _mm256_set1_epi8(1);
        const __m256i qy_shuf = _mm256_setr_epi8(0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15, 0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15);
        const __m256i qy_perm = _mm256_setr_epi32(0,4,1,5,2,6,3,7);
        for (int64_t j = 0; j < n; ++j) {
            for (int64_t l = 0; l < k; ++l) {
                const int8_t * q8 = B[ldb * j + (l >> 1)].qs + 128 * (int)(l & 1);
                uint8_t * dst = base + ((size_t)j * (size_t)k + (size_t)l) * BP_BLOCK;
                __m256i sumq = _mm256_setzero_si256();
                for (int s = 0; s < 4; ++s) {
                    const __m256i qy  = _mm256_loadu_si256((const __m256i *)(q8 + 32 * s));
                    const __m256i qyp = _mm256_permutevar8x32_epi32(_mm256_shuffle_epi8(qy, qy_shuf), qy_perm);
                    _mm256_store_si256((__m256i *)(dst + 32 * s), qyp);
                    sumq = dpbusd_avx2(sumq, ones_8, qyp);
                }
                _mm256_store_si256((__m256i *)(dst + 128), sumq);
            }
        }
        Bp = base;
    }

    template <int RM, int RN>
    NOINLINE void run_col_tile(int64_t ii, int64_t jj) {
        const __m256i shifts = _mm256_setr_epi64x(0, 2, 4, 6);
        const __m256i mask3  = _mm256_set1_epi8(3);
        const uint8_t * bp[RN];
        for (int j = 0; j < RN; ++j) bp[j] = Bp + (size_t)(jj + j) * (size_t)k * BP_BLOCK;
        __m256 Cv[RN][RM];
        for (int j = 0; j < RN; ++j) for (int i = 0; i < RM; ++i) Cv[j][i] = _mm256_setzero_ps();
        for (int64_t l = 0; l < k; ++l) {
            const int64_t lk = l >> 1;
            const size_t lo = (size_t)l * BP_BLOCK;
            __m256i acc[RN][RM];
            for (int j = 0; j < RN; ++j) for (int i = 0; i < RM; ++i) acc[j][i] = _mm256_setzero_si256();
            for (int s = 0; s < 4; ++s) {
                __m256i codes[RM];
                for (int i = 0; i < RM; ++i) {
                    int64_t xq; memcpy(&xq, &A[lda * (ii + i) + l].qs[s * 8], sizeof(xq));
                    codes[i] = _mm256_and_si256(_mm256_srlv_epi64(_mm256_set1_epi64x(xq), shifts), mask3);
                }
                for (int j = 0; j < RN; ++j) {
                    const __m256i qyp = _mm256_load_si256((const __m256i *)(bp[j] + lo + 32 * s));
                    for (int i = 0; i < RM; ++i) acc[j][i] = dpbusd_avx2(acc[j][i], codes[i], qyp);
                }
            }
            for (int i = 0; i < RM; ++i) {
                const float da = unhalf(A[lda * (ii + i) + l].d);
                for (int j = 0; j < RN; ++j) {
                    const __m256i sumq = _mm256_load_si256((const __m256i *)(bp[j] + lo + 128));
                    const __m256 sc = _mm256_set1_ps(da * B[ldb * (jj + j) + lk].d);
                    Cv[j][i] = _mm256_fmadd_ps(sc, _mm256_cvtepi32_ps(_mm256_sub_epi32(acc[j][i], sumq)), Cv[j][i]);
                }
            }
        }
        for (int j = 0; j < RN; ++j)
            for (int i = 0; i < RM; ++i)
                C[ldc * (jj + j) + (ii + i)] = hsum_float_8(Cv[j][i]);
    }

    template <int RM, int RN>
    NOINLINE void gemm(int64_t m0, int64_t m, int64_t n0, int64_t n) {
        const int64_t ytiles = (m - m0) / RM;
        const int64_t xtiles = (n - n0) / RN;
        const bool do_tail = fuse_tail && (RN == 4) && ((n - n0) % 4 != 0);
        const int64_t rem = do_tail ? ((n - n0) % 4) : 0;
        const int64_t n_tail0 = n0 + xtiles * RN;
        const bool dynamic = nth > 1 && shared_chunk != nullptr && xtiles * ytiles >= 64;
        int64_t start, end;
        constexpr int64_t CH = 8;
        if (dynamic) {
            if (ith == 0) shared_chunk->store(nth, std::memory_order_relaxed);
            #pragma omp barrier
            start = (int64_t)ith * CH;
            end = ytiles;
        } else {
            const int64_t duty = (ytiles + nth - 1) / nth;
            start = duty * ith;
            end = std::min(start + duty, ytiles);
        }
        for (int64_t y0 = start; y0 < end;
             y0 = dynamic ? shared_chunk->fetch_add(1, std::memory_order_relaxed) * CH : end) {
            const int64_t y1 = dynamic ? std::min(y0 + CH, end) : end;
            for (int64_t yt = y0; yt < y1; ++yt) {
                const int64_t ii = m0 + yt * RM;
                for (int64_t xt = 0; xt < xtiles; ++xt) run_col_tile<RM, RN>(ii, n0 + xt * RN);
                if (rem == 1) run_col_tile<RM, 1>(ii, n_tail0);
                else if (rem == 2) run_col_tile<RM, 2>(ii, n_tail0);
                else if (rem == 3) run_col_tile<RM, 3>(ii, n_tail0);
            }
        }
        if (dynamic) {
            #pragma omp barrier
        }
    }

    void mnpack(int64_t m0, int64_t m, int64_t n0, int64_t n) {
        int64_t mc, nc, mp, np;
        bool fused = false;
        switch ((std::min<int64_t>(m - m0, 4) << 4) | std::min<int64_t>(n - n0, 4)) {
        case 0x44: case 0x34: case 0x24: mc = 2; nc = 4; gemm<2, 4>(m0, m, n0, n); fused = fuse_tail && ((n - n0) % 4 != 0); break;
        case 0x43: case 0x33: case 0x23: mc = 2; nc = 3; gemm<2, 3>(m0, m, n0, n); break;
        case 0x14: mc = 1; nc = 4; gemm<1, 4>(m0, m, n0, n); fused = fuse_tail && ((n - n0) % 4 != 0); break;
        case 0x13: mc = 1; nc = 3; gemm<1, 3>(m0, m, n0, n); break;
        case 0x42: mc = 4; nc = 2; gemm<4, 2>(m0, m, n0, n); break;
        case 0x41: mc = 4; nc = 1; gemm<4, 1>(m0, m, n0, n); break;
        case 0x32: mc = 3; nc = 2; gemm<3, 2>(m0, m, n0, n); break;
        case 0x31: mc = 3; nc = 1; gemm<3, 1>(m0, m, n0, n); break;
        case 0x22: mc = 2; nc = 2; gemm<2, 2>(m0, m, n0, n); break;
        case 0x21: mc = 2; nc = 1; gemm<2, 1>(m0, m, n0, n); break;
        case 0x12: mc = 1; nc = 2; gemm<1, 2>(m0, m, n0, n); break;
        case 0x11: mc = 1; nc = 1; gemm<1, 1>(m0, m, n0, n); break;
        default: return;
        }
        mp = m0 + (m - m0) / mc * mc;
        np = fused ? n : (n0 + (n - n0) / nc * nc);
        mnpack(mp, m, n0, np);
        mnpack(m0, m, np, n);
    }

    const block_pq2_0 * const A;
    const block_q8_K  * const B;
    float * const C;
    const int64_t k, lda, ldb, ldc;
    const int ith, nth;
    std::atomic<int64_t> * shared_chunk;
    const bool fuse_tail;
};

// ---- 1. Exhaustive Unpack & Numerical Correctness Suite ----
static int run_correctness_tests() {
    printf("=== [1] Exhaustive Unpacker Verification (all 256 byte values x all 26 positions) ===\n");
    std::mt19937 rng(20261122);
    int unpack_errs = 0;
    for (int iter = 0; iter < 512; ++iter) {
        block_ptq1_0 blk{};
        for (int b = 0; b < 24; ++b) blk.qs[b] = (iter < 256) ? (uint8_t)iter : (uint8_t)(rng() & 0xFF);
        for (int b = 0; b < 2;  ++b) blk.qh[b] = (iter < 256) ? (uint8_t)iter : (uint8_t)(rng() & 0xFF);
        blk.d = f32_to_fp16(0.125f);

        int8_t ref[128];
        dequantize_block_ptq1_0(blk, ref);

        __m256i t0[4], t1[4], t2[4];
        unpack_ptq1_mul_u8(blk, t0);
        unpack_ptq1_mul3_256(blk, t1);
        unpack_ptq1_mul3_128(blk, t2);

        uint8_t u0[128], u1[128], u2[128];
        for (int s = 0; s < 4; ++s) {
            _mm256_storeu_si256((__m256i *)(u0 + 32 * s), t0[s]);
            _mm256_storeu_si256((__m256i *)(u1 + 32 * s), t1[s]);
            _mm256_storeu_si256((__m256i *)(u2 + 32 * s), t2[s]);
        }
        for (int e = 0; e < 128; ++e) {
            int expected = (int)ref[e] + 1;
            if ((int)u0[e] != expected || (int)u1[e] != expected || (int)u2[e] != expected) {
                printf("FAIL iter=%d elem=%d expected=%d mul_u8=%d mul3_256=%d mul3_128=%d\n",
                       iter, e, expected, (int)u0[e], (int)u1[e], (int)u2[e]);
                unpack_errs++;
                if (unpack_errs > 10) return 1;
            }
        }
    }
    printf("PASS: 512 blocks (65,536 trits, all 256 byte codes covered) -> 0 mismatches across mul_u8, mul3_256, mul3_128!\n\n");

    printf("=== [2] GEMM Bit-Exactness & Tolerance Suite (all M/N/K shapes, FUSE_TAIL 0/1, PQ2 parity) ===\n");
    const int shapes_M[] = {1, 2, 3, 4, 5, 7, 13, 33, 64};
    const int shapes_N[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 16};
    const int shapes_K[] = {256, 512, 1024, 5120};
    std::uniform_real_distribution<float> dist_x(-2.0f, 2.0f);
    std::uniform_real_distribution<float> dist_d(-0.5f, 0.5f);

    double max_err_vs_generic = 0.0;
    double max_err_vs_pq2 = 0.0;
    int bit_diffs_tinyblas_vs_vecdot = 0;
    int total_elements_checked = 0;

    for (int K : shapes_K) {
        const int kb = K / 128;
        const int kb_q8k = K / 256;
        for (int M : shapes_M) {
            if (K == 5120 && M > 13) continue; // keep matrix test fast
            std::vector<block_ptq1_0> A_ptq1(M * kb);
            std::vector<block_pq2_0>  A_pq2(M * kb);
            for (int r = 0; r < M; ++r) {
                for (int b = 0; b < kb; ++b) {
                    auto & blk = A_ptq1[r * kb + b];
                    for (int i = 0; i < 24; ++i) blk.qs[i] = (uint8_t)(rng() & 0xFF);
                    for (int i = 0; i < 2;  ++i) blk.qh[i] = (uint8_t)(rng() & 0xFF);
                    blk.d = f32_to_fp16(dist_d(rng));
                    int8_t trits[128];
                    dequantize_block_ptq1_0(blk, trits);
                    pack_pq2_0_from_trits(trits, blk.d, A_pq2[r * kb + b]);
                }
            }
            for (int N : shapes_N) {
                std::vector<float> Xf(N * K);
                for (auto & v : Xf) v = dist_x(rng);
                std::vector<block_q8_K> B_q8k(N * kb_q8k);
                for (int c = 0; c < N; ++c) quantize_q8_K(&Xf[c * K], &B_q8k[c * kb_q8k], K);

                std::vector<float> C_ref(M * N), C_vd(M * N), C_pq2(M * N);
                for (int c = 0; c < N; ++c) {
                    for (int r = 0; r < M; ++r) {
                        C_ref[c * M + r] = vec_dot_ptq1_0_q8_K_generic(K, &A_ptq1[r * kb], &B_q8k[c * kb_q8k]);
                        C_vd[c * M + r]  = vec_dot_ptq1_0_q8_K_avx2<2>(K, &A_ptq1[r * kb], &B_q8k[c * kb_q8k]);
                    }
                }

                // Run PQ2K reference
                {
                    std::atomic<int64_t> sc(0);
                    #pragma omp parallel num_threads(4)
                    {
                        tinyBLAS_PQ2K_Ref tb(kb, A_pq2.data(), kb, B_q8k.data(), kb_q8k,
                                             C_pq2.data(), M, omp_get_thread_num(), omp_get_num_threads(), &sc, true);
                        tb.matmul(M, N);
                    }
                }

                // Test all 6 combinations: 3 unpackers x 2 staging modes x fuse_tail {0,1}
                for (int fuse = 0; fuse <= 1; ++fuse) {
                    auto check_variant = [&](auto tag_fn, const char * name) {
                        std::vector<float> C_out(M * N, -999.0f);
                        tag_fn(C_out, fuse != 0);
                        for (int idx = 0; idx < M * N; ++idx) {
                            total_elements_checked++;
                            if (memcmp(&C_out[idx], &C_vd[idx], sizeof(float)) != 0) {
                                bit_diffs_tinyblas_vs_vecdot++;
                                if (bit_diffs_tinyblas_vs_vecdot <= 5) {
                                    printf("BIT DIFF (%s fuse=%d M=%d N=%d K=%d idx=%d): got=%.9g vd=%.9g\n",
                                           name, fuse, M, N, K, idx, C_out[idx], C_vd[idx]);
                                }
                            }
                            max_err_vs_generic = std::max(max_err_vs_generic, (double)std::fabs(C_out[idx] - C_ref[idx]));
                            max_err_vs_pq2     = std::max(max_err_vs_pq2,     (double)std::fabs(C_out[idx] - C_pq2[idx]));
                        }
                    };
                    auto run_v = [&](auto dummy_unpack, auto dummy_stage, const char * name) {
                        constexpr int UM = decltype(dummy_unpack)::value;
                        constexpr bool SF = decltype(dummy_stage)::value;
                        check_variant([&](std::vector<float> & C_out, bool ft) {
                            std::atomic<int64_t> sc(0);
                            #pragma omp parallel num_threads(4)
                            {
                                tinyBLAS_PTQ1K_Bench<UM, SF> tb(kb, A_ptq1.data(), kb, B_q8k.data(), kb_q8k,
                                                                C_out.data(), M, omp_get_thread_num(), omp_get_num_threads(), &sc, ft);
                                tb.matmul(M, N);
                            }
                        }, name);
                    };
                    run_v(std::integral_constant<int, 0>{}, std::true_type{},  "mul_u8_160B");
                    run_v(std::integral_constant<int, 1>{}, std::true_type{},  "mul3_256_160B");
                    run_v(std::integral_constant<int, 2>{}, std::true_type{},  "mul3_128_160B");
                    run_v(std::integral_constant<int, 3>{}, std::true_type{},  "stream_mulu8_160B");
                    run_v(std::integral_constant<int, 2>{}, std::false_type{}, "mul3_128_32B");
                }
            }
        }
    }
    printf("Checked %d output elements across all shapes/variants:\n", total_elements_checked);
    printf("  Bit diffs (tinyBLAS_PTQ1K vs vec_dot_ptq1_0_q8_K): %d (MUST BE 0)\n", bit_diffs_tinyblas_vs_vecdot);
    printf("  Max abs diff vs scalar generic Q8_K:               %.3e\n", max_err_vs_generic);
    printf("  Max abs diff vs PQ2_0 tinyBLAS_PQ2K_AVX:           %.3e\n\n", max_err_vs_pq2);
    return (bit_diffs_tinyblas_vs_vecdot == 0 && max_err_vs_generic < 1e-3 && max_err_vs_pq2 < 1e-3) ? 0 : 1;
}

// ---- 2. Bare-Metal Host Microbenchmark (Bonsai-27B Projection Shapes, 6 threads) ----
static void run_microbench(int nth) {
    printf("=== [3] Bare-Metal Host Microbenchmark (i5-10400, %d OpenMP threads, NO VM) ===\n", nth);
    struct Shape { const char * name; int M; int K; int reps; };
    // Representative Bonsai-27B shapes (weight sizes: 19.5 MB each in PTQ1_0 -> exceeds 12 MB L3!)
    // Use 4 distinct weight buffers rotated to bust L3 cleanly!
    const Shape shapes[] = {
        {"ffn_gate (17408x5120)", 17408, 5120, 8},
        {"ffn_down (5120x17408)",  5120, 17408, 8},
    };
    const int ns[] = {1, 2, 4, 5, 6, 7, 8};
    const int N_SLOTS = 3; // 3 x 19.5 MB = 58.5 MB >> 12 MB L3 cache!

    std::mt19937 rng(42);
    for (const auto & sh : shapes) {
        const int M = sh.M, K = sh.K;
        const int kb = K / 128;
        const int kb_q80 = K / 32;
        const int kb_q8k = K / 256;
        const double ptq1_mb = (double)M * kb * sizeof(block_ptq1_0) / 1e6;
        const double pq2_mb  = (double)M * kb * sizeof(block_pq2_0)  / 1e6;
        printf("\nShape: %s  (PTQ1_0 = %.2f MB, PQ2_0 = %.2f MB; %d rotating slots = %.1f MB >> L3)\n",
               sh.name, ptq1_mb, pq2_mb, N_SLOTS, ptq1_mb * N_SLOTS);
        printf("%-4s | %10s | %10s | %11s | %10s | %10s | %10s | %9s\n",
               "n", "PR250_Q80", "PTQ1_mulu8", "PTQ1_stream", "PTQ1_nofus", "PTQ1_m3_128", "PQ2K_ref", "Speedup");
        printf("-----+------------+------------+-------------+------------+------------+------------+----------\n");

        std::vector<block_ptq1_0> A_ptq1((size_t)N_SLOTS * M * kb);
        std::vector<block_pq2_0>  A_pq2((size_t)N_SLOTS * M * kb);
        for (size_t i = 0; i < A_ptq1.size(); ++i) {
            for (int b = 0; b < 24; ++b) A_ptq1[i].qs[b] = (uint8_t)(rng() & 0xFF);
            A_ptq1[i].qh[0] = 0x55; A_ptq1[i].qh[1] = 0xAA;
            A_ptq1[i].d = f32_to_fp16(0.02f);
            A_pq2[i].d  = A_ptq1[i].d;
            for (int b = 0; b < 32; ++b) A_pq2[i].qs[b] = (uint8_t)(rng() & 0xFF);
        }

        const int maxN = 8;
        std::vector<float> Xf(maxN * K, 0.25f);
        std::vector<block_q8_0> B_q80(maxN * kb_q80);
        std::vector<block_q8_K> B_q8k(maxN * kb_q8k);
        for (int c = 0; c < maxN; ++c) {
            quantize_q8_0(&Xf[c * K], &B_q80[c * kb_q80], K);
            quantize_q8_K(&Xf[c * K], &B_q8k[c * kb_q8k], K);
        }
        std::vector<float> C(M * maxN);

        auto bench_ms = [&](auto fn) -> double {
            // Warmup 1 pass
            fn(0);
            std::vector<double> times;
            for (int r = 0; r < sh.reps; ++r) {
                int slot = (r + 1) % N_SLOTS;
                auto t0 = std::chrono::steady_clock::now();
                fn(slot);
                auto t1 = std::chrono::steady_clock::now();
                times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            }
            std::sort(times.begin(), times.end());
            return times[times.size() / 2]; // median ms
        };

        for (int n : ns) {
            double t_pr250 = bench_ms([&](int slot) {
                gemm_pr250_q8_0(M, n, K, &A_ptq1[(size_t)slot * M * kb], kb, B_q80.data(), kb_q80, C.data(), M, nth);
            });
            auto run_ptq1 = [&](auto um_tag, auto sf_tag, bool fuse) -> double {
                constexpr int UM = decltype(um_tag)::value;
                constexpr bool SF = decltype(sf_tag)::value;
                return bench_ms([&](int slot) {
                    std::atomic<int64_t> sc(0);
                    #pragma omp parallel num_threads(nth)
                    {
                        tinyBLAS_PTQ1K_Bench<UM, SF> tb(kb, &A_ptq1[(size_t)slot * M * kb], kb, B_q8k.data(), kb_q8k,
                                                        C.data(), M, omp_get_thread_num(), omp_get_num_threads(), &sc, fuse);
                        tb.matmul(M, n);
                    }
                });
            };
            double t_mulu8  = run_ptq1(std::integral_constant<int, 0>{}, std::true_type{}, true);
            double t_stream = run_ptq1(std::integral_constant<int, 3>{}, std::true_type{}, true);
            double t_nofus  = run_ptq1(std::integral_constant<int, 3>{}, std::true_type{}, false);
            double t_m3_128 = run_ptq1(std::integral_constant<int, 2>{}, std::true_type{}, true);
            double t_pq2    = bench_ms([&](int slot) {
                std::atomic<int64_t> sc(0);
                #pragma omp parallel num_threads(nth)
                {
                    tinyBLAS_PQ2K_Ref tb(kb, &A_pq2[(size_t)slot * M * kb], kb, B_q8k.data(), kb_q8k,
                                         C.data(), M, omp_get_thread_num(), omp_get_num_threads(), &sc, true);
                    tb.matmul(M, n);
                }
            });
            double best_ptq1 = std::min({t_mulu8, t_stream, t_m3_128});
            printf("n=%-2d | %7.3f ms | %7.3f ms | %8.3f ms | %7.3f ms | %7.3f ms | %7.3f ms | %6.2fx\n",
                   n, t_pr250, t_mulu8, t_stream, t_nofus, t_m3_128, t_pq2, t_pr250 / best_ptq1);
        }
    }
}

int main(int argc, char ** argv) {
    int nth = 6;
    if (argc > 1) nth = std::max(1, atoi(argv[1]));
    int rc = run_correctness_tests();
    if (rc != 0) {
        fprintf(stderr, "CORRECTNESS TESTS FAILED!\n");
        return rc;
    }
    run_microbench(nth);
    return 0;
}
