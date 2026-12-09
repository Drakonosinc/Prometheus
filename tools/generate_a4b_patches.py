#!/usr/bin/env python3
"""
Prometheus A4b — Deterministic Patch Generator & Verifier (Offline, Zero-VM)
Generates three cleanly isolated, composable patches against PrismML origin/prism (d12ca13bb):
  1. tools/a4b_cpu_gdn_replay.patch     (opt-in LLAMA_GDN_REPLAY_CPU=1)
  2. tools/a4b_tinyblas_ptq1_avx.patch  (PTQ1_0 x Q8_K + tinyBLAS_PTQ1K_AVX + built-in tail fusion)
  3. tools/a4b_ts0_profiler.patch       (opt-in A4B_PROFILE_OPS=1 per-op microsecond profiler)

Never mutates scratch/llama_prism or scratch/llama_prism_prism working trees; verifies every patch
individually and jointly via `git apply --check`.
"""

import difflib
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BASE_TREE = REPO_ROOT / "scratch" / "llama_prism_prism"
TOOLS_DIR = REPO_ROOT / "tools"


def read_text(rel_path: str) -> str:
    p = BASE_TREE / rel_path
    if not p.is_file():
        raise FileNotFoundError(f"Missing base file: {p}")
    return p.read_text(encoding="utf-8").replace("\r\n", "\n")


def replace_once(src: str, old: str, new: str, label: str) -> str:
    count = src.count(old)
    if count != 1:
        raise RuntimeError(f"[{label}] Expected exactly 1 match, found {count}")
    return src.replace(old, new, 1)


def make_diff(rel_path: str, old_text: str, new_text: str) -> str:
    old_lines = old_text.splitlines(keepends=True)
    new_lines = new_text.splitlines(keepends=True)
    diff = list(
        difflib.unified_diff(
            old_lines,
            new_lines,
            fromfile=f"a/{rel_path}",
            tofile=f"b/{rel_path}",
            n=3,
        )
    )
    if not diff:
        raise RuntimeError(f"Empty diff for {rel_path}")
    header = f"diff --git a/{rel_path} b/{rel_path}\n"
    return header + "".join(diff)


def build_gdn_replay_patch() -> str:
    rel = "src/llama-memory-recurrent.cpp"
    orig = read_text(rel)
    old = """    // ARC-LAB: GDN rollback by replay (LLAMA_GDN_REPLAY=0 keeps the snapshot planes). Applies to a single sequence
    // of a qwen35 model whose recurrent layers all run on SYCL; anything else silently keeps the snapshot path.
    // Decided before the tensors are created: in replay mode S gets only planes 0 (base) and 1 (record banks), so
    // planes 2..n_rs_seq are not allocated. The snapshot path keeps the full (1 + n_rs_seq)-plane layout.
    {
        const char * env = getenv("LLAMA_GDN_REPLAY");
        bool on = !(env && atoi(env) == 0) && n_rs_seq > 0 && n_seq_max == 1 && mem_size == 1 && offload &&
                  model.arch == LLM_ARCH_QWEN35 && type_s == GGML_TYPE_F32 &&
                  getenv("GGML_SYCL_GDN_CHUNKED") == nullptr; // the opt-in chunked prefill has no replay variant
        const uint32_t S = hparams.ssm_d_state;
        const uint32_t H = hparams.ssm_dt_rank;
        on = on && S == 128 && H > 0 && hparams.ssm_d_inner == S * H && hparams.n_embd_s() == S * S * H;
        const uint32_t R = H * (2 * S + 1);
        // both banks of n_rs_seq records must fit in one S row
        on = on && (uint64_t) 2 * n_rs_seq * R <= (uint64_t) hparams.n_embd_s();
        bool any = false;
        for (int i = 0; on && i < n_layer; i++) {
            if (filter && !filter(i)) { // same layer selection as the allocation below
                continue;
            }
            any = true;
            ggml_backend_dev_t dev = model.dev_layer(i);
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            on = reg && strcmp(ggml_backend_reg_name(reg), "SYCL") == 0;
        }
        rpl   = on && any;
        rpl_R = rpl ? R : 0;
        if (rpl) {
            LLAMA_LOG_INFO("%s: GDN rollback by replay: on (%u records of %u floats per bank, S planes 2 of %u)\\n", __func__,
                    n_rs_seq, R, 1 + n_rs_seq);
        } else if (n_rs_seq > 0) {
            LLAMA_LOG_INFO("%s: GDN rollback by replay: off (snapshot planes)\\n", __func__);
        }
    }"""

    new = """    // ARC-LAB: GDN rollback by replay (LLAMA_GDN_REPLAY=0 keeps the snapshot planes). Applies to a single sequence
    // of a qwen35 model whose recurrent layers all run on SYCL; anything else silently keeps the snapshot path.
    // Decided before the tensors are created: in replay mode S gets only planes 0 (base) and 1 (record banks), so
    // planes 2..n_rs_seq are not allocated. The snapshot path keeps the full (1 + n_rs_seq)-plane layout.
    // Prometheus A4b opt-in: LLAMA_GDN_REPLAY_CPU=1 enables the already-implemented CPU replay kernel
    // (ggml_compute_forward_gated_delta_net_replay_f32 in ggml-cpu/ops.cpp) for single-sequence CPU runs.
    {
        const char * env = getenv("LLAMA_GDN_REPLAY");
        const char * env_cpu = getenv("LLAMA_GDN_REPLAY_CPU");
        const bool allow_cpu = env_cpu && atoi(env_cpu) != 0;
        bool on = !(env && atoi(env) == 0) && n_rs_seq > 0 && n_seq_max == 1 && mem_size == 1 && (offload || allow_cpu) &&
                  model.arch == LLM_ARCH_QWEN35 && type_s == GGML_TYPE_F32 &&
                  getenv("GGML_SYCL_GDN_CHUNKED") == nullptr; // the opt-in chunked prefill has no replay variant
        const uint32_t S = hparams.ssm_d_state;
        const uint32_t H = hparams.ssm_dt_rank;
        on = on && S == 128 && H > 0 && hparams.ssm_d_inner == S * H && hparams.n_embd_s() == S * S * H;
        const uint32_t R = H * (2 * S + 1);
        // both banks of n_rs_seq records must fit in one S row
        on = on && (uint64_t) 2 * n_rs_seq * R <= (uint64_t) hparams.n_embd_s();
        bool any = false;
        uint32_t n_rec_layers = 0;
        bool uses_cpu = false;
        for (int i = 0; on && i < n_layer; i++) {
            if (filter && !filter(i)) { // same layer selection as the allocation below
                continue;
            }
            any = true;
            n_rec_layers++;
            if (!offload) {
                uses_cpu = true;
                on = allow_cpu;
                continue;
            }
            ggml_backend_dev_t dev = model.dev_layer(i);
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            const char * reg_name = reg ? ggml_backend_reg_name(reg) : nullptr;
            if (reg_name && strcmp(reg_name, "CPU") == 0) {
                uses_cpu = true;
            }
            on = reg_name && (strcmp(reg_name, "SYCL") == 0 || (allow_cpu && strcmp(reg_name, "CPU") == 0));
        }
        const uint64_t plane_bytes = (uint64_t) n_rec_layers * (uint64_t) hparams.n_embd_s() * sizeof(float);
        if (on && uses_cpu) {
            const char * env_min_mb = getenv("LLAMA_GDN_REPLAY_MIN_PLANE_MB");
            int min_mb_raw = (env_min_mb && env_min_mb[0]) ? atoi(env_min_mb) : 64;
            const uint64_t min_plane_mb = (uint64_t) (min_mb_raw > 0 ? min_mb_raw : 0);
            if (plane_bytes < min_plane_mb * 1024ULL * 1024ULL) {
                on = false;
                LLAMA_LOG_INFO("%s: GDN rollback by replay: skipped on CPU (plane %.1f MiB < %llu MiB threshold; keeps snapshot planes for small draft models)\\n",
                        __func__, (double) plane_bytes / (1024.0 * 1024.0), (unsigned long long) min_plane_mb);
            }
        }
        rpl   = on && any;
        rpl_R = rpl ? R : 0;
        if (rpl) {
            LLAMA_LOG_INFO("%s: GDN rollback by replay: on (%u records of %u floats per bank, S planes 2 of %u%s)\\n", __func__,
                    n_rs_seq, R, 1 + n_rs_seq, allow_cpu ? ", cpu opt-in" : "");
        } else if (n_rs_seq > 0) {
            LLAMA_LOG_INFO("%s: GDN rollback by replay: off (snapshot planes)\\n", __func__);
        }
    }"""

    mod = replace_once(orig, old, new, "llama-memory-recurrent.cpp")
    return make_diff(rel, orig, mod)


def build_tinyblas_ptq1_patch() -> str:
    diffs = []

    # 1. ggml/src/ggml-cpu/quants.h
    rel = "ggml/src/ggml-cpu/quants.h"
    orig = read_text(rel)
    mod = replace_once(
        orig,
        "void ggml_vec_dot_ptq1_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);",
        "void ggml_vec_dot_ptq1_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);\n"
        "void ggml_vec_dot_ptq1_0_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);",
        "quants.h decl",
    )
    mod = replace_once(
        mod,
        "void ggml_vec_dot_ptq1_0_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);",
        "void ggml_vec_dot_ptq1_0_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);\n"
        "void ggml_vec_dot_ptq1_0_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);",
        "quants.h generic decl",
    )
    diffs.append(make_diff(rel, orig, mod))

    # 2. ggml/src/ggml-cpu/quants.c
    rel = "ggml/src/ggml-cpu/quants.c"
    orig = read_text(rel)
    anchor_qc = """        sumf += (GGML_CPU_FP16_TO_FP32(x[i].d) * yb->d) * (float) sumi;
    }
    *s = sumf;
}"""
    addition_qc = anchor_qc + """

// Prometheus A4b: PTQ1_0 x Q8_K scalar reference dot (two 128-wide PTQ1_0 blocks map onto one 256-wide Q8_K block).
void ggml_vec_dot_ptq1_0_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_ptq1_0 * GGML_RESTRICT x = vx;
    const block_q8_K   * GGML_RESTRICT y = vy;
    const int nb = n / QK_PTQ1_0;

    static const uint8_t pow3[6] = {1, 3, 9, 27, 81, 243};
    static const size_t  stages[3] = {32, 16, 8};

    float sumf = 0.0f;

    for (int i = 0; i < nb; ++i) {
        int8_t q[QK_PTQ1_0];
        int o = 0;

        size_t j = 0;
        for (size_t st = 0; st < 3; ++st) {
            const size_t c = stages[st];
            for (; j + c <= sizeof(x->qs); j += c) {
                for (size_t nn = 0; nn < 5; ++nn) {
                    for (size_t m = 0; m < c; ++m) {
                        const uint8_t v  = x[i].qs[j + m] * pow3[nn];
                        const int16_t xi = ((uint16_t) v * 3) >> 8;
                        q[o++] = (int8_t) (xi - 1);
                    }
                }
            }
        }
        for (size_t nn = 0; nn < 4; ++nn) {
            for (size_t h = 0; h < sizeof(x->qh); ++h) {
                const uint8_t v  = x[i].qh[h] * pow3[nn];
                const int16_t xi = ((uint16_t) v * 3) >> 8;
                q[o++] = (int8_t) (xi - 1);
            }
        }
        assert(o == QK_PTQ1_0);

        const block_q8_K * GGML_RESTRICT yb = &y[i >> 1];
        const int8_t * GGML_RESTRICT q8 = yb->qs + 128 * (i & 1);
        int sumi = 0;
        for (int b = 0; b < QK_PTQ1_0; ++b) {
            sumi += (int) q[b] * (int) q8[b];
        }
        sumf += (GGML_CPU_FP16_TO_FP32(x[i].d) * yb->d) * (float) sumi;
    }

    *s = sumf;
}"""
    mod = replace_once(orig, anchor_qc, addition_qc, "quants.c ptq1_0_q8_K_generic")
    diffs.append(make_diff(rel, orig, mod))

    # 3. ggml/src/ggml-cpu/arch-fallback.h
    rel = "ggml/src/ggml-cpu/arch-fallback.h"
    orig = read_text(rel)
    # Alias ggml_vec_dot_ptq1_0_q8_K_generic everywhere ggml_vec_dot_pq2_0_q8_K_generic is aliased,
    # plus on ARM (__aarch64__/__arm__).
    mod = orig.replace(
        "#define ggml_vec_dot_pq2_0_q8_K_generic ggml_vec_dot_pq2_0_q8_K",
        "#define ggml_vec_dot_pq2_0_q8_K_generic ggml_vec_dot_pq2_0_q8_K\n"
        "#define ggml_vec_dot_ptq1_0_q8_K_generic ggml_vec_dot_ptq1_0_q8_K",
    )
    mod = replace_once(
        mod,
        "#elif defined(__aarch64__) || defined(__arm__) || defined(_M_ARM) || defined(_M_ARM64) || defined(_M_ARM64EC)\n// repack.cpp",
        "#elif defined(__aarch64__) || defined(__arm__) || defined(_M_ARM) || defined(_M_ARM64) || defined(_M_ARM64EC)\n"
        "#define ggml_vec_dot_ptq1_0_q8_K_generic ggml_vec_dot_ptq1_0_q8_K\n"
        "// repack.cpp",
        "arch-fallback.h arm",
    )
    diffs.append(make_diff(rel, orig, mod))

    # 4. ggml/src/ggml-cpu/arch/x86/quants.c
    rel = "ggml/src/ggml-cpu/arch/x86/quants.c"
    orig = read_text(rel)
    anchor_x86 = """#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    ggml_vec_dot_pq2_0_q8_K_generic(n, &sumf, bs, vx, bx, vy, by, nrc);
#endif
    *s = sumf;
}"""
    addition_x86 = anchor_x86 + """

// Prometheus A4b: PTQ1_0 x Q8_K vec_dot for x86 (AVX-512 VNNI + AVX2 + scalar fallback).
// Matches tinyBLAS_PTQ1K_AVX per-block float accumulation and horizontal reduction bit-for-bit.
void ggml_vec_dot_ptq1_0_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_ptq1_0 * GGML_RESTRICT x = vx;
    const block_q8_K   * GGML_RESTRICT y = vy;
    const int nb = n / QK_PTQ1_0;

    float sumf = 0.0f;
#if defined(__AVX512BW__) && defined(__AVX512VNNI__)
    const __m512i c0 = _mm512_setr_epi32(
        0x00010001, 0x00010001, 0x00010001, 0x00010001, 0x00030003, 0x00030003, 0x00030003, 0x00030003,
        0x00090009, 0x00090009, 0x00090009, 0x00090009, 0x001B001B, 0x001B001B, 0x001B001B, 0x001B001B);
    const __m512i c1 = _mm512_setr_epi32(
        0x00510051, 0x00510051, 0x00510051, 0x00510051, 0x00010001, 0x00010001, 0x00030003, 0x00030003,
        0x00090009, 0x00090009, 0x001B001B, 0x001B001B, 0x00510051, 0x00510051, 0x00030001, 0x001B0009);
    const __m512i sh1 = _mm512_set_epi8(
        13, 12, 13, 12, 13, 12, 13, 12, 11, 10,  9,  8,  7,  6,  5,  4,
        11, 10,  9,  8,  7,  6,  5,  4, 11, 10,  9,  8,  7,  6,  5,  4,
        11, 10,  9,  8,  7,  6,  5,  4, 11, 10,  9,  8,  7,  6,  5,  4,
        15, 14, 13, 12, 11, 10,  9,  8,  7,  6,  5,  4,  3,  2,  1,  0);
    const __m512i ones = _mm512_set1_epi8(1);
    __m512 acc = _mm512_setzero_ps();
    for (int i = 0; i < nb; i++) {
        const uint8_t * GGML_RESTRICT xb = (const uint8_t *) &x[i];
        const __m128i a = _mm_loadu_si128((const __m128i *) xb);
        const __m128i b = _mm_loadu_si128((const __m128i *) (xb + 12));
        const __m512i s0 = _mm512_broadcast_i32x4(a);
        const __m512i s1 = _mm512_shuffle_epi8(_mm512_mask_broadcast_i32x4(_mm512_broadcast_i32x4(b), 0x000F, a), sh1);
        const __m512i t0 = ptq1_0_trit(ptq1_0_mul_u8(s0, c0));
        const __m512i t1 = ptq1_0_trit(ptq1_0_mul_u8(s1, c1));

        const block_q8_K * GGML_RESTRICT yb = &y[i >> 1];
        const int8_t * GGML_RESTRICT q8 = yb->qs + 128 * (i & 1);
        const __m512i y0 = _mm512_loadu_si512((const void *) q8);
        const __m512i y1 = _mm512_loadu_si512((const void *) (q8 + 64));
        __m512i acc_c = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), t0, y0), t1, y1);
        __m512i acc_1 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), ones, y0), ones, y1);
        const __m512i s32 = _mm512_sub_epi32(acc_c, acc_1);
        acc = _mm512_fmadd_ps(_mm512_set1_ps(GGML_CPU_FP16_TO_FP32(x[i].d) * yb->d), _mm512_cvtepi32_ps(s32), acc);
    }
    sumf = _mm512_reduce_add_ps(acc);
#elif defined(__AVX2__)
    const __m256i c0 = _mm256_setr_epi16( 1,  1,  1,  1,  1,  1,  1,  1,  3,  3,  3,  3,  3,  3,  3,  3);
    const __m256i c1 = _mm256_setr_epi16( 9,  9,  9,  9,  9,  9,  9,  9, 27, 27, 27, 27, 27, 27, 27, 27);
    const __m256i c2 = _mm256_setr_epi16(81, 81, 81, 81, 81, 81, 81, 81,  1,  1,  1,  1,  3,  3,  3,  3);
    const __m256i c3 = _mm256_setr_epi16( 9,  9,  9,  9, 27, 27, 27, 27, 81, 81, 81, 81,  1,  3,  9, 27);
    const __m256i sh2 = _mm256_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                                         4, 5, 6, 7, 8, 9, 10, 11, 4, 5, 6, 7, 8, 9, 10, 11);
    const __m256i sh3 = _mm256_setr_epi8(4, 5, 6, 7, 8, 9, 10, 11, 4, 5, 6, 7, 8, 9, 10, 11,
                                         4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 12, 13, 12, 13, 12, 13);
    const __m256i ones_8 = _mm256_set1_epi8(1);
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; i++) {
        const uint8_t * GGML_RESTRICT xb = (const uint8_t *) &x[i];
        const __m128i a = _mm_loadu_si128((const __m128i *) xb);
        const __m128i b = _mm_loadu_si128((const __m128i *) (xb + 12));
        const __m256i aa = _mm256_broadcastsi128_si256(a);
        const __m256i ab = _mm256_shuffle_epi8(_mm256_inserti128_si256(_mm256_castsi128_si256(a), b, 1), sh2);
        const __m256i bb = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(b), sh3);

        const __m256i t0 = ptq1_0_trit(ptq1_0_mul_u8(aa, c0));
        const __m256i t1 = ptq1_0_trit(ptq1_0_mul_u8(aa, c1));
        const __m256i t2 = ptq1_0_trit(ptq1_0_mul_u8(ab, c2));
        const __m256i t3 = ptq1_0_trit(ptq1_0_mul_u8(bb, c3));

        const block_q8_K * GGML_RESTRICT yb = &y[i >> 1];
        const int8_t * GGML_RESTRICT q8 = yb->qs + 128 * (i & 1);
        const __m256i qy0 = _mm256_loadu_si256((const __m256i *) (q8 +  0));
        const __m256i qy1 = _mm256_loadu_si256((const __m256i *) (q8 + 32));
        const __m256i qy2 = _mm256_loadu_si256((const __m256i *) (q8 + 64));
        const __m256i qy3 = _mm256_loadu_si256((const __m256i *) (q8 + 96));

        __m256i acc_c = _mm256_setzero_si256();
        __m256i acc_1 = _mm256_setzero_si256();
        acc_c = pq2k_dpbusd_acc(acc_c, t0, qy0);
        acc_1 = pq2k_dpbusd_acc(acc_1, ones_8, qy0);
        acc_c = pq2k_dpbusd_acc(acc_c, t1, qy1);
        acc_1 = pq2k_dpbusd_acc(acc_1, ones_8, qy1);
        acc_c = pq2k_dpbusd_acc(acc_c, t2, qy2);
        acc_1 = pq2k_dpbusd_acc(acc_1, ones_8, qy2);
        acc_c = pq2k_dpbusd_acc(acc_c, t3, qy3);
        acc_1 = pq2k_dpbusd_acc(acc_1, ones_8, qy3);

        const __m256i s32 = _mm256_sub_epi32(acc_c, acc_1);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(GGML_CPU_FP16_TO_FP32(x[i].d) * yb->d), _mm256_cvtepi32_ps(s32), acc);
    }
    sumf = hsum_float_8(acc);
#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    ggml_vec_dot_ptq1_0_q8_K_generic(n, &sumf, bs, vx, bx, vy, by, nrc);
#endif
    *s = sumf;
}"""
    mod = replace_once(orig, anchor_x86, addition_x86, "arch/x86/quants.c")
    diffs.append(make_diff(rel, orig, mod))

    # 5. ggml/src/ggml-cpu/ggml-cpu.c
    rel = "ggml/src/ggml-cpu/ggml-cpu.c"
    orig = read_text(rel)
    old_trait = """    [GGML_TYPE_PTQ1_0] = {
        .from_float               = quantize_row_ptq1_0,
        .vec_dot                  = ggml_vec_dot_ptq1_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },"""
    new_trait = """    [GGML_TYPE_PTQ1_0] = {
        .from_float               = quantize_row_ptq1_0,
#if defined(__x86_64__) || defined(__i386__) || defined(_M_IX86) || defined(_M_X64)
        .vec_dot                  = ggml_vec_dot_ptq1_0_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
#else
        .vec_dot                  = ggml_vec_dot_ptq1_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
#endif
    },"""
    mod = replace_once(orig, old_trait, new_trait, "ggml-cpu.c trait")

    old_guard = """static inline bool ggml_cpu_pq2_needs_q8_0(const struct ggml_tensor * src0) {
    return src0->type == GGML_TYPE_PQ2_0 && (src0->ne[0] % QK_K) != 0;
}

static inline enum ggml_type ggml_cpu_vec_dot_type(const struct ggml_tensor * src0) {
    if (ggml_cpu_pq2_needs_q8_0(src0)) {
        return GGML_TYPE_Q8_0;
    }
    return type_traits_cpu[src0->type].vec_dot_type;
}

static inline ggml_vec_dot_t ggml_cpu_vec_dot(const struct ggml_tensor * src0) {
    if (ggml_cpu_pq2_needs_q8_0(src0)) {
        return ggml_vec_dot_pq2_0_q8_0;
    }
    return type_traits_cpu[src0->type].vec_dot;
}"""
    new_guard = """static inline bool ggml_cpu_pq2_needs_q8_0(const struct ggml_tensor * src0) {
    return (src0->type == GGML_TYPE_PQ2_0 || src0->type == GGML_TYPE_PTQ1_0) && (src0->ne[0] % QK_K) != 0;
}

static inline enum ggml_type ggml_cpu_vec_dot_type(const struct ggml_tensor * src0) {
    if (ggml_cpu_pq2_needs_q8_0(src0)) {
        return GGML_TYPE_Q8_0;
    }
    return type_traits_cpu[src0->type].vec_dot_type;
}

static inline ggml_vec_dot_t ggml_cpu_vec_dot(const struct ggml_tensor * src0) {
    if (ggml_cpu_pq2_needs_q8_0(src0)) {
        return src0->type == GGML_TYPE_PTQ1_0 ? ggml_vec_dot_ptq1_0_q8_0 : ggml_vec_dot_pq2_0_q8_0;
    }
    return type_traits_cpu[src0->type].vec_dot;
}"""
    mod = replace_once(mod, old_guard, new_guard, "ggml-cpu.c guard")
    diffs.append(make_diff(rel, orig, mod))

    # 6. ggml/src/ggml-cpu/llamafile/sgemm.cpp
    rel = "ggml/src/ggml-cpu/llamafile/sgemm.cpp"
    orig = read_text(rel)
    anchor_sgemm_cls = """    const int ith, nth;
    const struct ggml_compute_params *const params;
};
#endif // __AVX2__"""
    addition_sgemm_cls = """    const int ith, nth;
    const struct ggml_compute_params *const params;
};

// ---- Prometheus A4b: PTQ1_0 x Q8_K tiled AVX2 GEMM with aligned staging and built-in n%4 tail fusion ----
// Unpacks each 128-weight PTQ1_0 block ONCE per row and reuses all 4 sub-blocks across RN token columns,
// precomputes sum(y) and 32B-aligned activation blocks ONCE per column in prep(n) (no activation permute needed
// because PTQ1_0 unpacks in linear element order), and fuses n % 4 tails (n = 5, 6, 7, ...) into the same row
// tile pass so weights stream from DRAM once. Bit-identical to ggml_vec_dot_ptq1_0_q8_K.
// Controls: PTQ1_SGEMM=0 disables dispatch; A4B_PTQ1_FUSE_TAIL=0 disables tail fusion (default ON).
static inline __m256i ptq1_sg_mul_u8(__m256i x, __m256i c) {
    const __m256i lo = _mm256_and_si256(_mm256_mullo_epi16(x, c), _mm256_set1_epi16(0x00FF));
    const __m256i hi = _mm256_mullo_epi16(_mm256_and_si256(x, _mm256_set1_epi16((short) 0xFF00)), c);
    return _mm256_or_si256(lo, hi);
}
static inline __m256i ptq1_sg_trit(__m256i v) {
    const __m256i vs = _mm256_xor_si256(v, _mm256_set1_epi8((char) 0x80));
    const __m256i m1 = _mm256_cmpgt_epi8(vs, _mm256_set1_epi8((char) (85 ^ 0x80)));
    const __m256i m2 = _mm256_cmpgt_epi8(vs, _mm256_set1_epi8((char) (170 ^ 0x80)));
    return _mm256_sub_epi8(_mm256_setzero_si256(), _mm256_add_epi8(m1, m2));
}
class tinyBLAS_PTQ1K_AVX {
  public:
    tinyBLAS_PTQ1K_AVX(int64_t k, const block_ptq1_0 *A, int64_t lda, const block_q8_K *B, int64_t ldb, float *C, int64_t ldc, int ith, int nth,
                       const struct ggml_compute_params *params = nullptr)
        : A(A), B(B), C(C), k(k), lda(lda), ldb(ldb), ldc(ldc), ith(ith), nth(nth), params(params) {}
    void matmul(int64_t m, int64_t n) { prep(n); mnpack(0, m, 0, n); }
  private:
    static constexpr int64_t BP_BLOCK = 160;
    const uint8_t *Bp = nullptr;
    static bool fuse_tail_enabled() {
        static int on = -1;
        if (on < 0) {
            const char * e = getenv("A4B_PTQ1_FUSE_TAIL");
            on = (e && e[0] == '0') ? 0 : 1;
        }
        return on != 0;
    }
    void prep(int64_t n) {
        static thread_local std::vector<uint8_t> buf;
        const size_t need = (size_t) n * (size_t) k * BP_BLOCK + 64;
        if (buf.size() < need) buf.resize(need);
        uint8_t *base = (uint8_t *) (((uintptr_t) buf.data() + 31) & ~(uintptr_t) 31);
        const __m256i ones_8 = _mm256_set1_epi8(1);
        for (int64_t j = 0; j < n; ++j) {
            for (int64_t l = 0; l < k; ++l) {
                const int8_t *q8 = B[ldb * j + (l >> 1)].qs + 128 * (int) (l & 1);
                uint8_t *dst = base + ((size_t) j * (size_t) k + (size_t) l) * BP_BLOCK;
                __m256i sumq = _mm256_setzero_si256();
                for (int s = 0; s < 4; ++s) {
                    const __m256i qy = _mm256_loadu_si256((const __m256i *) (q8 + 32 * s));
                    _mm256_store_si256((__m256i *) (dst + 32 * s), qy);
                    sumq = pq2k_sg_dpbusd(sumq, ones_8, qy);
                }
                _mm256_store_si256((__m256i *) (dst + 128), sumq);
            }
        }
        Bp = base;
    }
    template <int RM, int RN>
    NOINLINE void run_col_tile(int64_t ii, int64_t jj) {
        const __m256i c0 = _mm256_setr_epi16( 1,  1,  1,  1,  1,  1,  1,  1,  3,  3,  3,  3,  3,  3,  3,  3);
        const __m256i c1 = _mm256_setr_epi16( 9,  9,  9,  9,  9,  9,  9,  9, 27, 27, 27, 27, 27, 27, 27, 27);
        const __m256i c2 = _mm256_setr_epi16(81, 81, 81, 81, 81, 81, 81, 81,  1,  1,  1,  1,  3,  3,  3,  3);
        const __m256i c3 = _mm256_setr_epi16( 9,  9,  9,  9, 27, 27, 27, 27, 81, 81, 81, 81,  1,  3,  9, 27);
        const __m256i sh2 = _mm256_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                                             4, 5, 6, 7, 8, 9, 10, 11, 4, 5, 6, 7, 8, 9, 10, 11);
        const __m256i sh3 = _mm256_setr_epi8(4, 5, 6, 7, 8, 9, 10, 11, 4, 5, 6, 7, 8, 9, 10, 11,
                                             4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 12, 13, 12, 13, 12, 13);
        const uint8_t *bp[RN];
        for (int j = 0; j < RN; ++j) bp[j] = Bp + (size_t) (jj + j) * (size_t) k * BP_BLOCK;
        __m256 Cv[RN][RM] = {};
        for (int64_t l = 0; l < k; ++l) {
            const int64_t lk = l >> 1;
            const size_t  lo = (size_t) l * BP_BLOCK;
            __m256i acc[RN][RM];
            for (int j = 0; j < RN; ++j) for (int i = 0; i < RM; ++i) acc[j][i] = _mm256_setzero_si256();
            __m256i tr[RM][4];
            for (int i = 0; i < RM; ++i) {
                const uint8_t *xb = (const uint8_t *) &A[lda * (ii + i) + l];
                const __m128i a = _mm_loadu_si128((const __m128i *) xb);
                const __m128i b = _mm_loadu_si128((const __m128i *) (xb + 12));
                const __m256i aa = _mm256_broadcastsi128_si256(a);
                const __m256i ab = _mm256_shuffle_epi8(_mm256_inserti128_si256(_mm256_castsi128_si256(a), b, 1), sh2);
                const __m256i bb = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(b), sh3);
                tr[i][0] = ptq1_sg_trit(ptq1_sg_mul_u8(aa, c0));
                tr[i][1] = ptq1_sg_trit(ptq1_sg_mul_u8(aa, c1));
                tr[i][2] = ptq1_sg_trit(ptq1_sg_mul_u8(ab, c2));
                tr[i][3] = ptq1_sg_trit(ptq1_sg_mul_u8(bb, c3));
            }
            for (int s = 0; s < 4; ++s) {
                for (int j = 0; j < RN; ++j) {
                    const __m256i qy = _mm256_load_si256((const __m256i *) (bp[j] + lo + 32 * s));
                    for (int i = 0; i < RM; ++i) acc[j][i] = pq2k_sg_dpbusd(acc[j][i], tr[i][s], qy);
                }
            }
            for (int i = 0; i < RM; ++i) {
                const float da = unhalf(A[lda * (ii + i) + l].d);
                for (int j = 0; j < RN; ++j) {
                    const __m256i sumq = _mm256_load_si256((const __m256i *) (bp[j] + lo + 128));
                    const __m256 sc = _mm256_set1_ps(da * B[ldb * (jj + j) + lk].d);
                    Cv[j][i] = _mm256_fmadd_ps(sc, _mm256_cvtepi32_ps(_mm256_sub_epi32(acc[j][i], sumq)), Cv[j][i]);
                }
            }
        }
        for (int j = 0; j < RN; ++j)
            for (int i = 0; i < RM; ++i)
                C[ldc * (jj + j) + (ii + i)] = pq2_hsum(Cv[j][i]);
    }
    void mnpack(int64_t m0, int64_t m, int64_t n0, int64_t n) {
        int64_t mc, nc, mp, np;
        bool fused = false;
        const bool fuse_on = fuse_tail_enabled();
        switch ((MIN(m - m0, 4) << 4) | MIN(n - n0, 4)) {
        case 0x44: case 0x34: case 0x24: mc = 2; nc = 4; gemm<2, 4>(m0, m, n0, n); fused = fuse_on && ((n - n0) % 4 != 0); break;
        case 0x43: case 0x33: case 0x23: mc = 2; nc = 3; gemm<2, 3>(m0, m, n0, n); break;
        case 0x14: mc = 1; nc = 4; gemm<1, 4>(m0, m, n0, n); fused = fuse_on && ((n - n0) % 4 != 0); break;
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
    template <int RM, int RN>
    NOINLINE void gemm(int64_t m0, int64_t m, int64_t n0, int64_t n) {
        const int64_t ytiles = (m - m0) / RM;
        const int64_t xtiles = (n - n0) / RN;
        const bool do_tail = fuse_tail_enabled() && (RN == 4) && ((n - n0) % 4 != 0);
        const int64_t rem = do_tail ? ((n - n0) % 4) : 0;
        const int64_t n_tail0 = n0 + xtiles * RN;
        const bool dynamic = nth > 1 && params != nullptr && params->threadpool != nullptr && xtiles * ytiles >= 64;
        int64_t start, end;
        constexpr int64_t CH = 8;
        if (dynamic) {
            if (ith == 0) ggml_threadpool_chunk_set(params->threadpool, nth);
            ggml_barrier(params->threadpool);
            start = (int64_t) ith * CH; end = ytiles;
        } else {
            const int64_t duty = (ytiles + nth - 1) / nth;
            start = duty * ith; end = start + duty; if (end > ytiles) end = ytiles;
        }
        for (int64_t y0 = start; y0 < end; y0 = dynamic ? ggml_threadpool_chunk_add(params->threadpool, 1) * CH : end) {
            const int64_t y1 = dynamic ? MIN(y0 + CH, end) : end;
            for (int64_t yt = y0; yt < y1; ++yt) {
                const int64_t ii = m0 + yt * RM;
                for (int64_t xt = 0; xt < xtiles; ++xt) {
                    run_col_tile<RM, RN>(ii, n0 + xt * RN);
                }
                if (rem == 1)      run_col_tile<RM, 1>(ii, n_tail0);
                else if (rem == 2) run_col_tile<RM, 2>(ii, n_tail0);
                else if (rem == 3) run_col_tile<RM, 3>(ii, n_tail0);
            }
        }
        if (dynamic) ggml_barrier(params->threadpool);
    }
    const block_ptq1_0 *const A;
    const block_q8_K   *const B;
    float *const C;
    const int64_t k, lda, ldb, ldc;
    const int ith, nth;
    const struct ggml_compute_params *const params;
};
#endif // __AVX2__"""
    mod = replace_once(orig, anchor_sgemm_cls, addition_sgemm_cls, "sgemm.cpp tinyBLAS_PTQ1K_AVX")

    anchor_sgemm_disp = """    case GGML_TYPE_PQ2_0: {
#if defined(__AVX2__)
        { static int off = -1; if (off < 0) { const char * e = getenv("PQ2_SGEMM"); off = (e && e[0] == '0') ? 1 : 0; } if (off) return false; }
        if (Btype == GGML_TYPE_Q8_K) {
            tinyBLAS_PQ2K_AVX tb{ k, (const block_pq2_0 *)A, lda, (const block_q8_K *)B, ldb, (float *)C, ldc, params->ith, params->nth, params };
            tb.matmul(m, n);
            return true;
        }
        if (Btype == GGML_TYPE_Q8_0) {
            tinyBLAS_PQ2_AVX tb{ k, (const block_pq2_0 *)A, lda, (const block_q8_0 *)B, ldb, (float *)C, ldc, params->ith, params->nth };
            tb.matmul(m, n);
            return true;
        }
        return false;
#else
        return false;
#endif
    }"""
    addition_sgemm_disp = anchor_sgemm_disp + """
    case GGML_TYPE_PTQ1_0: {
#if defined(__AVX2__)
        { static int off = -1; if (off < 0) { const char * e = getenv("PTQ1_SGEMM"); off = (e && e[0] == '0') ? 1 : 0; } if (off) return false; }
        if (Btype == GGML_TYPE_Q8_K) {
            tinyBLAS_PTQ1K_AVX tb{ k, (const block_ptq1_0 *)A, lda, (const block_q8_K *)B, ldb, (float *)C, ldc, params->ith, params->nth, params };
            tb.matmul(m, n);
            return true;
        }
        return false;
#else
        return false;
#endif
    }"""
    mod = replace_once(mod, anchor_sgemm_disp, addition_sgemm_disp, "sgemm.cpp dispatch")
    diffs.append(make_diff(rel, orig, mod))

    return "".join(diffs)


def build_ts0_profiler_patch() -> str:
    rel = "ggml/src/ggml-cpu/ggml-cpu.c"
    orig = read_text(rel)
    old = """    for (int node_n = 0; node_n < cgraph->n_nodes && atomic_load_explicit(&tp->abort, memory_order_relaxed) != node_n; node_n++) {
        struct ggml_tensor * node = cgraph->nodes[node_n];

        if (ggml_op_is_empty(node->op)) {
            // skip NOPs
            continue;
        }

        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }

        // TODO: move fused-op detection into ggml_graph_plan so fusion decisions are made once at planning time
        // Try fused ops, fall back to normal compute
        const int n_fused = ggml_cpu_try_fuse_ops(cgraph, node_n, &params, cplan);
        if (n_fused > 0) {
            node_n += n_fused;
        } else {
            ggml_compute_forward(&params, node);
        }

        if (state->ith == 0 && cplan->abort_callback &&
                cplan->abort_callback(cplan->abort_callback_data)) {
            atomic_store_explicit(&tp->abort, node_n + 1, memory_order_relaxed);
            tp->ec    = GGML_STATUS_ABORTED;
        }

        if (node_n + 1 < cgraph->n_nodes) {
            ggml_barrier(state->threadpool);
        }
    }"""

    new = """    // Prometheus A4b: opt-in per-op microsecond profiler (A4B_PROFILE_OPS=1). Zero overhead when unset.
    static int a4b_prof_mode = -1;
    if (a4b_prof_mode < 0) {
        const char * e = getenv("A4B_PROFILE_OPS");
        a4b_prof_mode = (e && atoi(e) != 0) ? 1 : 0;
    }
    const bool a4b_prof = (a4b_prof_mode != 0 && state->ith == 0);
    int64_t a4b_op_us[GGML_OP_COUNT];
    int32_t a4b_op_cnt[GGML_OP_COUNT];
    int64_t a4b_mm_type_us[4]  = {0, 0, 0, 0}; // 0:PTQ1_0, 1:PQ2_0, 2:BF16, 3:OTHER
    int32_t a4b_mm_type_cnt[4] = {0, 0, 0, 0};
    int64_t a4b_fused_us = 0, a4b_barrier_us = 0, a4b_graph_t0 = 0;
    int32_t a4b_fused_cnt = 0, a4b_barrier_cnt = 0;
    if (a4b_prof) {
        memset(a4b_op_us, 0, sizeof(a4b_op_us));
        memset(a4b_op_cnt, 0, sizeof(a4b_op_cnt));
        a4b_graph_t0 = ggml_time_us();
    }

    for (int node_n = 0; node_n < cgraph->n_nodes && atomic_load_explicit(&tp->abort, memory_order_relaxed) != node_n; node_n++) {
        struct ggml_tensor * node = cgraph->nodes[node_n];

        if (ggml_op_is_empty(node->op)) {
            // skip NOPs
            continue;
        }

        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }

        const int64_t a4b_t0 = a4b_prof ? ggml_time_us() : 0;

        // TODO: move fused-op detection into ggml_graph_plan so fusion decisions are made once at planning time
        // Try fused ops, fall back to normal compute
        const int n_fused = ggml_cpu_try_fuse_ops(cgraph, node_n, &params, cplan);
        if (n_fused > 0) {
            if (a4b_prof) {
                a4b_fused_us += ggml_time_us() - a4b_t0;
                a4b_fused_cnt++;
            }
            node_n += n_fused;
        } else {
            ggml_compute_forward(&params, node);
            if (a4b_prof) {
                const int64_t dt = ggml_time_us() - a4b_t0;
                if (node->op >= 0 && node->op < GGML_OP_COUNT) {
                    a4b_op_us[node->op] += dt;
                    a4b_op_cnt[node->op]++;
                }
                if (node->op == GGML_OP_MUL_MAT && node->src[0] != NULL) {
                    int bucket = 3;
                    if (node->src[0]->type == GGML_TYPE_PTQ1_0) bucket = 0;
                    else if (node->src[0]->type == GGML_TYPE_PQ2_0) bucket = 1;
                    else if (node->src[0]->type == GGML_TYPE_BF16) bucket = 2;
                    a4b_mm_type_us[bucket] += dt;
                    a4b_mm_type_cnt[bucket]++;
                }
            }
        }

        if (state->ith == 0 && cplan->abort_callback &&
                cplan->abort_callback(cplan->abort_callback_data)) {
            atomic_store_explicit(&tp->abort, node_n + 1, memory_order_relaxed);
            tp->ec    = GGML_STATUS_ABORTED;
        }

        if (node_n + 1 < cgraph->n_nodes) {
            const int64_t a4b_tb0 = a4b_prof ? ggml_time_us() : 0;
            ggml_barrier(state->threadpool);
            if (a4b_prof) {
                a4b_barrier_us += ggml_time_us() - a4b_tb0;
                a4b_barrier_cnt++;
            }
        }
    }

    if (a4b_prof && cgraph->n_nodes > 50) {
        static int a4b_graph_idx = 0;
        const int64_t total_us = ggml_time_us() - a4b_graph_t0;
        fprintf(stderr,
                "[A4B_PROF_GRAPH] {\\"graph\\":%d,\\"n_nodes\\":%d,\\"nth\\":%d,\\"total_ms\\":%.3f,"
                "\\"barrier_ms\\":%.3f,\\"barrier_cnt\\":%d,\\"fused_ms\\":%.3f,\\"fused_cnt\\":%d,"
                "\\"mm_ptq1_ms\\":%.3f,\\"mm_ptq1_cnt\\":%d,\\"mm_pq2_ms\\":%.3f,\\"mm_pq2_cnt\\":%d,"
                "\\"mm_bf16_ms\\":%.3f,\\"mm_bf16_cnt\\":%d,\\"mm_other_ms\\":%.3f,\\"mm_other_cnt\\":%d,\\"ops\\":{",
                a4b_graph_idx++, cgraph->n_nodes, params.nth, total_us / 1000.0,
                a4b_barrier_us / 1000.0, a4b_barrier_cnt, a4b_fused_us / 1000.0, a4b_fused_cnt,
                a4b_mm_type_us[0] / 1000.0, a4b_mm_type_cnt[0], a4b_mm_type_us[1] / 1000.0, a4b_mm_type_cnt[1],
                a4b_mm_type_us[2] / 1000.0, a4b_mm_type_cnt[2], a4b_mm_type_us[3] / 1000.0, a4b_mm_type_cnt[3]);
        bool first = true;
        for (int op = 0; op < GGML_OP_COUNT; ++op) {
            if (a4b_op_cnt[op] > 0) {
                fprintf(stderr, "%s\\"%s\\":[%.3f,%d]",
                        first ? "" : ",", ggml_op_name((enum ggml_op) op),
                        a4b_op_us[op] / 1000.0, a4b_op_cnt[op]);
                first = false;
            }
        }
        fprintf(stderr, "}}\\n");
    }"""

    mod = replace_once(orig, old, new, "ggml-cpu.c profiler")
    return make_diff(rel, orig, mod)


def git_apply_check(patches):
    cmd = ["git", "-C", str(BASE_TREE), "apply", "--check"] + [str(p) for p in patches]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"git apply --check FAILED for {[p.name for p in patches]}:\n{res.stderr}")


def main() -> int:
    outputs = [
        (TOOLS_DIR / "a4b_cpu_gdn_replay.patch", build_gdn_replay_patch()),
        (TOOLS_DIR / "a4b_tinyblas_ptq1_avx.patch", build_tinyblas_ptq1_patch()),
        (TOOLS_DIR / "a4b_ts0_profiler.patch", build_ts0_profiler_patch()),
    ]
    for path, content in outputs:
        path.write_text(content, encoding="utf-8", newline="\n")
        git_apply_check([path])
        print(f"OK [individual]: {path.name} ({len(content.encode('utf-8'))} B) -> git apply --check rc=0")

    # Verify all 3 compose cleanly together on origin/prism d12ca13bb
    git_apply_check([p for p, _ in outputs])
    print("OK [combined]:   all 3 patches compose cleanly on origin/prism d12ca13bb -> rc=0")
    return 0


if __name__ == "__main__":
    sys.exit(main())
