#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include <omp.h>
#include <immintrin.h>
#include <sys/mman.h>

#define BUFFER_SIZE_BYTES (1ULL * 1024 * 1024 * 1024) // 1 GiB per B.1 specification
#define REPETITIONS 5

static double get_time_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(int argc, char** argv) {
    int use_hugepages = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--hugepages") == 0 || strcmp(argv[i], "-h") == 0) {
            use_hugepages = 1;
        }
    }

    fprintf(stderr, "[*] Allocating 1 GiB buffer (4KB aligned)...\n");
    void* ptr = NULL;
    if (posix_memalign(&ptr, 4096, BUFFER_SIZE_BYTES) != 0 || !ptr) {
        fprintf(stderr, "[-] Failed to allocate 1 GiB buffer\n");
        return 1;
    }

    if (use_hugepages) {
        fprintf(stderr, "[*] Calling madvise(MADV_HUGEPAGE)...\n");
#ifdef MADV_HUGEPAGE
        if (madvise(ptr, BUFFER_SIZE_BYTES, MADV_HUGEPAGE) != 0) {
            perror("[-] madvise(MADV_HUGEPAGE) failed");
        } else {
            fprintf(stderr, "[+] madvise(MADV_HUGEPAGE) succeeded.\n");
        }
#else
        fprintf(stderr, "[!] MADV_HUGEPAGE not defined on this platform.\n");
#endif
    }

    uint8_t* buffer = (uint8_t*)ptr;
    fprintf(stderr, "[*] Initializing buffer pages...\n");
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < BUFFER_SIZE_BYTES; i += 4096) {
        buffer[i] = (uint8_t)(i & 0xFF);
    }
    // Also fill sample elements to prevent zero-page deduplication
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < BUFFER_SIZE_BYTES / 64; i += 64) {
        buffer[i] = (uint8_t)(i ^ 0x5A);
    }

    fprintf(stderr, "[+] Buffer initialized successfully.\n");
    printf("{\n  \"hugepages\": %s,\n  \"buffer_gib\": 1.0,\n  \"threads_sweep\": [\n",
           use_hugepages ? "true" : "false");

    for (int num_threads = 1; num_threads <= 6; num_threads++) {
        omp_set_num_threads(num_threads);
        double samples_gb_s[REPETITIONS];
        double samples_gib_s[REPETITIONS];
        double samples_sec[REPETITIONS];
        volatile uint64_t dummy_sum = 0;

        for (int rep = 0; rep < REPETITIONS; rep++) {
            uint64_t thread_sums[64] = {0};

            double t_start = get_time_sec();

            #pragma omp parallel
            {
                int tid = omp_get_thread_num();
                size_t chunk_size = BUFFER_SIZE_BYTES / (size_t)num_threads;
                size_t start_offset = (size_t)tid * chunk_size;
                // Align to 32 bytes
                start_offset = (start_offset / 32) * 32;
                size_t end_offset = (tid == num_threads - 1) ? BUFFER_SIZE_BYTES : start_offset + chunk_size;
                end_offset = (end_offset / 32) * 32;

                const __m256i* ptr_vec = (const __m256i*)(buffer + start_offset);
                size_t n_vecs = (end_offset - start_offset) / 32;

                __m256i acc0 = _mm256_setzero_si256();
                __m256i acc1 = _mm256_setzero_si256();
                __m256i acc2 = _mm256_setzero_si256();
                __m256i acc3 = _mm256_setzero_si256();
                __m256i acc4 = _mm256_setzero_si256();
                __m256i acc5 = _mm256_setzero_si256();
                __m256i acc6 = _mm256_setzero_si256();
                __m256i acc7 = _mm256_setzero_si256();

                size_t i = 0;
                // 8x unroll: 8 * 32 = 256 bytes per iteration
                for (; i + 8 <= n_vecs; i += 8) {
                    acc0 = _mm256_add_epi32(acc0, _mm256_load_si256(ptr_vec + i + 0));
                    acc1 = _mm256_add_epi32(acc1, _mm256_load_si256(ptr_vec + i + 1));
                    acc2 = _mm256_add_epi32(acc2, _mm256_load_si256(ptr_vec + i + 2));
                    acc3 = _mm256_add_epi32(acc3, _mm256_load_si256(ptr_vec + i + 3));
                    acc4 = _mm256_add_epi32(acc4, _mm256_load_si256(ptr_vec + i + 4));
                    acc5 = _mm256_add_epi32(acc5, _mm256_load_si256(ptr_vec + i + 5));
                    acc6 = _mm256_add_epi32(acc6, _mm256_load_si256(ptr_vec + i + 6));
                    acc7 = _mm256_add_epi32(acc7, _mm256_load_si256(ptr_vec + i + 7));
                }
                for (; i < n_vecs; i++) {
                    acc0 = _mm256_add_epi32(acc0, _mm256_load_si256(ptr_vec + i));
                }

                __m256i acc_total = _mm256_add_epi32(
                    _mm256_add_epi32(_mm256_add_epi32(acc0, acc1), _mm256_add_epi32(acc2, acc3)),
                    _mm256_add_epi32(_mm256_add_epi32(acc4, acc5), _mm256_add_epi32(acc6, acc7))
                );

                uint64_t v[4];
                _mm256_storeu_si256((__m256i*)v, acc_total);
                thread_sums[tid] = v[0] + v[1] + v[2] + v[3];
            }

            double t_end = get_time_sec();
            double elapsed = t_end - t_start;
            samples_sec[rep] = elapsed;

            uint64_t total_s = 0;
            for (int t = 0; t < num_threads; t++) total_s += thread_sums[t];
            dummy_sum += total_s;

            double gb_read = (double)BUFFER_SIZE_BYTES / 1e9;
            double gib_read = (double)BUFFER_SIZE_BYTES / (1024.0 * 1024.0 * 1024.0);
            samples_gb_s[rep] = gb_read / elapsed;
            samples_gib_s[rep] = gib_read / elapsed;
        }

        // Stats
        double mean_gb = 0, mean_gib = 0, mean_sec = 0;
        for (int r = 0; r < REPETITIONS; r++) {
            mean_gb += samples_gb_s[r];
            mean_gib += samples_gib_s[r];
            mean_sec += samples_sec[r];
        }
        mean_gb /= REPETITIONS;
        mean_gib /= REPETITIONS;
        mean_sec /= REPETITIONS;

        double var_gb = 0;
        for (int r = 0; r < REPETITIONS; r++) {
            var_gb += (samples_gb_s[r] - mean_gb) * (samples_gb_s[r] - mean_gb);
        }
        double std_gb = (REPETITIONS > 1) ? sqrt(var_gb / (REPETITIONS - 1)) : 0.0;

        fprintf(stderr, "[+] %s | %d hilos: %.2f +- %.2f GB/s (%.2f GiB/s, avg %.4f s)\n",
                use_hugepages ? "THP" : "4KB", num_threads, mean_gb, std_gb, mean_gib, mean_sec);

        printf("    {\n");
        printf("      \"threads\": %d,\n", num_threads);
        printf("      \"mean_gb_s\": %.4f,\n", mean_gb);
        printf("      \"std_gb_s\": %.4f,\n", std_gb);
        printf("      \"mean_gib_s\": %.4f,\n", mean_gib);
        printf("      \"mean_sec\": %.4f,\n", mean_sec);
        printf("      \"samples_gb_s\": [%.4f, %.4f, %.4f, %.4f, %.4f],\n",
               samples_gb_s[0], samples_gb_s[1], samples_gb_s[2], samples_gb_s[3], samples_gb_s[4]);
        printf("      \"dummy_sum\": %llu\n", (unsigned long long)dummy_sum);
        printf("    }%s\n", (num_threads == 6) ? "" : ",");
    }

    printf("  ]\n}\n");
    free(ptr);
    return 0;
}
