#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>
#include <omp.h>

// 100 dependent adds in inline assembly.
// On Intel Core (Comet Lake), add reg, 1 has latency = 1 cycle.
// Dependency chain guarantees exactly 1 cycle per addition.
#define ADD10(r) \
    __asm__ __volatile__ ( \
        "add $1, %0\n\t" \
        "add $1, %0\n\t" \
        "add $1, %0\n\t" \
        "add $1, %0\n\t" \
        "add $1, %0\n\t" \
        "add $1, %0\n\t" \
        "add $1, %0\n\t" \
        "add $1, %0\n\t" \
        "add $1, %0\n\t" \
        "add $1, %0\n\t" \
        : "+r" (r) \
    )

#define ADD100(r) \
    ADD10(r); ADD10(r); ADD10(r); ADD10(r); ADD10(r); \
    ADD10(r); ADD10(r); ADD10(r); ADD10(r); ADD10(r);

static double get_time_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

// Durations in approximate target cycles:
// At ~3.0 GHz:
// D1: 0.5s -> 1.5e9 adds -> 15,000,000 iterations of 100
// D2: 1.0s -> 3.0e9 adds -> 30,000,000 iterations of 100
// D3: 2.0s -> 6.0e9 adds -> 60,000,000 iterations of 100
static const uint64_t ITERATIONS[3] = {
    15000000ULL,
    30000000ULL,
    60000000ULL
};
static const double TARGET_DURATIONS[3] = {0.5, 1.0, 2.0};

int main(int argc, char** argv) {
    printf("{\n  \"cpu_freq_benchmark\": [\n");

    int thread_configs[2] = {1, 6};

    for (int tc = 0; tc < 2; tc++) {
        int nthreads = thread_configs[tc];
        printf("    {\n      \"threads\": %d,\n      \"durations\": [\n", nthreads);

        for (int d = 0; d < 3; d++) {
            uint64_t iters = ITERATIONS[d];
            uint64_t total_ops_per_thread = iters * 100ULL;
            double thread_elapsed[64] = {0};
            double thread_ghz[64] = {0};
            volatile uint64_t sink = 0;

            omp_set_num_threads(nthreads);

            double t_start = get_time_sec();

            #pragma omp parallel
            {
                int tid = omp_get_thread_num();
                register uint64_t acc = tid + 1;

                double t0 = get_time_sec();
                for (uint64_t i = 0; i < iters; i++) {
                    ADD100(acc);
                }
                double t1 = get_time_sec();

                thread_elapsed[tid] = t1 - t0;
                thread_ghz[tid] = (double)total_ops_per_thread / (thread_elapsed[tid] * 1e9);

                #pragma omp atomic
                sink += acc;
            }

            double t_end = get_time_sec();
            double wall_elapsed = t_end - t_start;

            double sum_ghz = 0;
            for (int t = 0; t < nthreads; t++) sum_ghz += thread_ghz[t];
            double avg_ghz = sum_ghz / (double)nthreads;

            fprintf(stderr, "[+] %d hilos, target %.1fs: wall=%.3fs, avg=%.4f GHz\n",
                    nthreads, TARGET_DURATIONS[d], wall_elapsed, avg_ghz);

            printf("        {\n");
            printf("          \"target_duration_s\": %.1f,\n", TARGET_DURATIONS[d]);
            printf("          \"wall_elapsed_s\": %.4f,\n", wall_elapsed);
            printf("          \"ops_per_thread\": %llu,\n", (unsigned long long)total_ops_per_thread);
            printf("          \"avg_ghz\": %.4f,\n", avg_ghz);
            printf("          \"threads_ghz\": [");
            for (int t = 0; t < nthreads; t++) {
                printf("%.4f%s", thread_ghz[t], (t == nthreads - 1) ? "" : ", ");
            }
            printf("],\n");
            printf("          \"sink\": %llu\n", (unsigned long long)sink);
            printf("        }%s\n", (d == 2) ? "" : ",");
        }

        printf("      ]\n    }%s\n", (tc == 1) ? "" : ",");
    }

    printf("  ]\n}\n");
    return 0;
}
