// _GNU_SOURCE
#include "llama-io-uring.h"
#include "llama-impl.h"
#include "ggml.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cerrno>
#include <ctime>
#include <cmath>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/resource.h>
#include <pthread.h>
#include <atomic>
#include <vector>
#include <algorithm>
#include <liburing.h>

#define IOURING_BLOCK_SIZE   (2 * 1024 * 1024)       // 2 MB per block
#define RING_SIZE            (1024 * 1024 * 1024)    // 1 GiB ring buffer
#define QUEUE_DEPTH          32
#define SECTOR_SIZE          4096

#define IOURING_LOG(fmt, ...) do { \
    fprintf(stderr, fmt, ##__VA_ARGS__); \
    fflush(stderr); \
} while(0)

struct layer_bounds {
    size_t start_offs = (size_t)-1;
    size_t end_offs = 0;
};

struct req_ctx {
    int id;
    uint64_t file_offset;
    size_t req_bytes;
    size_t aligned_len;
    uint64_t ring_offset;
    size_t block_idx;
};

static bool g_enabled = false;
static int g_direct_fd = -1;
static int g_normal_fd = -1;
static uint64_t g_file_size = 0;
static uint64_t g_prefix_size = 1769119744ULL;

static void * g_model_base = nullptr;
static int g_prefix_mfd = -1;
static void * g_prefix_buf = nullptr;
static int g_ring_mfd = -1;
static void * g_ring_buf = nullptr;

static struct io_uring g_ring;
static bool g_ring_inited = false;

static struct layer_bounds g_layer_table[128];
static int g_max_layer_registered = -1;
static bool g_layers_finalized = false;

static std::atomic<uint64_t> g_bytes_loaded{0};
static std::atomic<uint64_t> g_bytes_consumed{0};
static std::atomic<bool> g_prefix_loaded{false};

static pthread_t g_worker_th;
static bool g_worker_started = false;
static std::atomic<bool> g_stop_worker{false};
static std::atomic<bool> g_start_pass{false};
static std::atomic<bool> g_pass_in_progress{false};

static pthread_mutex_t g_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_cond_start    = PTHREAD_COND_INITIALIZER;
static pthread_cond_t g_cond_loaded   = PTHREAD_COND_INITIALIZER;
static pthread_cond_t g_cond_consumed = PTHREAD_COND_INITIALIZER;

static double get_time_sec() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

static void * iouring_worker_thread(void * arg) {
    (void)arg;

    req_ctx ctx_pool[QUEUE_DEPTH];
    int free_stack[QUEUE_DEPTH];
    int free_top = QUEUE_DEPTH;
    for (int i = 0; i < QUEUE_DEPTH; i++) {
        ctx_pool[i].id = i;
        free_stack[i] = i;
    }

    std::vector<uint8_t> block_done;

    while (!g_stop_worker.load()) {
        pthread_mutex_lock(&g_mutex);
        while (!g_start_pass.load() && !g_stop_worker.load()) {
            pthread_cond_wait(&g_cond_start, &g_mutex);
        }
        if (g_stop_worker.load()) {
            pthread_mutex_unlock(&g_mutex);
            break;
        }
        g_start_pass.store(false);
        g_pass_in_progress.store(true);
        pthread_mutex_unlock(&g_mutex);

        uint64_t stream_end = (g_max_layer_registered >= 0 && g_layer_table[g_max_layer_registered].end_offs > 0)
                              ? g_layer_table[g_max_layer_registered].end_offs
                              : g_file_size;
        const uint64_t layer_region = (stream_end > g_prefix_size) ? (stream_end - g_prefix_size) : 0;
        const size_t total_blocks = (size_t)((layer_region + IOURING_BLOCK_SIZE - 1) / IOURING_BLOCK_SIZE);
        if (block_done.size() < total_blocks) {
            block_done.resize(total_blocks);
        }
        std::fill(block_done.begin(), block_done.begin() + total_blocks, 0);

        size_t contiguous_done = 0;
        size_t next_block_to_submit = 0;
        int in_flight = 0;
        double t_start = get_time_sec();

        IOURING_LOG("llama_iouring: streaming pass started from offset %lu to %lu (%zu blocks)\n",
                    (unsigned long)g_prefix_size, (unsigned long)stream_end, total_blocks);

        while ((next_block_to_submit < total_blocks || in_flight > 0) && !g_stop_worker.load()) {
            // Flow control: producer must not overrun consumer in ring buffer
            pthread_mutex_lock(&g_mutex);
            while (next_block_to_submit < total_blocks && !g_stop_worker.load()) {
                uint64_t submit_offset = g_prefix_size + (uint64_t)next_block_to_submit * IOURING_BLOCK_SIZE;
                uint64_t rel_curr = submit_offset - g_prefix_size;
                uint64_t consumed = g_bytes_consumed.load(std::memory_order_relaxed);
                uint64_t rel_consumed = (consumed > g_prefix_size) ? (consumed - g_prefix_size) : 0;

                if (rel_curr >= rel_consumed && (rel_curr - rel_consumed + IOURING_BLOCK_SIZE > RING_SIZE - 64 * 1024 * 1024)) {
                    pthread_cond_wait(&g_cond_consumed, &g_mutex);
                } else {
                    break;
                }
            }
            pthread_mutex_unlock(&g_mutex);

            if (g_stop_worker.load()) break;

            // Enqueue io_uring requests
            while (in_flight < QUEUE_DEPTH && next_block_to_submit < total_blocks && free_top > 0) {
                uint64_t block_file_offset = g_prefix_size + (uint64_t)next_block_to_submit * IOURING_BLOCK_SIZE;

                int ctx_idx = free_stack[--free_top];
                req_ctx * ctx = &ctx_pool[ctx_idx];

                uint64_t rem_file = (stream_end > block_file_offset) ? (stream_end - block_file_offset) : 0;
                size_t req_bytes = IOURING_BLOCK_SIZE;
                if (req_bytes > rem_file) req_bytes = (size_t)rem_file;

                size_t aligned_len = (req_bytes + (SECTOR_SIZE - 1)) & ~((size_t)SECTOR_SIZE - 1);

                ctx->file_offset = block_file_offset;
                ctx->req_bytes = req_bytes;
                ctx->aligned_len = aligned_len;
                ctx->block_idx = next_block_to_submit;
                ctx->ring_offset = ((uint64_t)next_block_to_submit * IOURING_BLOCK_SIZE) % RING_SIZE;

                void * target_ptr = (char *)g_ring_buf + ctx->ring_offset;

                struct io_uring_sqe * sqe = io_uring_get_sqe(&g_ring);
                if (!sqe) {
                    free_stack[free_top++] = ctx_idx;
                    break;
                }

                io_uring_prep_read(sqe, g_direct_fd, target_ptr, aligned_len, (off_t)block_file_offset);
                io_uring_sqe_set_data(sqe, ctx);

                next_block_to_submit++;
                in_flight++;
            }

            if (in_flight > 0) {
                int ret = io_uring_submit(&g_ring);
                if (ret < 0 && ret != -EAGAIN && ret != -EBUSY) {
                    IOURING_LOG("llama_iouring: io_uring_submit error: %s\n", strerror(-ret));
                    break;
                }
            }

            // Harvest at least one completion
            struct io_uring_cqe * cqe = nullptr;
            int ret = io_uring_wait_cqe(&g_ring, &cqe);
            if (ret < 0) {
                if (ret == -EINTR) continue;
                IOURING_LOG("llama_iouring: io_uring_wait_cqe error: %s\n", strerror(-ret));
                break;
            }

            while (cqe) {
                req_ctx * ctx = (req_ctx *)io_uring_cqe_get_data(cqe);
                if (cqe->res < 0) {
                    IOURING_LOG("llama_iouring: read error at offset %lu: %s\n",
                                (unsigned long)ctx->file_offset, strerror(-cqe->res));
                } else {
                    // Remap ring buffer segment onto model virtual address
                    void * mmap_res = mmap((char *)g_model_base + ctx->file_offset,
                                           ctx->req_bytes,
                                           PROT_READ | PROT_WRITE,
                                           MAP_SHARED | MAP_FIXED,
                                           g_ring_mfd,
                                           ctx->ring_offset);
                    if (mmap_res == MAP_FAILED) {
                        IOURING_LOG("llama_iouring: mmap MAP_FIXED error at %lu: %s\n",
                                    (unsigned long)ctx->file_offset, strerror(errno));
                    }

                    block_done[ctx->block_idx] = 1;
                    while (contiguous_done < total_blocks && block_done[contiguous_done]) {
                        contiguous_done++;
                    }
                    uint64_t contiguous_loaded = g_prefix_size + (uint64_t)contiguous_done * IOURING_BLOCK_SIZE;
                    if (contiguous_loaded > stream_end) contiguous_loaded = stream_end;

                    uint64_t prev = g_bytes_loaded.load(std::memory_order_relaxed);
                    if (contiguous_loaded > prev) {
                        g_bytes_loaded.store(contiguous_loaded, std::memory_order_release);
                        pthread_mutex_lock(&g_mutex);
                        pthread_cond_broadcast(&g_cond_loaded);
                        pthread_mutex_unlock(&g_mutex);
                    }
                }

                free_stack[free_top++] = ctx->id;
                in_flight--;
                io_uring_cqe_seen(&g_ring, cqe);

                cqe = nullptr;
                if (io_uring_peek_cqe(&g_ring, &cqe) != 0) {
                    cqe = nullptr;
                }
            }
        }

        double t_end = get_time_sec();

        // End-of-pass cleanup: MUST hold mutex so start_pass() cannot race!
        pthread_mutex_lock(&g_mutex);
        g_bytes_loaded.store(stream_end, std::memory_order_release);
        g_pass_in_progress.store(false);
        pthread_cond_broadcast(&g_cond_loaded);
        pthread_mutex_unlock(&g_mutex);

        double layer_bytes = (double)(stream_end - g_prefix_size);
        double elapsed = t_end - t_start;
        IOURING_LOG("llama_iouring: streaming pass finished: %.2f MB layers in %.2f s (%.2f MB/s)\n",
                    layer_bytes / (1024.0 * 1024.0), elapsed, layer_bytes / (1e6 * elapsed));
    }

    return nullptr;
}

bool llama_iouring_is_enabled(void) {
    static int cached = -1;
    if (cached == -1) {
        const char * env = getenv("LLAMA_IO_URING");
        cached = (env && strcmp(env, "0") != 0 && strcmp(env, "off") != 0 && strcmp(env, "OFF") != 0) ? 1 : 0;
    }
    return cached == 1;
}

void * llama_iouring_mmap_init(int file_fd, size_t file_size) {
    if (!llama_iouring_is_enabled()) {
        return nullptr;
    }

    IOURING_LOG("llama_iouring: initializing io_uring memory engine for size %zu bytes (%.2f GiB)\n",
                file_size, (double)file_size / (1024.0 * 1024.0 * 1024.0));

    char proc_path[64];
    snprintf(proc_path, sizeof(proc_path), "/proc/self/fd/%d", file_fd);
    char path[4096];
    ssize_t r = readlink(proc_path, path, sizeof(path) - 1);
    if (r < 0) {
        IOURING_LOG("llama_iouring: readlink failed: %s\n", strerror(errno));
        return nullptr;
    }
    path[r] = '\0';

    g_direct_fd = open(path, O_RDONLY | O_DIRECT);
    if (g_direct_fd < 0) {
        IOURING_LOG("llama_iouring: cannot open %s with O_DIRECT: %s\n", path, strerror(errno));
        return nullptr;
    }

    g_normal_fd = dup(file_fd);
    if (g_normal_fd < 0) {
        IOURING_LOG("llama_iouring: dup file_fd failed: %s\n", strerror(errno));
        close(g_direct_fd);
        return nullptr;
    }

    struct rlimit rlim;
    rlim.rlim_cur = RLIM_INFINITY;
    rlim.rlim_max = RLIM_INFINITY;
    setrlimit(RLIMIT_MEMLOCK, &rlim);

    g_file_size = file_size;
    size_t aligned_file_size = (file_size + 4095) & ~((size_t)4095);

    // 1. Virtual reservation: PROT_READ|PROT_WRITE with MAP_NORESERVE
    g_model_base = mmap(NULL, aligned_file_size, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (g_model_base == MAP_FAILED) {
        IOURING_LOG("llama_iouring: mmap virtual reservation failed: %s\n", strerror(errno));
        close(g_direct_fd);
        close(g_normal_fd);
        return nullptr;
    }

    // 2. Prefix buffer (2 GiB memfd, MAP_FIXED over model_base)
    size_t prefix_alloc_size = 2048ULL * 1024 * 1024;
    g_prefix_mfd = memfd_create("llama_iouring_prefix", 0);
    if (g_prefix_mfd < 0) {
        IOURING_LOG("llama_iouring: memfd_create prefix failed: %s\n", strerror(errno));
        munmap(g_model_base, aligned_file_size);
        close(g_direct_fd);
        close(g_normal_fd);
        return nullptr;
    }
    if (ftruncate(g_prefix_mfd, prefix_alloc_size) < 0) {
        IOURING_LOG("llama_iouring: ftruncate prefix failed: %s\n", strerror(errno));
    }
    g_prefix_buf = mmap(g_model_base, prefix_alloc_size, PROT_READ | PROT_WRITE,
                        MAP_SHARED | MAP_FIXED, g_prefix_mfd, 0);
    if (g_prefix_buf == MAP_FAILED) {
        IOURING_LOG("llama_iouring: mmap prefix failed: %s\n", strerror(errno));
        munmap(g_model_base, aligned_file_size);
        close(g_prefix_mfd);
        close(g_direct_fd);
        close(g_normal_fd);
        return nullptr;
    }

    // 3. Synchronous read of prefix from disk
    {
        double t0 = get_time_sec();
        size_t read_size = (prefix_alloc_size < file_size) ? prefix_alloc_size : file_size;
        size_t total_read = 0;
        while (total_read < read_size) {
            ssize_t n = pread(g_normal_fd, (char *)g_prefix_buf + total_read,
                              read_size - total_read, (off_t)total_read);
            if (n <= 0) {
                if (n < 0 && errno == EINTR) continue;
                IOURING_LOG("llama_iouring: prefix pread failed at %zu: %s\n",
                            total_read, strerror(errno));
                break;
            }
            total_read += (size_t)n;
        }
        double t1 = get_time_sec();
        IOURING_LOG("llama_iouring: prefix loaded synchronously: %.2f MB in %.2f s (%.2f MB/s)\n",
                    (double)total_read / (1024.0 * 1024.0), t1 - t0,
                    (double)total_read / (1e6 * (t1 - t0)));
    }

    if (mlock(g_prefix_buf, prefix_alloc_size) != 0) {
        IOURING_LOG("llama_iouring: mlock prefix warning: %s\n", strerror(errno));
    } else {
        IOURING_LOG("llama_iouring: prefix buffer (2 GB) mlock'd successfully\n");
    }
    g_prefix_loaded.store(true);

    // 4. Ring buffer for layer streaming (1 GiB)
    g_ring_mfd = memfd_create("llama_iouring_ring", 0);
    if (g_ring_mfd < 0) {
        IOURING_LOG("llama_iouring: memfd_create ring failed: %s\n", strerror(errno));
        munmap(g_model_base, aligned_file_size);
        close(g_prefix_mfd);
        close(g_direct_fd);
        close(g_normal_fd);
        return nullptr;
    }
    if (ftruncate(g_ring_mfd, RING_SIZE) < 0) {
        IOURING_LOG("llama_iouring: ftruncate ring failed: %s\n", strerror(errno));
    }
    g_ring_buf = mmap(NULL, RING_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, g_ring_mfd, 0);
    if (g_ring_buf == MAP_FAILED) {
        IOURING_LOG("llama_iouring: mmap ring failed: %s\n", strerror(errno));
        munmap(g_model_base, aligned_file_size);
        close(g_ring_mfd);
        close(g_prefix_mfd);
        close(g_direct_fd);
        close(g_normal_fd);
        return nullptr;
    }
    memset(g_ring_buf, 0, RING_SIZE);
    if (mlock(g_ring_buf, RING_SIZE) != 0) {
        IOURING_LOG("llama_iouring: mlock ring warning: %s\n", strerror(errno));
    } else {
        IOURING_LOG("llama_iouring: ring buffer (1 GiB) mlock'd successfully\n");
    }

    // 5. Initialize io_uring
    if (io_uring_queue_init(QUEUE_DEPTH, &g_ring, 0) < 0) {
        IOURING_LOG("llama_iouring: io_uring_queue_init failed\n");
        munmap(g_model_base, aligned_file_size);
        munmap(g_ring_buf, RING_SIZE);
        close(g_ring_mfd);
        close(g_prefix_mfd);
        close(g_direct_fd);
        close(g_normal_fd);
        return nullptr;
    }
    g_ring_inited = true;

    // 6. Start worker thread
    g_stop_worker.store(false);
    if (pthread_create(&g_worker_th, NULL, iouring_worker_thread, NULL) != 0) {
        IOURING_LOG("llama_iouring: pthread_create failed\n");
    } else {
        g_worker_started = true;
    }

    g_enabled = true;
    IOURING_LOG("llama_iouring: engine successfully initialized at model_base=%p\n", g_model_base);
    return g_model_base;
}

void llama_iouring_update_layer_bounds(int layer_idx, size_t offset, size_t end_offset) {
    if (layer_idx < 0 || layer_idx >= 128) return;
    if (g_layer_table[layer_idx].start_offs == (size_t)-1 || offset < g_layer_table[layer_idx].start_offs) {
        g_layer_table[layer_idx].start_offs = offset;
    }
    if (end_offset > g_layer_table[layer_idx].end_offs) {
        g_layer_table[layer_idx].end_offs = end_offset;
    }
    if (layer_idx > g_max_layer_registered) {
        g_max_layer_registered = layer_idx;
    }
}

void llama_iouring_finalize_layers(void) {
    if (g_layers_finalized) return;
    if (g_max_layer_registered >= 0 && g_layer_table[0].start_offs != (size_t)-1) {
        g_prefix_size = g_layer_table[0].start_offs;
        g_prefix_size = (g_prefix_size / SECTOR_SIZE) * SECTOR_SIZE;
    }
    g_layers_finalized = true;
    IOURING_LOG("llama_iouring: registered %d layers, prefix_size=%lu (%.2f MB)\n",
                g_max_layer_registered + 1, (unsigned long)g_prefix_size,
                (double)g_prefix_size / (1024.0 * 1024.0));
    for (int i = 0; i <= g_max_layer_registered && i < 3; i++) {
        IOURING_LOG("llama_iouring:   layer %d: [%lu .. %lu] (%.2f MB)\n",
                    i, (unsigned long)g_layer_table[i].start_offs,
                    (unsigned long)g_layer_table[i].end_offs,
                    (double)(g_layer_table[i].end_offs - g_layer_table[i].start_offs) / (1024.0 * 1024.0));
    }
}

int llama_iouring_get_n_layers(void) {
    return g_max_layer_registered + 1;
}

void llama_iouring_start_pass(void) {
    if (!g_enabled || !g_worker_started) return;

    pthread_mutex_lock(&g_mutex);

    // Wait for any previous pass to finish completely under mutex.
    while (g_pass_in_progress.load()) {
        pthread_cond_wait(&g_cond_loaded, &g_mutex);
    }

    // Reset counters under mutex before waking worker.
    g_bytes_loaded.store(g_prefix_size, std::memory_order_release);
    g_bytes_consumed.store(g_prefix_size, std::memory_order_release);

    g_start_pass.store(true);
    pthread_cond_signal(&g_cond_start);
    pthread_mutex_unlock(&g_mutex);
}

void llama_iouring_wait_layer(int layer_idx) {
    if (!g_enabled) return;
    if (layer_idx < 0 || layer_idx > g_max_layer_registered) return;

    size_t target = g_layer_table[layer_idx].end_offs;
    if (target == 0) return;

    if (g_bytes_loaded.load(std::memory_order_acquire) >= target) {
        return;
    }

    double t0 = get_time_sec();
    IOURING_LOG("llama_iouring: CPU waiting for layer %d (target=%lu, loaded=%lu)...\n",
                layer_idx, (unsigned long)target, (unsigned long)g_bytes_loaded.load());
    pthread_mutex_lock(&g_mutex);
    while (g_bytes_loaded.load(std::memory_order_acquire) < target &&
           (g_pass_in_progress.load() || g_start_pass.load())) {
        pthread_cond_wait(&g_cond_loaded, &g_mutex);
    }
    pthread_mutex_unlock(&g_mutex);
    double wait_ms = (get_time_sec() - t0) * 1000.0;
    IOURING_LOG("llama_iouring: CPU layer %d ready (waited %.1f ms)\n", layer_idx, wait_ms);
}

void llama_iouring_wait_pass_complete(void) {
    if (!g_enabled || !g_worker_started) return;

    pthread_mutex_lock(&g_mutex);
    uint64_t stream_end = (g_max_layer_registered >= 0 && g_layer_table[g_max_layer_registered].end_offs > 0)
                          ? g_layer_table[g_max_layer_registered].end_offs
                          : g_file_size;
    g_bytes_consumed.store(stream_end, std::memory_order_release);
    pthread_cond_broadcast(&g_cond_consumed);

    while (g_pass_in_progress.load() || g_start_pass.load()) {
        pthread_cond_wait(&g_cond_loaded, &g_mutex);
    }
    pthread_mutex_unlock(&g_mutex);
}

void llama_iouring_finish_layer(int layer_idx) {
    if (!g_enabled) return;
    if (layer_idx < 0 || layer_idx > g_max_layer_registered) return;

    size_t target = g_layer_table[layer_idx].end_offs;
    uint64_t prev = g_bytes_consumed.load(std::memory_order_relaxed);
    if (target > prev) {
        g_bytes_consumed.store(target, std::memory_order_release);
        pthread_mutex_lock(&g_mutex);
        pthread_cond_broadcast(&g_cond_consumed);
        pthread_mutex_unlock(&g_mutex);
    }
}

static inline float dip_logit(float p) {
    if (p <= 0.0001f) p = 0.0001f;
    if (p >= 0.9999f) p = 0.9999f;
    return logf(p / (1.0f - p));
}

static inline float dip_expit(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static inline float dip_optimal_up_keep(float keep) {
    const float m = 0.9849930711017189f;
    const float b = 0.29976477589716316f;
    return dip_expit(dip_logit(keep) * m + b);
}

// Prune vector v of size N in-place to top-K absolute values
static void dip_prune_vector_fine(float * v, int64_t N, float keep_ratio) {
    if (keep_ratio >= 1.0f || keep_ratio <= 0.0f) return;
    int64_t K = (int64_t)roundf(keep_ratio * (float)N);
    if (K <= 0) K = 1;
    if (K >= N) return;

    std::vector<float> abs_vals(N);
    for (int64_t i = 0; i < N; ++i) {
        abs_vals[i] = fabsf(v[i]);
    }

    std::nth_element(abs_vals.begin(), abs_vals.begin() + (K - 1), abs_vals.end(), std::greater<float>());
    float threshold = abs_vals[K - 1];

    int64_t kept = 0;
    for (int64_t i = 0; i < N; ++i) {
        if (fabsf(v[i]) > threshold) {
            kept++;
        } else if (fabsf(v[i]) == threshold && kept < K) {
            kept++;
        } else {
            v[i] = 0.0f;
        }
    }
}

// Prune vector v of size N by grouping into blocks of B elements and keeping top-K blocks
static void dip_prune_vector_block(float * v, int64_t N, int64_t B, float keep_ratio) {
    if (keep_ratio >= 1.0f || keep_ratio <= 0.0f) return;
    int64_t num_blocks = (N + B - 1) / B;
    int64_t K_blocks = (int64_t)roundf(keep_ratio * (float)num_blocks);
    if (K_blocks <= 0) K_blocks = 1;
    if (K_blocks >= num_blocks) return;

    struct BlockScore {
        int64_t idx;
        float score;
        bool operator>(const BlockScore & o) const { return score > o.score; }
    };

    std::vector<BlockScore> blocks(num_blocks);
    for (int64_t b = 0; b < num_blocks; ++b) {
        blocks[b].idx = b;
        float sum = 0.0f;
        int64_t start = b * B;
        int64_t end = std::min(start + B, N);
        for (int64_t i = start; i < end; ++i) {
            sum += fabsf(v[i]);
        }
        blocks[b].score = sum;
    }

    std::nth_element(blocks.begin(), blocks.begin() + (K_blocks - 1), blocks.end(), std::greater<BlockScore>());
    float threshold = blocks[K_blocks - 1].score;

    std::vector<bool> keep_block(num_blocks, false);
    int64_t kept = 0;
    for (int64_t b = 0; b < num_blocks; ++b) {
        if (blocks[b].score > threshold) {
            keep_block[blocks[b].idx] = true;
            kept++;
        }
    }
    for (int64_t b = 0; b < num_blocks && kept < K_blocks; ++b) {
        if (blocks[b].score == threshold && !keep_block[blocks[b].idx]) {
            keep_block[blocks[b].idx] = true;
            kept++;
        }
    }

    for (int64_t b = 0; b < num_blocks; ++b) {
        if (!keep_block[b]) {
            int64_t start = b * B;
            int64_t end = std::min(start + B, N);
            for (int64_t i = start; i < end; ++i) {
                v[i] = 0.0f;
            }
        }
    }
}

bool llama_iouring_callback_eval(struct ggml_tensor * t, bool ask, void * user_data) {
    (void)user_data;
    if (!g_enabled || !t || !t->name[0]) return false;

    const char * name = t->name;
    int il = -1;

    if (strncmp(name, "l_out-", 6) == 0) {
        il = atoi(name + 6);
        if (ask) {
            return true;
        } else {
            llama_iouring_finish_layer(il);
            if (il + 1 <= g_max_layer_registered) {
                llama_iouring_wait_layer(il + 1);
            }
            return true;
        }
    }

    static int s_dip_init = 0;
    static float s_dip_keep = -1.0f;
    static bool s_dip_prune_up = false;
    static int s_dip_strategy = 0; // 0=fine, 1=swiglu, 2=block256, 3=block512
    static bool s_dip_dump = false;

    if (s_dip_init == 0) {
        s_dip_init = 1;
        const char * env_keep = getenv("DIP_KEEP");
        if (env_keep) s_dip_keep = (float)atof(env_keep);
        const char * env_up = getenv("DIP_PRUNE_UP");
        if (env_up && atoi(env_up) == 1) s_dip_prune_up = true;
        const char * env_strat = getenv("DIP_STRATEGY");
        if (env_strat) {
            if (strcmp(env_strat, "swiglu") == 0) s_dip_strategy = 1;
            else if (strcmp(env_strat, "block256") == 0) s_dip_strategy = 2;
            else if (strcmp(env_strat, "block512") == 0) s_dip_strategy = 3;
            else s_dip_strategy = 0;
        }
        const char * env_dump = getenv("DIP_DUMP");
        if (env_dump && atoi(env_dump) == 1) s_dip_dump = true;

        if (s_dip_keep > 0.0f) {
            IOURING_LOG("llama_iouring: DIP pruning active: keep=%.2f, strategy=%d, prune_up=%d\n",
                        s_dip_keep, s_dip_strategy, (int)s_dip_prune_up);
        }
        if (s_dip_dump) {
            IOURING_LOG("llama_iouring: DIP dumping enabled for layers 0, 1, 16\n");
        }
    }

    bool is_post_norm = (strncmp(name, "attn_post_norm-", 15) == 0);
    bool is_swiglu    = (strncmp(name, "ffn_swiglu-", 11) == 0);
    bool is_out       = (strncmp(name, "ffn_out-", 8) == 0);

    if (is_post_norm || is_swiglu || is_out) {
        if (ask) return true;

        if (is_post_norm) il = atoi(name + 15);
        else if (is_swiglu) il = atoi(name + 11);
        else if (is_out) il = atoi(name + 8);

        if (s_dip_dump && (il == 0 || il == 1 || il == 16)) {
            char dump_path[256];
            snprintf(dump_path, sizeof(dump_path), "/home/researcher/dip_act/act_%s.bin", name);
            FILE * f = fopen(dump_path, "wb");
            if (f) {
                int64_t ne0 = t->ne[0];
                int64_t ne1 = t->ne[1];
                int64_t type = (int64_t)t->type;
                fwrite(&ne0, sizeof(ne0), 1, f);
                fwrite(&ne1, sizeof(ne1), 1, f);
                fwrite(&type, sizeof(type), 1, f);
                fwrite(t->data, 1, ggml_nbytes(t), f);
                fclose(f);
                IOURING_LOG("llama_iouring: dumped %s (%lld x %lld, %zu bytes)\n",
                            dump_path, (long long)ne0, (long long)ne1, ggml_nbytes(t));
            }
        }

        if (s_dip_keep > 0.0f && s_dip_keep < 1.0f && t->type == GGML_TYPE_F32) {
            if (is_post_norm && s_dip_prune_up) {
                float up_keep = dip_optimal_up_keep(s_dip_keep);
                int64_t N = t->ne[0];
                int64_t n_tokens = t->ne[1];
                for (int64_t row = 0; row < n_tokens; ++row) {
                    float * v = (float *)((char *)t->data + row * t->nb[1]);
                    dip_prune_vector_fine(v, N, up_keep);
                }
            } else if (is_swiglu) {
                float down_keep = s_dip_keep;
                if (s_dip_prune_up) {
                    float up_keep = dip_optimal_up_keep(s_dip_keep);
                    down_keep = 3.0f * (s_dip_keep - (2.0f / 3.0f) * up_keep);
                    if (down_keep < 0.05f) down_keep = 0.05f;
                    if (down_keep > 1.0f) down_keep = 1.0f;
                }
                int64_t N = t->ne[0];
                int64_t n_tokens = t->ne[1];
                for (int64_t row = 0; row < n_tokens; ++row) {
                    float * v = (float *)((char *)t->data + row * t->nb[1]);
                    if (s_dip_strategy == 2) {
                        dip_prune_vector_block(v, N, 96, down_keep);
                    } else if (s_dip_strategy == 3) {
                        dip_prune_vector_block(v, N, 192, down_keep);
                    } else {
                        dip_prune_vector_fine(v, N, down_keep);
                    }
                }
            }
        }

        return true;
    }

    return false;
}

void llama_iouring_free(void) {
    if (!g_enabled) return;
    IOURING_LOG("llama_iouring: stopping worker and cleaning up resources\n");
    g_stop_worker.store(true);
    pthread_mutex_lock(&g_mutex);
    pthread_cond_broadcast(&g_cond_start);
    pthread_cond_broadcast(&g_cond_consumed);
    pthread_cond_broadcast(&g_cond_loaded);
    pthread_mutex_unlock(&g_mutex);

    if (g_worker_started) {
        pthread_join(g_worker_th, NULL);
        g_worker_started = false;
    }

    if (g_ring_inited) {
        io_uring_queue_exit(&g_ring);
        g_ring_inited = false;
    }

    if (g_direct_fd >= 0) {
        close(g_direct_fd);
        g_direct_fd = -1;
    }
    if (g_normal_fd >= 0) {
        close(g_normal_fd);
        g_normal_fd = -1;
    }
    if (g_ring_buf && g_ring_buf != MAP_FAILED) {
        munlock(g_ring_buf, RING_SIZE);
        munmap(g_ring_buf, RING_SIZE);
        g_ring_buf = nullptr;
    }
    if (g_ring_mfd >= 0) {
        close(g_ring_mfd);
        g_ring_mfd = -1;
    }
    if (g_prefix_buf && g_prefix_buf != MAP_FAILED) {
        munlock(g_prefix_buf, 2048ULL * 1024 * 1024);
        g_prefix_buf = nullptr;
    }
    if (g_prefix_mfd >= 0) {
        close(g_prefix_mfd);
        g_prefix_mfd = -1;
    }
    g_model_base = nullptr;
    g_enabled = false;
    IOURING_LOG("llama_iouring: cleanup complete\n");
}
