#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <errno.h>
#include <time.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <liburing.h>

#define DEFAULT_BLOCK_SIZE  (2 * 1024 * 1024)      // 2 MB
#define DEFAULT_BUFFER_SIZE (256 * 1024 * 1024)     // 256 MB por búfer (512 MB total)
#define DEFAULT_QUEUE_DEPTH 32
#define SECTOR_SIZE         4096

typedef struct {
    int id;
    int buf_idx;
    size_t buf_offset;
    off_t file_offset;
    size_t req_bytes;
    size_t aligned_len;
} req_ctx_t;

static size_t parse_size(const char *str) {
    char *endptr;
    double val = strtod(str, &endptr);
    if (val <= 0) return 0;
    while (*endptr == ' ') endptr++;
    if (*endptr == 'k' || *endptr == 'K') return (size_t)(val * 1024.0);
    if (*endptr == 'm' || *endptr == 'M') return (size_t)(val * 1024.0 * 1024.0);
    if (*endptr == 'g' || *endptr == 'G') return (size_t)(val * 1024.0 * 1024.0 * 1024.0);
    return (size_t)val;
}

static double get_time_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

static void print_usage(const char *prog) {
    fprintf(stderr, "Uso: %s [opciones]\n", prog);
    fprintf(stderr, "Opciones:\n");
    fprintf(stderr, "  -f <archivo>    Ruta al archivo del modelo (por defecto /home/researcher/models/Qwen3.8-27B-UD-Q4_K_M.gguf)\n");
    fprintf(stderr, "  -b <tamaño>     Tamaño de bloque de lectura (ej. 1M, 2M, 4M; defecto: 2M)\n");
    fprintf(stderr, "  -B <tamaño>     Tamaño de cada búfer estático (ej. 128M, 256M; defecto: 256M)\n");
    fprintf(stderr, "  -q <profundidad> Profundidad de cola io_uring (defecto: 32)\n");
    fprintf(stderr, "  -h              Mostrar esta ayuda\n");
}

int main(int argc, char *argv[]) {
    const char *filepath = "/home/researcher/models/Qwen3.8-27B-UD-Q4_K_M.gguf";
    size_t block_size = DEFAULT_BLOCK_SIZE;
    size_t buffer_size = DEFAULT_BUFFER_SIZE;
    unsigned int queue_depth = DEFAULT_QUEUE_DEPTH;

    int opt;
    while ((opt = getopt(argc, argv, "f:b:B:q:h")) != -1) {
        switch (opt) {
            case 'f':
                filepath = optarg;
                break;
            case 'b':
                block_size = parse_size(optarg);
                if (block_size == 0 || (block_size % SECTOR_SIZE != 0)) {
                    fprintf(stderr, "[-] ERROR: block_size debe ser múltiplo de %d bytes.\n", SECTOR_SIZE);
                    return 1;
                }
                break;
            case 'B':
                buffer_size = parse_size(optarg);
                if (buffer_size == 0 || (buffer_size % SECTOR_SIZE != 0)) {
                    fprintf(stderr, "[-] ERROR: buffer_size debe ser múltiplo de %d bytes.\n", SECTOR_SIZE);
                    return 1;
                }
                break;
            case 'q':
                queue_depth = (unsigned int)atoi(optarg);
                if (queue_depth == 0 || queue_depth > 1024) {
                    fprintf(stderr, "[-] ERROR: queue_depth inválido (1-1024).\n");
                    return 1;
                }
                break;
            case 'h':
            default:
                print_usage(argv[0]);
                return 0;
        }
    }

    if (optind < argc) {
        filepath = argv[optind];
    }

    printf("==========================================================================\n");
    printf("=== PROMETHEUS FASE 5: MOTOR DE E/S IO_URING (MVP INICIAL) ===\n");
    printf("==========================================================================\n");
    printf("Archivo objetivo       : %s\n", filepath);
    printf("Tamaño de bloque       : %zu bytes (%.2f MB)\n", block_size, (double)block_size / (1024.0 * 1024.0));
    printf("Doble búfer estático   : 2 × %zu bytes = %.2f MB total\n", buffer_size, (double)(2 * buffer_size) / (1024.0 * 1024.0));
    printf("Profundidad de cola    : %u solicitudes en vuelo\n", queue_depth);
    printf("Modo de acceso a disco : O_DIRECT | O_RDONLY (Cero filesystem cache)\n");
    printf("Fijación de memoria    : mlock() estricto en RAM física (Cero page faults)\n");
    printf("--------------------------------------------------------------------------\n");

    // 1. Elevar límite de memoria bloqueable (RLIMIT_MEMLOCK)
    struct rlimit rlim;
    rlim.rlim_cur = RLIM_INFINITY;
    rlim.rlim_max = RLIM_INFINITY;
    if (setrlimit(RLIMIT_MEMLOCK, &rlim) != 0) {
        rlim.rlim_cur = (rlim_t)(2 * buffer_size + 64 * 1024 * 1024);
        rlim.rlim_max = rlim.rlim_cur;
        setrlimit(RLIMIT_MEMLOCK, &rlim);
    }

    // 2. Abrir archivo con O_DIRECT
    int fd = open(filepath, O_RDONLY | O_DIRECT | O_LARGEFILE);
    if (fd < 0) {
        fprintf(stderr, "[-] ERROR: No se pudo abrir %s con O_DIRECT: %s\n", filepath, strerror(errno));
        return 1;
    }

    struct stat st;
    if (fstat(fd, &st) != 0) {
        perror("[-] ERROR: fstat");
        close(fd);
        return 1;
    }
    uint64_t file_size = (uint64_t)st.st_size;
    printf("[+] Tamaño total del modelo: %lu bytes (%.2f GiB / %.2f GB)\n", 
           file_size, (double)file_size / (1024.0 * 1024.0 * 1024.0), (double)file_size / 1e9);

    // 3. Asignar y bloquear con mlock el doble búfer
    uint8_t *buffers[2] = {NULL, NULL};
    for (int i = 0; i < 2; i++) {
        int ret = posix_memalign((void **)&buffers[i], SECTOR_SIZE, buffer_size);
        if (ret != 0 || !buffers[i]) {
            fprintf(stderr, "[-] ERROR: Fallo al asignar buffer[%d] alineado: %s\n", i, strerror(ret));
            close(fd);
            return 1;
        }

        // Precalentar la memoria tocando cada página antes del benchmark
        memset(buffers[i], 0, buffer_size);

        if (mlock(buffers[i], buffer_size) != 0) {
            fprintf(stderr, "[!] ADVERTENCIA: mlock(buffer[%d]) falló (%s). Continuando sin mlock estricto.\n", 
                    i, strerror(errno));
        } else {
            printf("[+] Buffer[%d] fijado en RAM física con mlock exitosamente (%zu MB).\n", 
                   i, buffer_size / (1024 * 1024));
        }
    }

    // 4. Inicializar io_uring
    struct io_uring ring;
    int ret = io_uring_queue_init(queue_depth, &ring, 0);
    if (ret < 0) {
        fprintf(stderr, "[-] ERROR: io_uring_queue_init falló: %s\n", strerror(-ret));
        munlock(buffers[0], buffer_size);
        munlock(buffers[1], buffer_size);
        free(buffers[0]);
        free(buffers[1]);
        close(fd);
        return 1;
    }
    printf("[+] io_uring inicializado con éxito (queue_depth=%u).\n", queue_depth);

    // Contextos de solicitudes
    req_ctx_t *ctx_pool = (req_ctx_t *)calloc(queue_depth, sizeof(req_ctx_t));
    int *free_stack = (int *)malloc(queue_depth * sizeof(int));
    int free_top = 0;
    for (unsigned int i = 0; i < queue_depth; i++) {
        ctx_pool[i].id = (int)i;
        free_stack[free_top++] = (int)i;
    }

    printf("\n=== Iniciando streaming sostenido de punta a punta ===\n");
    fflush(stdout);

    double t_start = get_time_sec();
    double t_last_report = t_start;
    uint64_t bytes_last_report = 0;

    uint64_t file_offset = 0;
    uint64_t total_bytes_read = 0;
    uint64_t total_iops = 0;
    int in_flight = 0;

    int current_buf = 0;
    size_t current_buf_offset = 0;
    size_t blocks_pending[2] = {0, 0};

    const uint64_t report_interval_bytes = 256ULL * 1024ULL * 1024ULL; // Cada 256 MiB (reporte de alta granularidad)

    while (total_bytes_read < file_size) {
        // Encolar tantas lecturas como sea posible hasta agotar la cola o llegar al EOF
        while (in_flight < (int)queue_depth && file_offset < file_size && free_top > 0) {
            int ctx_idx = free_stack[--free_top];
            req_ctx_t *ctx = &ctx_pool[ctx_idx];

            uint64_t rem_file = file_size - file_offset;
            size_t rem_buf = buffer_size - current_buf_offset;

            size_t req_bytes = block_size;
            if (req_bytes > rem_file) req_bytes = (size_t)rem_file;
            if (req_bytes > rem_buf) req_bytes = rem_buf;

            // Para O_DIRECT, el tamaño de transferencia debe ser múltiplo de SECTOR_SIZE (4096)
            size_t aligned_len = (req_bytes + (SECTOR_SIZE - 1)) & ~((size_t)SECTOR_SIZE - 1);

            ctx->buf_idx = current_buf;
            ctx->buf_offset = current_buf_offset;
            ctx->file_offset = (off_t)file_offset;
            ctx->req_bytes = req_bytes;
            ctx->aligned_len = aligned_len;

            struct io_uring_sqe *sqe = io_uring_get_sqe(&ring);
            if (!sqe) {
                // Cola de SQ llena temporalmente
                free_stack[free_top++] = ctx_idx;
                break;
            }

            io_uring_prep_read(sqe, fd, buffers[current_buf] + current_buf_offset, aligned_len, (off_t)file_offset);
            io_uring_sqe_set_data(sqe, ctx);

            file_offset += req_bytes;
            current_buf_offset += req_bytes;
            in_flight++;
            blocks_pending[current_buf]++;

            // Si se llenó el búfer actual, alternar al otro búfer del par estático
            if (current_buf_offset >= buffer_size) {
                current_buf = 1 - current_buf;
                current_buf_offset = 0;
            }
        }

        // Emitir peticiones preparadas al kernel
        if (in_flight > 0) {
            ret = io_uring_submit(&ring);
            if (ret < 0 && ret != -EAGAIN && ret != -EBUSY) {
                fprintf(stderr, "[-] ERROR: io_uring_submit falló: %s\n", strerror(-ret));
                break;
            }
        }

        // Cosechar al menos una compleción (o todas las disponibles)
        struct io_uring_cqe *cqe = NULL;
        ret = io_uring_wait_cqe(&ring, &cqe);
        if (ret < 0) {
            if (ret == -EINTR) continue;
            fprintf(stderr, "[-] ERROR: io_uring_wait_cqe falló: %s\n", strerror(-ret));
            break;
        }

        while (cqe) {
            req_ctx_t *ctx = (req_ctx_t *)io_uring_cqe_get_data(cqe);
            if (cqe->res < 0) {
                fprintf(stderr, "[-] ERROR I/O: io_uring read falló en offset %lu: %s (código %d)\n",
                        (unsigned long)ctx->file_offset, strerror(-cqe->res), cqe->res);
                io_uring_cqe_seen(&ring, cqe);
                munlock(buffers[0], buffer_size);
                munlock(buffers[1], buffer_size);
                free(buffers[0]);
                free(buffers[1]);
                close(fd);
                return 1;
            }

            if (cqe->res == 0 && ctx->req_bytes > 0) {
                fprintf(stderr, "[-] ERROR: Fin de archivo prematuro en offset %lu\n", (unsigned long)ctx->file_offset);
                io_uring_cqe_seen(&ring, cqe);
                munlock(buffers[0], buffer_size);
                munlock(buffers[1], buffer_size);
                free(buffers[0]);
                free(buffers[1]);
                close(fd);
                return 1;
            }

            size_t bytes_read = (size_t)cqe->res;
            if (bytes_read > ctx->req_bytes) {
                bytes_read = ctx->req_bytes;
            }

            total_bytes_read += bytes_read;
            total_iops++;
            blocks_pending[ctx->buf_idx]--;
            in_flight--;

            // Devolver contexto a la pila libre
            free_stack[free_top++] = ctx->id;
            io_uring_cqe_seen(&ring, cqe);

            // Reporte periódico de progreso y telemetría
            if (total_bytes_read - bytes_last_report >= report_interval_bytes || total_bytes_read == file_size) {
                double now = get_time_sec();
                double delta_t = now - t_last_report;
                double inst_throughput = (double)(total_bytes_read - bytes_last_report) / (1e6 * delta_t);
                double avg_throughput = (double)total_bytes_read / (1e6 * (now - t_start));
                double pct = (double)total_bytes_read * 100.0 / (double)file_size;

                printf("  [*] [%5.1f%%] Leídos: %6.2f / %.2f GiB | Inst: %6.2f MB/s | Prom: %6.2f MB/s | Tiempo: %5.1fs\n",
                       pct,
                       (double)total_bytes_read / (1024.0 * 1024.0 * 1024.0),
                       (double)file_size / (1024.0 * 1024.0 * 1024.0),
                       inst_throughput,
                       avg_throughput,
                       now - t_start);
                fflush(stdout);

                t_last_report = now;
                bytes_last_report = total_bytes_read;
            }

            // Consumir el siguiente CQE disponible sin bloquear
            cqe = NULL;
            if (io_uring_peek_cqe(&ring, &cqe) != 0) {
                cqe = NULL;
            }
        }
    }

    double t_end = get_time_sec();
    double total_time = t_end - t_start;
    double sustained_mb_s = (double)total_bytes_read / (1e6 * total_time);
    double sustained_mib_s = (double)total_bytes_read / (1024.0 * 1024.0 * total_time);
    double effective_iops = (double)total_iops / total_time;

    printf("--------------------------------------------------------------------------\n");
    printf("=== RESULTADOS FINALES DE LA MEDICIÓN ===\n");
    printf("Total de bytes leídos  : %lu bytes\n", total_bytes_read);
    printf("Tiempo total invertido : %.3f segundos\n", total_time);
    printf("Throughput sostenido   : %.2f MB/s (%.2f MiB/s)\n", sustained_mb_s, sustained_mib_s);
    printf("Operaciones totales    : %lu I/Os (Promedio: %.1f IOPS)\n", total_iops, effective_iops);

    // Comparación y diagnóstico
    printf("\n=== EVALUACIÓN CONTRA CRITERIOS DE ACEPTACIÓN ===\n");
    printf("Throughput de referencia (dd direct 1-4M, Fase 3bis) : ~160.0 MB/s\n");
    printf("Throughput con mmap+readahead en decode (Fase 3bis)   : ~34.5 MB/s\n");
    printf("Throughput sostenido io_uring obtenido               : **%.2f MB/s**\n", sustained_mb_s);

    double target = 160.0;
    double delta_pct = ((sustained_mb_s - target) / target) * 100.0;
    printf("Desviación frente al límite mecánico del disco (160MB/s): %+.2f%%\n", delta_pct);

    if (sustained_mb_s >= 140.0) {
        printf("[+] CRITERIO CUMPLIDO: El motor io_uring satura el canal y erradica el cuello de botella de mmap.\n");
    } else {
        printf("[!] ADVERTENCIA: Throughput por debajo del objetivo (>140 MB/s). Requiere análisis adicional.\n");
    }
    printf("==========================================================================\n");

    // Limpieza
    free(ctx_pool);
    free(free_stack);
    io_uring_queue_exit(&ring);
    munlock(buffers[0], buffer_size);
    munlock(buffers[1], buffer_size);
    free(buffers[0]);
    free(buffers[1]);
    close(fd);

    return 0;
}
